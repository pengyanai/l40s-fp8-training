"""One SM89 linear fwd/bwd correctness probe. Pass w8a8_kern.py's directory in argv[1]."""
import json
import sys
from pathlib import Path

import torch
import triton

sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
from w8a8_kern import DEFAULT_CONFIG, w8a8_block_scaled_mm

G = 128
fp8 = torch.float8_e4m3fn
results = {}


def quantize(x, rows):
    m, k = x.shape
    blocks = x.contiguous().view(m // rows, rows, k // G, G)
    scales = blocks.abs().amax(dim=(1, 3)).clamp_min(1e-8) / 448
    q = (blocks / scales[:, None, :, None]).to(fp8).reshape(m, k)
    return q, scales.contiguous()


def decode(q, s, rows):
    return q.double() * s.double().repeat_interleave(rows, 0).repeat_interleave(G, 1)


def multiply(name, left, right, rows):
    a, sa = left
    b, sb = right
    output = w8a8_block_scaled_mm(a, b, sa, sb, (rows, G), DEFAULT_CONFIG, torch.float32)
    ref = decode(a, sa, 1) @ decode(b, sb, rows).T
    error = (output.double() - ref).abs()
    rel = error.norm() / ref.norm()
    results[name] = dict(shape_mnk=[a.size(0), b.size(0), a.size(1)], max_abs=error.max().item(), relative_l2=rel.item())
    assert torch.isfinite(output).all() and rel < 0.002, (name, results[name])
    return output


class Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        qw, sw = quantize(w, G)
        ctx.save_for_backward(x, qw, sw)
        return multiply('fwd', quantize(x, 1), (qw, sw), G)

    @staticmethod
    def backward(ctx, dy):
        x, qw, sw = ctx.saved_tensors
        dx = multiply('dgrad', quantize(dy, 1), (qw.T.contiguous(), sw.T.contiguous()), G)
        dw = multiply('wgrad', quantize(dy.T, 1), quantize(x.T, 1), 1)
        return dx, dw


if __name__ == '__main__':
    assert torch.cuda.get_device_capability() == (8, 9)
    torch.manual_seed(1130)
    x = torch.randn(384, 256, device='cuda', requires_grad=True)
    w = torch.randn(512, 256, device='cuda', requires_grad=True)
    y = Linear.apply(x, w)
    dy = torch.randn_like(y)
    y.backward(dy)
    for name, actual, reference in [('fwd', y, x.detach().double() @ w.detach().double().T),
                                    ('dgrad', x.grad, dy.double() @ w.detach().double()),
                                    ('wgrad', w.grad, dy.double().T @ x.detach().double())]:
        assert actual.shape == reference.shape
        results[name]['relative_l2_vs_unquantized'] = ((actual.detach().double() - reference).norm() / reference.norm()).item()
    # Construct two dot-product segments equal to 32768 and 4 before the FP32 merge.
    a = torch.full((64, 256), 16., device='cuda'); a[:, G:] = 1 / 32
    b = torch.full((128, 256), 16., device='cuda'); b[:, G:] = 1
    sa = torch.ones(64, 2, device='cuda'); sb = torch.ones(1, 2, device='cuda')
    witness = w8a8_block_scaled_mm(a.to(fp8), b.to(fp8), sa, sb, (G, G), DEFAULT_CONFIG, torch.float32)
    assert (witness == 32772).all()
    results['witness'] = dict(expected=32772, actual=witness[0, 0].item(), checked=witness.numel())
    print(json.dumps(dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, triton=triton.__version__, results=results), indent=2))
