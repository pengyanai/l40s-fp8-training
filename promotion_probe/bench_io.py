"""One-point L40S MLP down-projection backward. Pass the directory containing w8a8_kern.py as argv[1]."""
import json
import statistics
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl
from probe import quantize
from w8a8_kern import DEFAULT_CONFIG, w8a8_block_scaled_mm

G = 128


@triton.jit
def _e4m3(x):
    # Triton 3.1 lowers its default cast through FP16 on SM89.
    return tl.inline_asm_elementwise(
        asm="{ .reg .b16 lo, hi; cvt.rn.satfinite.e4m3x2.f32 lo, $2, $1; "
            "cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3; mov.b32 $0, {lo, hi}; }",
        constraints="=r,f,f,f,f", args=[x], dtype=tl.uint8, is_pure=True, pack=4,
    )


@triton.jit
def _pack(A, QR, SR, QC, SC, N: tl.constexpr, M: tl.constexpr, BOTH: tl.constexpr):
    i = tl.program_id(0) * 128 + tl.arange(0, 128)
    j = tl.program_id(1) * 128 + tl.arange(0, 128)
    v = tl.load(A + i[:, None] * N + j[None, :]).to(tl.float32)
    if BOTH:
        sr = tl.maximum(tl.max(tl.abs(v), 1), 1e-8) * (1.0 / 448)
        tl.store(SR + i * (N // 128) + tl.program_id(1), sr)
        tl.store(QR.to(tl.pointer_type(tl.uint8)) + i[:, None] * N + j[None, :], _e4m3(tl.div_rn(v, sr[:, None])))
    sc = tl.maximum(tl.max(tl.abs(v), 0), 1e-8) * (1.0 / 448)
    tl.store(SC + j * (M // 128) + tl.program_id(0), sc)
    tl.store(QC.to(tl.pointer_type(tl.uint8)) + j[None, :] * M + i[:, None], _e4m3(tl.div_rn(v, sc[None, :])))


def packed(a, both):
    m, n = a.shape
    assert a.is_contiguous() and m % G == n % G == 0
    def buffers(h, k):
        return (torch.empty((h, k), device=a.device, dtype=torch.float8_e4m3fn),
                torch.empty((h, k // G), device=a.device, dtype=torch.float32))
    col = buffers(n, m)
    row = buffers(m, n) if both else (None, None)
    _pack[(m // G, n // G)](a, *row, *col, n, m, both)
    return row, col


def gemm(left, right, rows):
    a, sa = left
    b, sb = right
    return w8a8_block_scaled_mm(a, b, sa, sb, (rows, G), DEFAULT_CONFIG, torch.bfloat16)


def measure(fn):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(21)]
    for start, end in pairs:
        start.record()
        fn()
        end.record()
    torch.cuda.synchronize()
    times = [start.elapsed_time(end) for start, end in pairs]
    return dict(median_ms=statistics.median(times), times_ms=times,
                peak_extra_mib=(torch.cuda.max_memory_allocated()-before)/2**20)


def same(pair, other):
    for a, b in zip(pair, other):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), a.dtype


@torch.no_grad()
def main():
    assert torch.cuda.get_device_capability() == (8, 9)
    t, i, o = 8192, 5632, 2048
    torch.manual_seed(1130)
    def rand(shape):
        return torch.randn(shape, dtype=torch.bfloat16, device='cuda')
    x, w, dy = rand((t, i)), rand((o, i)), rand((t, o))
    qw, sw = quantize(w.float(), G)
    wt = qw.T, sw.T
    def contiguous_weight():
        return wt[0].contiguous(), wt[1].contiguous()
    def eager():
        dx = gemm(quantize(dy.float(), 1), contiguous_weight(), G)
        dw = gemm(quantize(dy.T.float(), 1), quantize(x.T.float(), 1), 1)
        return dx, dw
    def fused(weight):
        row, col = packed(dy, True)
        dx = gemm(row, weight(), G)
        return dx, gemm(col, packed(x, False)[1], 1)
    def bf16():
        return dy @ w, dy.T @ x
    row, col = packed(dy, True)
    xc = packed(x, False)[1]
    same(row, quantize(dy.float(), 1))
    same(col, quantize(dy.T.float(), 1))
    same(xc, quantize(x.T.float(), 1))
    ref = eager()
    same(ref, fused(contiguous_weight))
    same(ref, fused(lambda: wt))
    base = bf16()
    rel = [((a.float()-b.float()).norm()/b.float().norm()).item() for a,b in zip(ref,base)]
    del ref, base
    wc = contiguous_weight()
    tests = [('bf16_first', bf16), ('fp8_eager', eager), ('fp8_fused_copy', lambda: fused(contiguous_weight)),
             ('fp8_fused_view', lambda: fused(lambda: wt)), ('bf16_last', bf16),
             ('dgrad_prepacked_copy', lambda: gemm(row, wc, G)),
             ('dgrad_prepacked_view', lambda: gemm(row, wt, G)), ('wgrad_prepacked', lambda: gemm(col, xc, 1)),
             ('pack_dy_both', lambda: packed(dy, True)), ('pack_x_column', lambda: packed(x, False)[1]),
             ('weight_copy', contiguous_weight)]
    result = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, triton=triton.__version__,
                  shape_tio=[t,i,o], rel_l2_vs_bf16=rel, quant_and_grads_bitwise_equal=True, arms={})
    if '--interleave' in sys.argv:
        arms = {'bf16': bf16, 'copy': lambda: fused(contiguous_weight),
                'cached': lambda: fused(lambda: wc)}
        same(arms['copy'](), arms['cached']())
        order = [('bf16', 'copy', 'cached'), ('copy', 'cached', 'bf16'), ('cached', 'bf16', 'copy')]
        result['rounds'] = []
        for round_order in order:
            result['rounds'].append({key: measure(arms[key]) for key in round_order})
        Path('backward_interleaved.json').write_text(json.dumps(result, indent=2)+'\n')
        return
    for name, fn in tests:
        result['arms'][name] = measure(fn)
        print(name, result['arms'][name]['median_ms'], flush=True)
    Path('backward_io.json').write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    main()
