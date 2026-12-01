"""Tune the two backward GEMMs for their exact shapes. argv[1] = dir with w8a8_kern.py."""
import json, statistics, sys
from pathlib import Path
import torch
import triton
sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
from probe import quantize
from w8a8_kern import w8a8_block_scaled_mm

fp8 = torch.float8_e4m3fn
T, I, O = 8192, 5632, 2048


def build():
    torch.manual_seed(1130)
    dy = torch.randn(T, O, device='cuda').bfloat16()
    x = torch.randn(T, I, device='cuda').bfloat16()
    w = torch.randn(O, I, device='cuda').bfloat16()
    # dgrad: A=dy [T,O], B=W^T [I,O], 128x128 weight blocks
    qA, sA = quantize(dy.float(), 1)          # [T,O], [T,O/128]
    qW, sW = quantize(w.float(), 128)         # [O,I], [O/128,I/128]
    qX, sX = quantize(x.float(), 1)          # [T,I], [T,I/128]
    dgrad = dict(A=qA, As=sA, B=qW.T.contiguous(), Bs=sW.T.contiguous(), bs=(128, 128),
                 ceil_B=qW.t().contiguous().t())   # [K,N] col-major for _scaled_mm
    # wgrad: A=dy^T [O,T], B=x^T [I,T], per-token-128 both
    qAT, sAT = quantize(dy.T.float(), 1)      # [O,T], [O,T/128]
    qXT, sXT = quantize(x.T.float(), 1)       # [I,T], [I,T/128]
    wgrad = dict(A=qAT, As=sAT, B=qXT, Bs=sXT, bs=(1, 128),
                 ceil_B=qX.t().contiguous().t())   # [K,N] col-major for _scaled_mm
    return dgrad, wgrad


def measure(fn):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(20)]
    for s, e in ev:
        s.record(); fn(); e.record()
    torch.cuda.synchronize()
    return statistics.median(s.elapsed_time(e) for s, e in ev)


def ceiling(A, B, name):
    # per-tensor FP8 ceiling via cuBLASLt: A@B, one scalar scale each
    one = torch.tensor(1.0, device='cuda')
    return name, measure(lambda: torch._scaled_mm(A, B, one, one, out_dtype=torch.bfloat16))


def main():
    dgrad, wgrad = build()
    out = dict(gpu=torch.cuda.get_device_name(), triton=triton.__version__,
               dgrad_shape=[T, I, O], wgrad_shape=[O, I, T])
    out['ceiling_ms'] = {}
    out['ceiling_ms']['dgrad_per_tensor'] = ceiling(dgrad['A'], dgrad['ceil_B'], 'dgrad')[1]
    out['ceiling_ms']['wgrad_per_tensor'] = ceiling(wgrad['A'], wgrad['ceil_B'], 'wgrad')[1]
    configs = []
    for BM in (64, 128, 256):
        for BN in (128, 256):
            for BK in (64, 128):
                for W in (4, 8):
                    for S in (2, 3):
                        for G in (8, 32):
                            if BM * BN // (W * 32) > 128:
                                continue
                            configs.append(dict(BLOCK_SIZE_M=BM, BLOCK_SIZE_N=BN, BLOCK_SIZE_K=BK,
                                                GROUP_SIZE_M=G, num_warps=W, num_stages=S))
    out['sweep'] = {}
    for name, op in [('dgrad', dgrad), ('wgrad', wgrad)]:
        res = []
        for cfg in configs:
            try:
                t = measure(lambda: w8a8_block_scaled_mm(op['A'], op['B'], op['As'], op['Bs'], op['bs'], cfg, torch.bfloat16))
                res.append((t, cfg))
            except Exception as e:
                res.append((float('inf'), dict(cfg, err=str(e)[:80])))
        res.sort(key=lambda r: r[0])
        out['sweep'][name] = dict(best_ms=res[0][0], best=res[0][1], top5=[dict(ms=t, cfg=c) for t, c in res[:5]])
        print(name, 'best', round(res[0][0], 4), res[0][1], flush=True)
    Path('tune_bwd.json').write_text(json.dumps(out, indent=2) + '\n')


if __name__ == '__main__':
    main()
