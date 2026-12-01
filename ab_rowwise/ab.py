#!/usr/bin/env python3
"""L40S FP8 A/B: torchao float8 (rowwise / tensorwise) vs bf16, full train step, torch.compile.

Pre-registered: primary = median step ms over STEPS after WARM; decision gate = rowwise speedup vs
bf16-compiled >= 1.15x. bf16 is re-run last to calibrate sequential drift. Clock/power sampled during timing.
"""
import json, statistics, subprocess, sys, threading, time
import importlib.metadata
import torch, torch.nn as nn, torch.nn.functional as F
from torchao.float8 import Float8LinearConfig, convert_to_float8_training

D, NH, FF, L, V = int(sys.argv[1]), 16, int(sys.argv[2]), int(sys.argv[3]), 32000
B, S = int(sys.argv[4]), int(sys.argv[5])
WARM, STEPS = 10, 30


class Block(nn.Module):
    def __init__(s):
        super().__init__()
        s.n1, s.n2 = nn.RMSNorm(D), nn.RMSNorm(D)
        s.qkv, s.o = nn.Linear(D, 3 * D, bias=False), nn.Linear(D, D, bias=False)
        s.gu, s.dn = nn.Linear(D, 2 * FF, bias=False), nn.Linear(FF, D, bias=False)

    def forward(s, x):
        b, t, _ = x.shape
        q, k, v = s.qkv(s.n1(x)).view(b, t, 3, NH, D // NH).permute(2, 0, 3, 1, 4)
        x = x + s.o(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(b, t, D))
        g, u = s.gu(s.n2(x)).chunk(2, -1)
        return x + s.dn(F.silu(g) * u)


class Net(nn.Module):
    def __init__(s):
        super().__init__()
        s.emb = nn.Embedding(V, D)
        s.blocks = nn.ModuleList(Block() for _ in range(L))
        s.norm, s.head = nn.RMSNorm(D), nn.Linear(D, V, bias=False)

    def forward(s, ids):
        x = s.emb(ids)
        for b in s.blocks:
            x = b(x)
        return s.head(s.norm(x))


def sampler(stop, out):
    while not stop.is_set():
        r = subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,power.draw", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True).stdout.split(",")
        out.append((float(r[0]), float(r[1])))
        time.sleep(0.2)


def run(arm):
    torch.manual_seed(0)
    m = Net().cuda().bfloat16()
    if arm != "bf16":
        cfg = Float8LinearConfig.from_recipe_name(arm)
        convert_to_float8_training(m, config=cfg, module_filter_fn=lambda mod, fqn: fqn != "head")
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4, fused=True)
    step_fn = torch.compile(m)
    g = torch.Generator(device="cuda").manual_seed(1)
    data = [torch.randint(0, V, (B, S + 1), device="cuda", generator=g) for _ in range(4)]
    losses, times = [], []
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(WARM + STEPS)]
    stop, samp = threading.Event(), []
    th = None
    for i in range(WARM + STEPS):
        if i == WARM:
            torch.cuda.synchronize()
            th = threading.Thread(target=sampler, args=(stop, samp)); th.start()
        ids = data[i % 4]
        ev[i][0].record()
        loss = F.cross_entropy(step_fn(ids[:, :-1]).flatten(0, 1).float(), ids[:, 1:].flatten())
        loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
        ev[i][1].record()
        losses.append(loss.detach())
    torch.cuda.synchronize(); stop.set(); th.join()
    times = sorted(ev[i][0].elapsed_time(ev[i][1]) for i in range(WARM, WARM + STEPS))
    clk = sorted(c for c, _ in samp); pw = sorted(p for _, p in samp)
    r = dict(arm=arm, median_ms=statistics.median(times), step_ms_sorted=times, p10=times[3], p90=times[-4],
             clock_med=statistics.median(clk) if clk else None, power_med=statistics.median(pw) if pw else None,
             peak_gib=torch.cuda.max_memory_allocated() / 2**30,
             loss=[round(x.item(), 4) for x in losses])
    del m, opt, step_fn; torch._dynamo.reset(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    return r


def gemm(M, N, K):
    a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16); b = torch.randn(N, K, device="cuda", dtype=torch.bfloat16)
    a8, b8 = a.to(torch.float8_e4m3fn), b.to(torch.float8_e4m3fn)
    sa, sb = torch.ones(M, 1, device="cuda"), torch.ones(1, N, device="cuda")
    one = torch.ones((), device="cuda")
    fns = dict(bf16=lambda: a @ b.t(),
               fp8_tensor=lambda: torch._scaled_mm(a8, b8.t(), one, one, out_dtype=torch.bfloat16),
               fp8_row=lambda: torch._scaled_mm(a8, b8.t(), sa, sb, out_dtype=torch.bfloat16))
    out = {}
    for k, f in fns.items():
        for _ in range(10): f()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ts = []
        for _ in range(20):
            e0.record(); [f() for _ in range(5)]; e1.record(); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1) / 5)
        ts.sort(); out[k] = round(2 * M * N * K / ts[10] / 1e9, 1)
    return out


if __name__ == "__main__":
    res = dict(env=dict(torchao=importlib.metadata.version("torchao"), torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name()),
               shape=dict(D=D, FF=FF, L=L, B=B, S=S))
    res["arms"] = []
    for name in ["bf16", "rowwise", "tensorwise", "bf16"]:
        print(f"START {name}", file=sys.stderr, flush=True)
        arm = run(name)
        res["arms"].append(arm)
        print("ARM " + json.dumps(arm), file=sys.stderr, flush=True)
    res["gemm_tflops"] = {f"{M}x{N}x{K}": gemm(M, N, K) for M, N, K in [(B * S, 3 * D, D), (B * S, 2 * FF, D), (B * S, D, FF), (4096, 4096, 4096)]}
    print(json.dumps(res))
