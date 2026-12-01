"""Standalone extraction of vLLM's `_w8a8_triton_block_scaled_mm`.

Byte-identical to the kernel body in both vllm 0.26.0 (container) and vllm HEAD
191cecd51e (2026-09-01).  Extracted so the benchmark runs without importing vllm
(the 0.26.0 image in job vllm26-* is broken: ImportError libcudart.so.13).
"""

import torch
import triton
import triton.language as tl

# vLLM's hard-coded fallback when configs/N=..,K=..,device_name=..json is absent.
DEFAULT_CONFIG = {
    "BLOCK_SIZE_M": 64,
    "BLOCK_SIZE_N": 128,  # = block_size[0]
    "BLOCK_SIZE_K": 128,  # = block_size[1]
    "GROUP_SIZE_M": 32,
    "num_warps": 4,
    "num_stages": 2,
}


@triton.jit
def _w8a8_triton_block_scaled_mm(
    A, B, C, As, Bs,
    M, N, K,
    group_n, group_k,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    stride_As_m, stride_As_k,
    stride_Bs_k, stride_Bs_n,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = A + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = B + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    As_ptrs = As + offs_am * stride_As_m
    offs_bsn = offs_bn // group_n
    Bs_ptrs = Bs + offs_bsn * stride_Bs_n

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_SIZE_K, other=0.0)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_SIZE_K, other=0.0)

        k_start = k * BLOCK_SIZE_K
        offs_ks = k_start // group_k
        a_s = tl.load(As_ptrs + offs_ks * stride_As_k)
        b_s = tl.load(Bs_ptrs + offs_ks * stride_Bs_k)

        accumulator += tl.dot(a, b) * a_s[:, None] * b_s[None, :]
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    if C.dtype.element_ty == tl.bfloat16:
        c = accumulator.to(tl.bfloat16)
    elif C.dtype.element_ty == tl.float16:
        c = accumulator.to(tl.float16)
    else:
        c = accumulator.to(tl.float32)

    offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = C + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    tl.store(c_ptrs, c, mask=c_mask)


def w8a8_block_scaled_mm(A, B, As, Bs, block_size, config, output_dtype=torch.bfloat16):
    """Launcher copied verbatim from vllm w8a8_triton_block_scaled_mm."""
    block_n, block_k = block_size[0], block_size[1]
    M = A.numel() // A.shape[-1]
    N, K = B.shape
    C = A.new_empty(A.shape[:-1] + (N,), dtype=output_dtype)

    def grid(META):
        return (
            triton.cdiv(M, META["BLOCK_SIZE_M"]) * triton.cdiv(N, META["BLOCK_SIZE_N"]),
        )

    _w8a8_triton_block_scaled_mm[grid](
        A, B, C, As, Bs,
        M, N, K,
        block_n, block_k,
        A.stride(-2), A.stride(-1),
        B.stride(1), B.stride(0),
        C.stride(-2), C.stride(-1),
        As.stride(-2), As.stride(-1),
        Bs.stride(1), Bs.stride(0),
        **config,
    )
    return C


def make_operands(M, N, K, block_size=(128, 128), seed=0):
    """Build (A, B, As, Bs) in exactly the layout vLLM feeds the kernel.

    A  : [M, K]                fp8_e4m3   per-token-group-128 quantized activation
    As : [M, ceil(K/128)]      fp32       per-token group scales
    B  : [N, K]                fp8_e4m3   weight
    Bs : [ceil(N/128), ceil(K/128)] fp32  128x128 block scales
    """
    torch.manual_seed(seed)
    bn, bk = block_size
    fp8 = torch.float8_e4m3fn
    fmax = torch.finfo(fp8).max

    a = torch.randn((M, K), device="cuda", dtype=torch.float32) * 0.2
    b = torch.randn((N, K), device="cuda", dtype=torch.float32) * 0.2

    # per-token group-128 quant of A
    ag = a.view(M, K // bk, bk)
    As = (ag.abs().amax(dim=-1).clamp(min=1e-4) / fmax).to(torch.float32)
    A = (ag / As[:, :, None]).clamp(-fmax, fmax).to(fp8).view(M, K)

    # 128x128 block quant of B
    bg = b.view(N // bn, bn, K // bk, bk)
    Bs = (bg.abs().amax(dim=(1, 3)).clamp(min=1e-4) / fmax).to(torch.float32)
    B = (bg / Bs[:, None, :, None]).clamp(-fmax, fmax).to(fp8).view(N, K)

    return A, B, As, Bs
