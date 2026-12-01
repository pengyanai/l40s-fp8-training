# 实测数字汇总

> 环境：1×L40S（sm89）· torch 2.5.1+cu121 · triton 3.1.0 · 形状 T=8192, I=5632, O=2048。
> 原始 JSON 快照在 `promotion_probe/data/`；脚本可复现（见 README「怎么用」）。

## 一、核心表：四条路径的同形状对比

MLP 下投影反向（`dgrad = dY·W` + `wgrad = dYᵀ·X` 两条 GEMM）：

| 路径 | dgrad ms | wgrad ms | 合计 ms | vs BF16 |
|---|---:|---:|---:|---:|
| BF16（cuBLAS） | — | — | 1.49 | 1.00× |
| 块缩放 Triton，无尺度乘法（纯 dot） | 0.632 | 0.577 | 1.209 | 1.23× |
| 块缩放 Triton，带尺度乘法（实际路径） | 0.891 | 0.972 | 1.864 | **0.80×** |
| per-tensor cuBLASLt（上限） | 0.468 | 0.390 | 0.858 | **1.73×** |

交错复测（`backward_interleaved.json`，三轮轮换取中位数）：块缩放 FP8 融合路径 2.49 ms，对 BF16 1.49–1.67 ms，**慢约 1.6×**。

**结论**：FP8 反超 BF16 只有 per-tensor 一行（1.73×），一旦上块缩放（细粒度）就掉到 0.80×。

## 二、差距拆解：2.18×

块缩放 Triton（1.864 ms）与 per-tensor cuBLASLt（0.858 ms）差 2.18×，拆成两段：

| 段 | 倍数 | 含义 |
|---|---|---|
| Triton codegen | 1.41× | 纯 per-tensor 下 Triton `mma.sync`（1.209 ms）也慢于 cuBLASLt（0.858 ms） |
| 块缩放 promotion | 1.54× | 从纯 dot（1.209 ms）到带尺度乘法（1.864 ms）的代价 |

promotion 1.54× 的根因**不是** FP22 累加器（那只是几条寄存器 FADD），而是细粒度 scale 是外积矩阵、与 MMA 线程分布不匹配，逼出 `STS.64 → LDS.128` smem 重排。详见 [docs/DESIGN.md](docs/DESIGN.md)。

## 三、正确性

`probe.py` 对 fp64 参考的块缩放 GEMM（`promotion_probe/data/result.json`）：

| 路径 | max_abs | relative_l2 | vs unquantized relative_l2 |
|---|---:|---:|---:|
| fwd | 0.0213 | 1.39e-4 | 3.68e-2 |
| dgrad | 0.0299 | 1.40e-4 | 3.69e-2 |
| wgrad | 0.0233 | 1.40e-4 | 3.65e-2 |

witness 检验（两个 dot 段等于 32768 与 4，在 FP32 合并后应为 32772）：实测 32772.0，8192 元素全对 —— 证明分段累加没有丢失跨块精度。

## 四、配置扫描（唯一免费加速）

`tune_bwd.py` 扫描 BM×BN×BK×warps×stages×group，两条反向 GEMM 都收敛到
`BM=BN=BK=128, warps=8, stages=3, group=32`：

- 相比 vLLM 默认（`BM=64, warps=4, stages=2`）：dgrad 1.254→0.895 ms（1.40×）、wgrad 1.103→0.976 ms（1.13×）。
- 换配置输出逐位相同（零精度风险）。
- 边界：`num_stages>3` 在 128 块下全因 smem 耗尽失败（3 stages≈99 KB，4 需 132 KB）。

## 五、数据文件对照

| 文件 | 内容 |
|---|---|
| `promotion_probe/data/result.json` | 正确性探针（fwd/dgrad/wgrad vs fp64 + witness） |
| `promotion_probe/data/backward_io.json` | 单点反向各臂耗时（含每臂 21 次中位数与显存峰值） |
| `promotion_probe/data/backward_interleaved.json` | 交错 A/B 三轮轮换（消 warmup 漂移） |
| `promotion_probe/data/sass.txt` | 两条 cubin 的 QMMA/STS.64/LDS.128/FMUL/FFMA 反汇编片段 |
