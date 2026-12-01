# 设计原理与判据

> 为什么「训练侧别碰 FP8（sm89）」这个结论站得住：不是倾向，是判据。

## 0. 一句话判据

**块缩放 FP8 反向在 L40S 上慢 BF16 1.6×；反超只有 per-tensor 一条路，但那条路精度过不了训练关。** FP8 相对 BF16 的 2× FLOP 优势，被「Triton codegen 1.41×」+「块缩放 promotion 1.54×」吃光，净 203 TFLOPS < BF16 cuBLAS 254 TFLOPS。

## 1. promotion 贵在哪：不是 FP22 累加器，是 scale 的形状

最反直觉、也最重要的一条。

- FP8 MMA 内部累加实为 **FP22（1 符号 + 8 指数 + 13 尾数）**，不是 FP32（SageAttention2 arXiv:2411.10958；DeepSeek-V3 报 H800 约 14 位）。
- 但把 FP22 折算进 FP32 本身**便宜**：CUTLASS 的 staged accumulation（`OpMultiplyAdd`）每 32-K 用纯寄存器 `plus_accum` 折一次，零 smem（`mma_multistage.h:527`）。
- 真正逼出 smem 往返的是 **scale 的形状**：

| scale 形状 | 处理 | 代价 |
|---|---|---|
| 标量 / per-tensor | 纯寄存器 FMUL | 零 |
| tile 级标量（CUTLASS 94，128×128） | `delta[el] *= scale_factor` | 纯寄存器 FMUL，零 smem |
| per-token-128 外积矩阵（vLLM w8a8） | 与 MMA fragment 线程分布不匹配 → `STS.64`/`LDS.128` 重排 | **1.54×** |

**推论**：细粒度矩阵 scale 的代价不是「量化精度」本身，而是它把一个本可寄存器内解决的乘法变成了 smem 重排。粒度 ↔ promotion 开销是同一根 trade-off。

## 2. scale 布局决策树（写块缩放内核时按需选）

按量化精度从粗到细，代价递增：

1. **per-tensor**：`torch._scaled_mm`（cuBLASLt）是天花板（本形状 0.858 ms，1.73× 反超 BF16）。激活有离群值时量化误差大。
2. **tile 级标量 scale（128×128，CUTLASS 94 式）**：零 smem 重排，量化粒度 128×128。能在 Triton 里复刻——把 scale 提成 tile 标量，别写成外积。
3. **per-token-128 矩阵 scale（vLLM 默认）**：精度最好但付 1.54× promotion。
4. **放大块到 256**：promotion 减半、量化误差近翻倍——值不值只由精度预算决定，不是耗时优化。

## 3. Triton 在 sm89 有个追不平的 codegen 天花板

纯 per-tensor 下 Triton `mma.sync` 也慢 cuBLASLt **1.41×**（1.209 vs 0.858 ms）。这不是调 tile 参数能追平的——是 Triton codegen 相对 cuBLASLt 的固定差距。预期里就把它当 1.4× 预算扣掉，别当 bug 去调。

## 4. 配置层是唯一「免费」加速

两条反向 GEMM 收敛到 `BM=BN=BK=128, warps=8, stages=3, group=32`，比 vLLM 默认快 dgrad 1.40× / wgrad 1.13×，且输出逐位相同。**边界**：`num_stages>3` 在 128 块下全因 smem 耗尽失败。

## 5. 两头堵死：没有能同时过两关的点

- **快的那个（per-tensor）——不准**：cuBLASLt 1.73× 是真的，但 per-tensor 撞离群值，精度过不了训练关。DeepSeek 上细粒度本身就是为了绕开这个问题——退回去等于把问题又请回来。
- **准的那个（块缩放）——慢**：付 codegen 1.41× + promotion 1.54× 两笔账，净 203 TFLOPS < BF16 254 TFLOPS。

中间的「tile 标量 scale」和「放大块」都在同一根精度-速度轴上平移，跳不出两端。结论是**结构性的两头堵死**，不是「再调调能成」。

## 6. 为什么不能走 DeepSeek 的路自建 infra（Hopper ↔ Ada 的 diff）

DeepSeek-V3（arXiv:2412.19437 §3.3）的数值配方与我们实现的**完全相同**：细粒度量化（激活 1×128、权重 128×128）+ 每 ~128 K 把部分和提升到 CUDA Core 做 FP32 累加。差异全在性能实现：

| 硬件能力 | Hopper (sm90) | Ada (sm89 / L40S) | 对 promotion 的影响 |
|---|---|---|---|
| MMA | WGMMA（异步，操作数可在 smem） | QMMA `mma.sync`（同步，寄存器） | 异步才能重叠 |
| TMA | 有 | 无 | 喂数据不停 stall |
| warp specialization | setmaxnreg，两 warpgroup 交替 | 无 | GEMM 与 FP32 提升无法交替重叠 |
| 互联 | NVLink | PCIe | 通信重叠能力差 ~30× |

在 Hopper 上，promotion 的代价被两个交替的 warpgroup + 异步 WGMMA + TMA **藏进 GEMM 流水线**；在 Ada 上，`mma.sync` 同步、无第二 warpgroup、无 TMA，promotion 的 `STS.64→LDS.128→FMUL/FFMA` **串行暴露在关键路径上**，还因 smem 耗尽堵死更深流水线。

所以「不能走 DeepSeek 的路」的准确含义是：**算法写得出来（我们已写并验证），但硬件把「算法便宜」的前提抽掉了**。同样的算法，Hopper 上是加速，Ada 上是减速。

## 7. 隔离开销的探针手法（可复用到其他 kernel）

- **带/不带尺度乘法两臂**：`acc += tl.dot(a,b)` vs `acc += tl.dot(a,b)*a_s[:,None]*b_s[None,:]`，差值即 promotion 成本。
- **看 SASS 不看 Triton 源码**：`tl.dot` 表达式里看不出 smem 重排；cubin 里 `STS.64→LDS.128` 才坐实。
- **交错复测消 warmup 漂移**：首轮 BF16 有 ~9% 热漂移，三轮轮换取中位数才稳。

## 8. 读 CUTLASS 定位 FP8 机制的路径

| 文件 | 回答什么 |
|---|---|
| `include/cutlass/arch/mma_sm89.h` | sm89 只有裸 QMMA，无硬件块缩放；`is_sm89_staged_policy_v` 判定何时走 staged |
| `include/cutlass/gemm/threadblock/mma_multistage.h:527` | staged vs fast 累加分支（`OpMultiplyAdd` vs `OpMultiplyAddFastAccum`） |
| `include/cutlass/gemm/threadblock/mma_multistage_blockwise.h:249` | blockwise 的标量 scale 处理 |
| `examples/58_ada_fp8_gemm` | per-tensor，同时跑 staged + fast 两臂 |
| `examples/94_ada_fp8_blockwise` | 128×128 tile 标量 scale |
| `examples/64_ada_fp8_*` | grouped 缩放 |

> FP8 GEMM 例子是 **58 / 64 / 94**，不是 59（59 是卷积）。
