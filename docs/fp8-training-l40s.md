# 为什么 L40S 上不建议做 FP8 训练：快的那个不准，准的那个慢

> **L40S（sm89）上 FP8 训练的可行性实测：块缩放反向慢 BF16 1.6×，仅 per-tensor 反超 1.73× 但精度损失** —— 附实测数据、脚本（`promotion_probe/`、`ab_rowwise/`）与判据（`docs/DESIGN.md`）。
> 
> 一句话结论：在 L40S（Ada / sm89）上，FP8 训练在**数值精度**与**吞吐**两个维度各自堵死一端，找不到能同时过关的点。本文把「为什么」掰开揉碎讲清楚。

* * *

## 一、FP8 训练的诱惑，和 DeepSeek 的答案

FP8（E4M3）的名义峰值吞吐是 BF16 的两倍。训练如果能跑在 FP8 上，同样的卡、同样的时间，吞吐有望翻倍——这是驱动 FP8 训练研究的原始动机。

DeepSeek-V3 在 Hopper（sm90）上把这件事做成了（arXiv:2412.19437），靠两个手法：

1. **细粒度量化（block-wise scaling）**——不给整个张量一个 scale，而是每 128 个元素一个 scale，把量化误差压到训练可接受的范围。
2. **分段累加（staged accumulation / promotion）**——FP8 的矩阵乘累加器内部精度不够（见第三节），需要定期把部分和从窄累加器「提升」到 FP32。

![DeepSeek-V3 图 6：Linear 层的混合精度框架——激活 1×128、权重 128×128 细粒度量化，FP8 前向，FP32 主权重/梯度](https://arxiv.org/html/2412.19437v2/fp8-frameworkv3.png)

> DeepSeek-V3 图 6：Linear 层的混合精度框架——激活 1×128、权重 128×128 细粒度量化，FP8 前向，FP32 主权重/梯度

问题在于：**L40S 是 sm89（Ada），不是 sm90（Hopper）。** 这两代硬件在 FP8 上的能力差，决定了 DeepSeek 的配方不能原样搬过来。本文就是在 L40S 上把这条迁移路径测了一遍，结论是：搬不动。

* * *

## 二、先厘清一个概念：scale 的粒度决定精度

FP8 只有 3 位尾数加 4 位指数，动态范围和精度都远小于 BF16。要把一个真实张量塞进 FP8，必须配一个缩放系数 scale，满足 `真实值 ≈ scale × fp8 值`。scale 把真实值的量级拉进 FP8 的窄区间。

所有「per-tensor / per-token / rowwise / block」这些名词，本质是同一条**粒度轴**上的不同档位：

| 粒度 | scale 的形状 | 精度 | 应用成本 |
|---|---|---|---|
| per-tensor | 1 个标量 | 最差 | 最低（输出乘一次） |
| per-token / per-channel | 向量（每行/每列一个） | 中 | 外积，rank-1 |
| block / 细粒度 | 矩阵（每块一个） | 最好 | 高（scale 是矩阵，要按块对齐） |

scale 的形状随粒度变化，正是「精度」这根轴的实质（示意，取自 `promotion_probe/probe.py`）：

```python
# per-tensor：scale 是 1 个标量
scale = x.abs().max() / 448
xq    = (x / scale).to(torch.float8_e4m3fn)

# per-token-128（细粒度）：scale 是 (M, K//128) 矩阵
blocks = x.view(M, K // 128, 128)
scale  = blocks.abs().amax(-1) / 448          # 每个 128 块一个 scale
xq     = (blocks / scale[..., None]).to(torch.float8_e4m3fn)
```

为什么需要细粒度：LLM 的激活和权重里有**离群值**——极少数值的大小是其余值的 10–100 倍。per-tensor 时 scale 由全张量最大绝对值决定，这 0.1% 的大值把 scale 撑大，剩下 99.9% 的小值被压进 FP8 区间底部，被量化误差抹掉。粒度越细，每个子区域自己算 scale，离群值只污染自己所在的块。

这就是 DeepSeek 用细粒度量化的原因：**per-tensor 的精度过不了训练关。**

* * *

## 三、FP8 的累加器内部精度：FP22，不是 FP32

第二个容易踩的认知坑：FP8 矩阵乘（MMA）指令的内部累加器，在 sm89 上**并不是 FP32**，而是 FP22——1 符号位 + 8 指数位 + 13 尾数位（来源：SageAttention2，arXiv 2411.10958；DeepSeek-V3 报 H800 约 14 位）。

这意味着即便输入是 FP8、输出写回 FP32，中间的累加也是在一个更窄的 FP22 里进行的。要得到准确的 FP32 结果，需要把 FP22 的部分和定期**折算（fold）**进真正的 FP32 寄存器。CUTLASS 把这个机制叫做 staged accumulation（`OpMultiplyAdd`），对应的快但更不准确的版本叫 `OpMultiplyAddFastAccum`（直接在窄累加器里累加，不折算）。

**关键点**：折算本身很便宜——它就是几条寄存器 `FADD`，每 32 个 K 元素折一次。这一点后面会用来定位真正的成本来源。

* * *

## 四、实测：在同一形状上把三条路都跑一遍

标的取一个 MLP 下投影的反向计算，形状 T=8192, I=5632, O=2048（`dX = dY·W` 和 `dW = dYᵀ·X` 两条 GEMM），单张 L40S，PyTorch 2.5.1 + cuBLAS / Triton 3.1.0。

| 路径 | dgrad ms | wgrad ms | 合计 ms | 相对 BF16 |
|---|---:|---:|---:|---:|
| BF16（cuBLAS） | — | — | 1.49 | 1.00× |
| 块缩放 Triton，无尺度乘法（纯 dot） | 0.632 | 0.577 | 1.209 | 1.23× |
| 块缩放 Triton，带尺度乘法（实际路径） | 0.891 | 0.972 | 1.864 | 0.80× |
| per-tensor cuBLASLt（上限） | 0.468 | 0.390 | 0.858 | **1.73×** |

交错复测确认：块缩放 FP8 融合路径 2.49 ms，对 BF16 的 1.49–1.67 ms，**慢约 1.6×**。

这张表就是全文的核心：FP8 想赢 BF16，只有 per-tensor 那一行做得到（1.73×）；一旦上细粒度（块缩放），反而慢到 0.80×。而 per-tensor 恰恰是精度不够的那个。

* * *

## 五、把 2.18× 的差距拆成两段

块缩放 Triton（1.864 ms）和 per-tensor cuBLASLt（0.858 ms）之间差了 2.18×，可以干净地拆成两段：

**第一段：Triton codegen，1.41×。**
纯 per-tensor 下（同样的标量 scale），Triton 的 `mma.sync` 也跑 1.209 ms，而 cuBLASLt 只要 0.858 ms。这 1.41× 是 Triton 代码生成相对 cuBLASLt 的固定差距，调 tile 参数追不平。

**第二段：块缩放 promotion，1.54×。**
从「纯 dot」（1.209 ms）到「带尺度乘法」（1.864 ms）的代价。这段是细粒度 scale 逼出来的。两臂只差一行（`promotion_probe/w8a8_kern.py`）：

```python
# 纯 dot（无尺度乘法）：1.209 ms
accumulator += tl.dot(a, b)

# 带尺度乘法（真实路径）：1.864 ms —— 差的就是这 1.54×
accumulator += tl.dot(a, b) * a_s[:, None] * b_s[None, :]
```

第二段尤其值得说清，因为它**不是**很多人以为的原因。直觉会说「FP22 累加器折算很贵」，但第三节已经说了：折算只是几条寄存器 FADD，不贵。真正贵的是 **scale 的形状**：

- per-token-128 的 scale 是一个**外积矩阵**（每 token 每 128 元素一个 scale），它和 MMA 结果的线程分布对不上。
- 于是每个 128-K 段算完，QMMA 的片段要经 `STS.64` / `LDS.128` 搬进 shared memory 重排，再 `FMUL`/`FFMA` 乘回两侧 scale。

**CUTLASS 94（`examples/94_ada_fp8_blockwise`）是反面证据**：它用 128×128 的 tile 级**标量** scale，`delta[el] *= scale_factor` 只是纯寄存器 FMUL，零 smem 往返，同时照样走 `OpMultiplyAdd` 的分段累加。这说明折算不贵、矩阵 scale 才贵。

所以 1.54× 的本质是：**细粒度量化把「本可寄存器内解决的乘法」变成了「smem 重排」。** 粒度越细，这个成本越高——这是「精度」和「速度」同一根 trade-off 的两端。

这个成本还无法靠流水线藏掉：`num_stages>3` 在 128 块下全因 smem 耗尽失败（3 stages 已占约 99 KB，4 stages 需 132 KB）。promotion 的 smem 往返既吃带宽又吃容量。旁证是 wgrad 的 promotion 相对开销（68%）高于 dgrad（41%），因为 wgrad 的 K=8192、迭代次数是 dgrad 的 4 倍——promotion 次数越多，代价越大，与「未与 QMMA 重叠」一致。

* * *

## 六、两头堵死：没有能同时过两关的点

把上面的证据收拢，FP8 训练在 L40S 上面对的是一个二选一，且两个选项各自堵死：

**快的那个（per-tensor）——不准。**
cuBLASLt per-tensor 1.73× 是真的，但 per-tensor 量化撞离群值，精度过不了训练关。DeepSeek 上细粒度，本身就是为了绕开这个精度问题——退回去等于把问题又请回来。

**准的那个（块缩放）——慢。**
块缩放把精度问题解决了，却在 sm89 上付 1.41×（codegen）+ 1.54×（promotion）两笔账，净得 203 TFLOPS，低于 BF16 cuBLAS 的 254 TFLOPS，整体慢 BF16 1.6×。

有没有中间点？试过两条，都在「精度」和「速度」的同一根轴上平移，跳不出两端：

- **tile 标量 scale（CUTLASS 94 式）**——绕开了 smem 重排，速度回来了，但 scale 粒度粗到 128×128，量化精度又掉回「不准」那一侧。
- **放大块到 256**——promotion 减半（次数减半），但量化误差近翻倍，同样是拿精度换速度。

于是结论不是「再调调能成」，而是**结构性的两头堵死**：FP8 在 sm89 上没有一条既保精度又超 BF16 吞吐的路径。L40S 训练侧继续用 BF16，是唯一站得住的选项。

* * *

## 七、边界与适用范围（避免过度外推）

这个结论有几个明确的边界，搬出去之前要对号入座：

1. **只针对 sm89（Ada / L40S）的训练反向。** Hopper / Blackwell 有 WGMMA + TMA，能大幅压低 promotion 的相对开销，DeepSeek 的结论在那两代硬件上依然成立，不因本文失效。
2. **只针对训练。** FP8 在**推理**侧仍然成立——推理是单次前向、误差容忍度和性质与训练不同，per-tensor 或适度细粒度的取舍不一样。本文不否定推理侧 FP8。
3. **形状是训练形状（K 较大、反向两条 GEMM）。** promotion 成本随 K 迭代次数放大，小 K 或前向的结论会不同。
4. **「不准」是相对训练精度预算而言。** per-tensor FP8 对某些低精度容忍的场景未必不可用，但不在「训练」这个预设里。
5. **收益有限不是 Ada 独有。** 在 AMD MI300X（有真正快的 FP8 矩阵核）上，PyTorch/torchao 的 rowwise FP8 对 Llama3-8B 只拿到 **+13.4%** 吞吐，且 weight-update GEMM 保持 BF16、前向与 dgrad 才走 FP8——离 2× 纸面峰值很远。「FP8 矩阵核快」不等于「训练端到端翻倍」，细粒度 scale 与累加的代价跨硬件都在；L40S 只是把这个差距拉得更开（直接慢于 BF16）。

* * *

## 八、为什么不能走 DeepSeek 的路自建 infra：Hopper 与 Ada 的 diff

一个自然会冒出来的问题：DeepSeek-V3 在 Hopper 上把 FP8 训练做成了，那我们照着它的配方，在 L40S 上自己写一套 infra 不就行了？

答案是：**数值配方可以照抄，性能实现抄不了**——因为 DeepSeek 的配方之所以便宜，依赖的是 Hopper 独有、Ada 没有的三样硬件能力。

先对齐 DeepSeek 到底做了什么（arXiv:2412.19437 §3.3）：

| DeepSeek-V3 的做法 | 本质 |
|---|---|
| 细粒度量化：激活 1×128、权重 128×128 | 软件层的 scale 布局 |
| 每 ~128 个 K 把部分和提升到 CUDA Core 的 FP32 累加 | staged accumulation / promotion |
| 优化器状态 BF16、master weight 与梯度 FP32、wgrad 激活缓存 FP8 | 数值存储布局 |
| MoE up-projection 激活 FP8 量化后 dispatch | 通信压缩 |

注意第二行：DeepSeek 在 H800 上测到 FP8 GEMM 累加器只有 **~14 位精度**（不是 FP32），K=4096 时最大相对误差约 2%，于是他们把部分和周期性地「提升」到 CUDA Core 做 FP32 累加，把误差压到 <0.25%。**这正是本文第五节测的那 1.54× promotion**——DeepSeek 和我们用的是同一套算法，付的是同一笔账。

差异全在「这笔账谁来付、能不能藏起来」：

| 硬件能力 | Hopper (sm90) | Ada (sm89 / L40S) | 对 promotion 的影响 |
|---|---|---|---|
| MMA 指令 | WGMMA（异步，操作数可在 smem） | QMMA `mma.sync`（同步，操作数在寄存器） | 异步才能与后续工作重叠 |
| TMA | 有（异步搬数，不占寄存器、不打断流水） | 无 | 喂数据不停 stall |
| warp specialization | setmaxnreg，两个 warpgroup 交替 | 无 | 一个算 GEMM、另一个做 FP32 提升，交替重叠 |
| 显存/互联 | HBM3 + NVLink | GDDR6 + PCIe | 通信重叠能力差 ~30× |

在 Hopper 上，DeepSeek 把「FP8 GEMM」和「FP32 提升」放进两个交替的 warpgroup，WGMMA 异步发射，TMA 后台喂数据——promotion 的代价被完全藏进 GEMM 的流水线里。在 Ada 上，`mma.sync` 是同步的、没有第二个 warpgroup、没有 TMA，于是 promotion 的那段 `STS.64 → LDS.128 → FMUL/FFMA`（第五节）**只能串行地暴露在关键路径上**，还因为 smem 耗尽堵死了更深流水线（`num_stages>3` 失败）。

![DeepSeek-V3 图 7(b)：低精度 WGMMA 在 Tensor Core 上与 CUDA Core 的 FP32 累加交替进行——promotion 靠两个 warpgroup 交替才能藏进流水线](https://arxiv.org/html/2412.19437v2/fp8-128accumulatorv4.png)

> DeepSeek-V3 图 7(b)：低精度 WGMMA 在 Tensor Core 上与 CUDA Core 的 FP32 累加交替进行——promotion 靠两个 warpgroup 交替才能藏进流水线

旁证写进了 CUTLASS 自身的 kernel 名里：Hopper 的 FP8 GEMM **默认**走 `KernelTmaWarpSpecializedCooperativeFP8BlockScaledAccum`（CUDA Core 累加 + warp 特化），纯 Tensor Core 的 `KernelTmaWarpSpecializedFP8FastAccum` 是「以精度换速度」的可选支——「promotion 需要 warp specialization」不是推断，是 API 签名。

所以「不能走 DeepSeek 的路自建 infra」的准确含义是三层：

1. **不是算法写不出来**。我们已经在 L40S 上把块缩放 FP8 的 fwd/dgrad/wgrad 三条 GEMM 都写出来并过了正确性验证（相对误差 ~3.7%，与 BF16 一致），promotion 也按 CUTLASS `OpMultiplyAdd` 实现。算法层面照抄 DeepSeek 完全可行。
2. **是硬件把「算法便宜」的前提抽掉了**。DeepSeek 的配方在 Hopper 上便宜，是因为 WGMMA + TMA + warp specialization 把 promotion 藏了起来。Ada 没有这三样，promotion 从「被重叠」变成「串行 smem 重排」，1.54× 就是这笔账的账单。
3. **净结果**：同样的算法，Hopper 上比 BF16 快，Ada 上比 BF16 慢 1.6×（203 vs 254 TFLOPS）。自建 infra 的投入产出为负。

一句话收束：**DeepSeek 的路在 Hopper 上是「用硬件藏掉 promotion」，在 Ada 上是「用软件硬扛 promotion」。前者是加速，后者是减速。**

* * *

## 附：关键数字速查

- 形状：T=8192, I=5632, O=2048（MLP 下投影反向）
- BF16 = 1.49 ms（1.00×）；per-tensor cuBLASLt = 0.858 ms（1.73×）；块缩放 Triton = 1.864 ms（0.80×）
- 差距拆分：Triton codegen 1.41× + 块缩放 promotion 1.54×
- FP8 MMA 内部累加器 = FP22（13 位尾数），非 FP32
- promotion 根因 = 细粒度 scale 是矩阵（逼 smem 重排），非 FP22 折算（折算只是寄存器 FADD）
- CUTLASS 对照：`94_ada_fp8_blockwise` 用 tile 标量 scale 绕开重排
- 配置上限：`BM=BN=BK=128, warps=8, stages=3, group=32`，stages>3 因 smem 耗尽失败

* * *

## 参考资料（权威来源）

1. **DeepSeek-V3 Technical Report**（arXiv:2412.19437），§3.3 Low-Precision Training —— 细粒度量化（激活 1×128、权重 128×128）、FP8 GEMM 累加精度 ~14 位、分段提升到 FP32、BF16 优化器/FP32 master、FP8 dispatch。[https://arxiv.org/abs/2412.19437](https://arxiv.org/abs/2412.19437)
2. **SageAttention2: Efficient Attention with Thorough Outlier Smoothing and Per-thread INT4 Quantization**（arXiv:2411.10958）—— 发现 Ada/Hopper 的 FP8 MMA（`mma.f32.f8.f8.f32`）内部累加器实为 FP22（1 符号 + 8 指数 + 13 尾数）。[https://arxiv.org/abs/2411.10958](https://arxiv.org/abs/2411.10958)
3. **NVIDIA CUTLASS** —— `examples/94_ada_fp8_blockwise`（128×128 tile 标量 scale）、`58_ada_fp8_gemm`（per-tensor staged/fast 两臂）、`64_ada_fp8_*`（grouped）。staged accumulation 在 `include/cutlass/gemm/threadblock/mma_multistage.h`。[https://github.com/NVIDIA/cutlass](https://github.com/NVIDIA/cutlass)
4. **NVIDIA PTX ISA 文档** —— FP8 `mma.sync.aligned.m16n8k32` 指令的累加语义。[https://docs.nvidia.com/cuda/parallel-thread-execution/](https://docs.nvidia.com/cuda/parallel-thread-execution/)
5. **LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale**（arXiv:2208.07339）—— 激活离群值是细粒度量化的原始动机。[https://arxiv.org/abs/2208.07339](https://arxiv.org/abs/2208.07339)
6. **SmoothQuant: Accurate and Efficient Post-Training Quantization for LLMs**（arXiv:2211.10438）—— per-channel scale 平滑离群值的方法论。[https://arxiv.org/abs/2211.10438](https://arxiv.org/abs/2211.10438)
7. **Transformer Engine** —— NVIDIA 的 FP8 训练 recipe（Delayed/Current scaling），sm89 上块缩放的 `cc >= 9.0` 门槛出处。[https://github.com/NVIDIA/TransformerEngine](https://github.com/NVIDIA/TransformerEngine)
8. **PyTorch `torch._scaled_mm`** —— per-tensor FP8 GEMM 的 cuBLASLt 入口（本文的 per-tensor 上限）。[https://pytorch.org/docs/stable/generated/torch._scaled_mm.html](https://pytorch.org/docs/stable/generated/torch._scaled_mm.html)
9. **vLLM w8a8 block-scaled GEMM** —— 本仓 `promotion_probe/w8a8_kern.py` 的来源（`_w8a8_triton_block_scaled_mm`，逐字节抽取）。[https://github.com/vllm-project/vllm](https://github.com/vllm-project/vllm)
10. **Colfax Research: DeepSeek R1 and FP8 Mixed-Precision Training** —— 逐条解读 DeepSeek-V3 的 FP8 配方；坐实 Hopper 的 FP8 GEMM **默认**走 CUDA Core 累加（`KernelTmaWarpSpecializedCooperativeFP8BlockScaledAccum`），纯 Tensor Core 的 `FP8FastAccum` 是以精度换速度。[https://research.colfax-intl.com/deepseek-r1-and-fp8-mixed-precision-training/](https://research.colfax-intl.com/deepseek-r1-and-fp8-mixed-precision-training/)
11. **A Comprehensive FP8 Training Recipe for Reasoning-Enhanced Language Models**（arXiv:2509.22536）—— 独立给出「per-tensor / per-block / per-token」三档量化粒度（块量化权重 + token 量化激活），佐证本文 §二的粒度轴。[https://arxiv.org/html/2509.22536](https://arxiv.org/html/2509.22536)
12. **NVIDIA: Floating-Point 8 — An Introduction to Efficient Lower-Precision AI Training** —— E4M3 范围 ±448、E5M2 范围 ±57,344 的出处（本文量化代码里的 `/448` 即由此）。[https://developer.nvidia.com/blog/floating-point-8-an-introduction-to-efficient-lower-precision-ai-training/](https://developer.nvidia.com/blog/floating-point-8-an-introduction-to-efficient-lower-precision-ai-training/)
13. **PyTorch: FP8 Training on AMD GPUs with TorchTitan and TorchAO** —— MI300X 上 rowwise FP8 对 Llama3-8B 只 +13.4%、wgrad 保持 BF16 的跨硬件旁证。[https://pytorch.org/blog/fp8-training-on-amd-gpus-with-torchtitan-and-torchao-upstreaming-performance-improvements/](https://pytorch.org/blog/fp8-training-on-amd-gpus-with-torchtitan-and-torchao-upstreaming-performance-improvements/)

> 数据与脚本：本仓 `promotion_probe/`（块缩放反向 GEMM 探针与调优）、`ab_rowwise/`（torchao float8 整步 A/B）；数字汇总见 `RESULTS.md`；判据与决策树见 `docs/DESIGN.md`。
