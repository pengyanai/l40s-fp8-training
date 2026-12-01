# l40s-fp8-training

> L40S（sm89 / Ada）上 FP8 训练的可行性实测：**块缩放 FP8 反向慢于 BF16 约 1.6×，只有 per-tensor 反超但不准** —— 数据、脚本与判据。

## 是什么

回答一个问题：**L40S 能不能像 DeepSeek-V3 在 Hopper 上那样做 FP8 训练？值多少、代价是什么？**

结论是两句话：

- **快的那个（per-tensor）不准** —— 离群值把 per-tensor 量化精度压过训练关。
- **准的那个（块缩放）慢** —— 细粒度 scale 逼出 smem 重排，净得 203 TFLOPS < BF16 cuBLAS 254 TFLOPS，慢 1.6×。

所以 L40S 训练侧继续用 BF16，是唯一站得住的选项。完整推导见 [docs/fp8-training-l40s.md](docs/fp8-training-l40s.md)。

## 价值

- **一条可复用的判据**：FP8 训练在 sm89 上「快的那个不准、准的那个慢」，两头堵死，不是调调参数能成的。判据与根因见 [docs/DESIGN.md](docs/DESIGN.md)。
- **可复现的脚本与原始数据**：块缩放 FP8 反向 GEMM 的正确性探针、单点耗时、调优扫描、torchao rowwise 整步 A/B，均带数据快照。
- **权威参考**：结论对得上 DeepSeek-V3、SageAttention2、CUTLASS、TransformerEngine 的公开材料，链接齐全（见分享文档末尾）。

## 怎么用

两个独立实验，都跑在 **1×L40S**（sm89）上，依赖 `torch 2.5.1+cu121`、`triton 3.1.0`。

### 1. 块缩放 FP8 反向 GEMM（`promotion_probe/`）

正确性 + 单点耗时 + 配置扫描。三个脚本都以「w8a8_kern.py 所在目录」作为 `argv[1]`，即当前目录 `.`：

```bash
cd promotion_probe
python probe.py .                 # 正确性：fwd/dgrad/wgrad 对 fp64 参考，输出 JSON
python bench_io.py .              # 单点反向耗时（dgrad+wgrad），写 backward_io.json
python bench_io.py . --interleave # 交错 A/B 消 warmup 漂移，写 backward_interleaved.json
python tune_bwd.py .              # BM×BN×BK×warps×stages×group 配置扫描，写 tune_bwd.json
```

`w8a8_kern.py` 是从 vLLM 0.26.0 逐字节抽取的块缩放 FP8 GEMM kernel（`_w8a8_triton_block_scaled_mm`），为免去 `import vllm` 的依赖而单独 vendor，见 [promotion_probe/README.md](promotion_probe/README.md)。

### 2. torchao float8 rowwise/tensorwise 整步 A/B（`ab_rowwise/`）

torchao 的 float8 rowwise / tensorwise / bf16 三臂整训练步（含 `torch.compile` + 时钟/功耗采样），对比真实步时：

```bash
cd ab_rowwise
python ab.py <D> <FF> <L> <B> <S>
# 例：python ab.py 1024 4096 4 2 256
```

## 目录结构

```
├── README.md                     # 本文件：是什么 / 价值 / 怎么用
├── RESULTS.md                    # 全部实测数字汇总
├── docs/
│   ├── DESIGN.md                 # 设计原理与判据（为什么结论成立）
│   └── fp8-training-l40s.md      # 技术分享文章（含 DeepSeek-Hopper diff + 权威参考）
├── promotion_probe/              # 块缩放 FP8 反向 GEMM：脚本 + 数据
└── ab_rowwise/                   # torchao float8 整步 A/B
```

## 环境

| 项 | 值 |
|---|---|
| GPU | NVIDIA L40S（sm89，compute capability 8.9） |
| torch | 2.5.1+cu121 |
| triton | 3.1.0 |
| 测点形状 | T=8192, I=5632, O=2048（MLP 下投影反向 dgrad+wgrad） |

> 数据快照见 `promotion_probe/data/`；完整数字见 [RESULTS.md](RESULTS.md)。
