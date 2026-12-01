# promotion_probe —— 块缩放 FP8 反向 GEMM 探针与调优

回答「L40S 上块缩放 FP8 的反向 GEMM 到底慢在哪」。三个脚本 + 一份 vendored kernel + 数据快照。

## 文件

| 文件 | 作用 |
|---|---|
| `w8a8_kern.py` | 块缩放 FP8 GEMM kernel（`w8a8_block_scaled_mm` + `DEFAULT_CONFIG`），从 vLLM 0.26.0 `_w8a8_triton_block_scaled_mm` 逐字节抽取，免 `import vllm` |
| `probe.py` | 正确性探针：`quantize`/`decode`/`multiply` + 一个 `Linear` autograd Function，fwd/dgrad/wgrad 对 fp64 参考 |
| `bench_io.py` | 单点反向耗时：MLP 下投影 T=8192,I=5632,O=2048，各臂 21 次取中位数 + 显存峰值 |
| `tune_bwd.py` | BM×BN×BK×warps×stages×group 配置扫描 |
| `data/` | 结果快照（见下表） |

## 运行

三个脚本都以「`w8a8_kern.py` 所在目录」作为 `argv[1]`（本目录就是 `.`）。需 1×L40S（`torch.cuda.get_device_capability() == (8, 9)`）、torch 2.5.1+cu121、triton 3.1.0。

```bash
python probe.py .                 # 正确性，打印/输出 JSON
python bench_io.py .              # 单点反向耗时，写 backward_io.json 到当前目录
python bench_io.py . --interleave # 交错 A/B 三轮轮换，写 backward_interleaved.json
python tune_bwd.py .              # 配置扫描，写 tune_bwd.json
```

## 依赖关系

`bench_io.py` 与 `tune_bwd.py` `import probe.quantize` 和 `w8a8_kern.w8a8_block_scaled_mm`；`probe.py` 只依赖 `w8a8_kern.py`。

## 数据快照

| 文件 | 内容 |
|---|---|
| `data/result.json` | 正确性（fwd/dgrad/wgrad vs fp64 + witness 32772） |
| `data/backward_io.json` | 各臂耗时 + 显存峰值 |
| `data/backward_interleaved.json` | 交错 A/B 消 warmup 漂移 |
| `data/sass.txt` | `STS.64 → LDS.128 → FMUL/FFMA` 反汇编片段（坐实 smem 重排） |

数字汇总与结论见 [`../RESULTS.md`](../RESULTS.md) 与 [`../docs/DESIGN.md`](../docs/DESIGN.md)。
