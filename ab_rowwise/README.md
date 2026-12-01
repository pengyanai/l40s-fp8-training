# ab_rowwise —— torchao float8 整训练步 A/B

torchao 的 float8 **rowwise / tensorwise** 与 **bf16** 三臂整训练步对比（含 `torch.compile` + 时钟/功耗采样）。

## 运行

```bash
python ab.py <D> <FF> <L> <B> <S>
# 例：python ab.py 1024 4096 4 2 256
```

- `D` 隐层维度，`FF` 前馈维度，`L` 层数，`B` batch，`S` 序列长度。
- 预注册口径：主口径 = warmup 后 `STEPS` 步的中位数；决策闸门 = rowwise 对 bf16-compiled ≥ 1.15×；bf16 复跑一次标定顺序漂移。
- 依赖 `torchao`（`Float8LinearConfig.from_recipe_name`），需 1×L40S。

## 与 promotion_probe 的分工

- `promotion_probe/`：**块缩放** FP8 反向 GEMM 的底层代价（为什么块缩放慢）。
- `ab_rowwise/`：**rowwise/tensorwise**（非块缩放）在真实整训练步里的端到端表现。

两者合起来覆盖「块缩放（准但慢）→ rowwise（中间档）→ per-tensor（快但可能不准）」的粒度轴。
