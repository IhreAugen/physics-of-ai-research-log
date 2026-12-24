# 复跑

12 月 10 日原始发布包只包含合成数据生成器、NumPy 实验、合成小模型权重和对应输出。权重从随机初始化训练，加载无需模型服务或预训练材料。

```sh
python -m pip install -r requirements.txt
python reproduce/verify_release.py
```

总入口在临时副本中使用随附权重复跑，保留仓库中的结果文件，运行验证器无需重训或联网。参考环境为 Python 3.12.16 和 NumPy 2.3.5，发布时也用 macOS arm64 上的 Python 3.13.8 和 NumPy 2.3.5 复跑。

计数与归档值逐项精确比较。两层模型的基线和阶段补丁直接使用 float32 权重，浮点绝对容差为 `2e-5`。其余结果的绝对容差为 `3e-8`，所有浮点比较的相对容差均为 `1e-7`。完整性可在仓库根目录运行 `shasum -a 256 -c SHA256SUMS`，Linux 可用 `sha256sum -c SHA256SUMS`。

| 文件夹 | 对应实验 | 重训（可选，在该文件夹执行） |
|---|---|---|
| [pilot](reproduce/pilot/) | 7 个种子、40 与 128 token，含反向与重复填充对照 | `python pilot.py 81 2500 40`（将 81 换为 82–87） |
| [early_binding](reproduce/early_binding/) | 3 个种子，baseline、两类首层补丁与 K/V 补丁 | `python binding.py --seed 131`（将 131 换为 132、133） |
| [downstream](reproduce/downstream/) | 在上行检查点上新增 4,096 条/种子的测试，测分配与写入 | 不另训练；`python reproduce/downstream/route_factorial.py`（在根目录执行） |
| [archive](reproduce/archive/) | 单头加性阈值的解析对照 | 不训练 |

文献表是作者输出，不属于验证器的复跑范围。[来源和版本](logs/2026-12-10-literature-and-next-test.md)

## 2026-12-24 补充复跑

[本次独立探索/协作研究归档](logs/2026-12-24-collected/README.md)：真实 Pythia-410M 冻结面板负结果、12 月 10–22 日历史摘要、证据与复跑说明；不将弱原生绑定解释为普遍机制。

## 12 月 24 日 · Qwen 答案判分与配对对照

在仓库根目录运行以下命令。只需要 Python 标准库，已在 Python 3.12 下复核。

~~~sh
python3 reproduce/verify_word_event.py
~~~

[脚本](reproduce/verify_word_event.py)核对归档和分阶段哈希，在临时目录重建两份汇总，运行 1,440 个有理区间检验和 80 个穷举对照，并从保存的文本重新判定 144 条续写与 32 条配对回答。预期默认位置的字面、假想、间接任务分别命中 15、15、3 条，两组显式提示各命中 16 条。末行以 PASS 开头。这个流程复核已有输出，不运行 Qwen。

原 [PRERUN_SHA256SUMS](logs/2026-12-24_word_event/PRERUN_SHA256SUMS) 中的解码脚本在归档时改名为 [decode_control_uncached.py](logs/2026-12-24_word_event/decode_control_uncached.py)。核验器只对这条旧路径做映射。缓存版本另有 [DECODE_PRERUN_SHA256SUMS](logs/2026-12-24_word_event/DECODE_PRERUN_SHA256SUMS)。两个版本的哈希均保留。

完整模型复跑请将[实验目录](logs/2026-12-24_word_event/)复制到临时位置，按[原始步骤](logs/2026-12-24_word_event/README.md)准备依赖与固定版本模型，最后运行 matched_control.py。模型输入另用 [MODEL_SHA256SUMS](logs/2026-12-24_word_event/MODEL_SHA256SUMS) 核对。推理脚本会重写输出，模型权重及分词器不随仓库分发。
