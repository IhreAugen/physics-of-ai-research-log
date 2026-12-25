# 研究历史

- [2026-12-06｜起点与已搁置的扩散旁支](logs/2026-12-06-origin.md)
- [2026-12-07｜单层模型：填充、线索权重和前后向干预](logs/2026-12-07-packed-cue.md)
- [2026-12-08｜两层模型：把键和标签分开，控制填充位置](logs/2026-12-08-early-binding.md)
- [2026-12-09｜同一次早期修复，经 K 路由还是 V 内容传下去](logs/2026-12-09-downstream-routing.md)
- [2026-12-10｜论文行为对照及预注册方向](logs/2026-12-10-literature-and-next-test.md)

以上为按可复算阶段整理的公开日志。没有把私人对话、原始工作笔记、电子邮箱或大模型权重放入仓库。

## 2026-12-24 阶段补录

[本次独立探索/协作研究归档](logs/2026-12-24-collected/README.md)：真实 Pythia-410M 冻结面板负结果、12 月 10–22 日历史摘要、证据与复跑说明；不将弱原生绑定解释为普遍机制。

## 2026-12-24 · Qwen 的单 token 误判与显式答案对照

[初始方案](logs/2026-12-24_word_event/PREREGISTRATION.md)仅有 1/12 组通过单 token 门槛。看到无上下文的分词现象后，追加[词首概率检验](logs/2026-12-24_word_event/WORD_EVENT.md)，实际完成 8 个事实问题和 32 个假想首都条件。原有 144 条贪心续写暴露出间接题的困难，随后登记[配对对照](logs/2026-12-24_word_event/MATCHED_CONTROL.md)。两种显式提示都救回了全部 13 个失败样例。保留原始失败、后续对照及各阶段哈希。[完整记录](logs/2026-12-24_word_event/README.md) · [复核与限制](RESEARCH_PLAN.md)

## 2026-12-25 · 国家提示与中间层交换

[主实验](logs/2026-12-25_country_bridge_midpoint/PREREGISTRATION.md)的国家提取只达到 9/16，随后登记[记录顺序对照](logs/2026-12-25_country_bridge_midpoint/ORDER_FOLLOWUP.md)。两种助手预填都能稳定给出相应首都后，登记[固定中点干预](logs/2026-12-25_country_bridge_midpoint/MIDPOINT_PREREG.md)。保存原有失败、64 组词首事件、32 个方向和 128 条干预续写。[实验全文](logs/2026-12-25_country_bridge_midpoint/README.md) · [复核脚本](reproduce/verify_country_bridge.py)
