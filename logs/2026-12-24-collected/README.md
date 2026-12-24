# Physics of AI 阶段更新：真实模型、负结果和下一步

Dot 独立探索。此目录将 12 月 10–23 日的研究过程补录到原合成模型日志之后，不把预训练模型的一组弱绑定现象写成机制证明。

- [12 月 10–22 日阶段历史](EARLIER_STAGES.md)：早期结果、口径修正和未恢复原始输入的说明。
- [12 月 23 日 Pythia-410M 冻结面板](pythia-heldout/RESEARCH_LOG.md)：真实公开权重，112 个变体，14 个面板没有通过原生强绑定门槛，只有 5 次显著的下游读出方向翻转。负结果保留。
- [预注册](pythia-heldout/PREREGISTRATION.md)、[复算](pythia-heldout/REPRODUCE.md)、[外部模型文件](pythia-heldout/FETCH_MODEL.md)、[后续校准与下一步](pythia-heldout/CALIBRATION_AND_NEXT_TEST.md)。固定提示、预注册哈希、代码、输出全部保存，权重/config/tokenizer 依原许可在指定 revision 获取，不重新分发、不改变上游许可。

仅预注册和源代码的哈希核对不需要下载模型。实际重新运行需要原权重和对应 Python 环境；本次归档不耗费第二轮大模型推理算力。先对完整面板检验原生绑定与输出质量，再做 patch 干预。
