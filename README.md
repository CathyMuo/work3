# Work 3

**2026-12-01 揭盲完成：正式 L = 54/59 = 0.915，按事先写定的规则撤回 PIVOT。卖点改在标签可靠的测试台上重测：第二个实验 `claim_cert_b1_v1` 已在看到任何新数据之前冻结，主测试台 FEVER，备选 HoVer。待厂内用一条 CPU 命令做只读数据清点。** [清点指南](docs/factory/claim_cert_b1_inventory.md) · [冻结协议](research/protocols/claim_cert_b1.md) · [首个实验的揭盲后记录](research/protocols/claim_cert_b0.md) · [决策日志](research/DECISION_LOG.md)

方案 A 答案先验去留检验已于 2026-11-27 判 NO-GO 并收束。 [方案 A 协议](research/protocols/answer_prior_p0.md)

放大差距自博弈 P0a 已判 NO-GO 并停止。

可验证反馈组合已在方法层面停止，记录见[决策日志](research/DECISION_LOG.md)。

历史 Wikipedia 研究已经收束。P0 通过，P1 NO-GO，NCP 已停止，P2 已取消。微批次消融完成，判定 NO EVIDENCE。

- 历史方向为零数据自博弈搜索智能体。 [P1 诊断协议](research/protocols/P1_noise_diagnosis.md)
- 基线：Dr. Zero（facebookresearch/drzero @ `98c4a6d`，verl 0.5 + SGLang）。
- 历史多跳证据诊断见 [决策记录](research/DECISION_LOG.md)和[厂内回复 #15](docs/factory/REPLY_20261116_fb15.md)。
- 家服实验：[Wikipedia 输入审计与冻结回放](docs/RSI_wikipedia_home.md)
- 看板：`bash scripts/run_board.sh` → http://127.0.0.1:8766/（只读服务：研究说明 + 实时进度）
- 目标：ICML 2027（纯方法论文）。

仓库：https://github.com/CathyMuo/work3（公开，原名 work3_byd）。协作方式与工作2相同：家服开发并推送，厂内 4×H800 拉取运行、回传汇总。
