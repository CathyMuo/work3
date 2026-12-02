# Work 3

**2026-12-02 第二个实验 `claim_cert_b1_v1`：FEVER 正式运行判定为「测不了（深读无余量）」（理想升级增益 0.0971，门槛 0.10，不放宽），按协议启用备选测试台 HoVer。HoVer 的只读清点已完成并冻结（修订 4：正式集 8,000 条、预审池 4,000 条、储备集 10,004 条，入口启动时逐项核对），实验入口已加 `--testbed hover`，数据读 `datasets/hover/`（CC BY-SA 4.0）。厂内下一步：四卡满载的 HoVer 预审运行（运行期间暂停保活）。** [厂内指南（HoVer 预审运行）](docs/factory/claim_cert_b1_hover.md) · [冻结协议（含修订 1–4 与正式运行记录）](research/protocols/claim_cert_b1.md) · [HoVer 数据与署名](datasets/hover/README.md) · [预审记录（FEVER）](research/protocols/claim_cert_b1_preaudit.json) · [首个实验的揭盲后记录](research/protocols/claim_cert_b0.md) · [决策日志](research/DECISION_LOG.md)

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
