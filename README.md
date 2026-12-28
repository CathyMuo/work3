# Work 3

**2026-12-28，F2 的 QTA-0 与朴素迁移对照已实现，待厂内执行。** 冻结搜索智能体和段落索引，比较用实际搜索查询或原题训练 E5 查询塔后的效果。先按[厂内指南](docs/factory/dgr_qta.md)拉取和核对版本，再用[专用入口](scripts/dgr/run_qta.sh)分阶段执行。四卡实测、开发门控与 TEST-S 读数均待回传。

G0-B 降档后 B1f 补充种子技术停止，未产出 B* 和筛选种子数。保留现场，不重跑。当前 F2 只比较冻结 INIT，不依赖该续训基线，不开启 F1 或 QTA-1。TEST-C 继续封存。[冻结协议](research/protocols/dgr_p1_v1_2.md) · [决策日志](research/DECISION_LOG.md) · [实时状态](research/STATE.json)

## 历史记录（以下状态均为当时结论）

**2026-12-04 检索平滑第一轮诊断（`rspo_diag_v1`）判定为「测不了（无近失）」（`UNTESTABLE_NO_NEARMISS`），按协议收束；下一步方向未定，当前无待执行实验。** 运行 `rspo-diag-run1`（反馈 #74，`c08ef79`）：可匹配全错组里近失占比 228/969 = 0.2353（门槛 0.25）；扰动检索相对确定性检索的全错组转出差 34/995 = 0.0342（门槛 0.05）。不放宽、不重跑，A4 短训未触发。 [汇总记录](research/results/rspo_diag_summary_20261203.json) · [冻结协议](research/protocols/rspo_diag_v1.md) · [厂内指南（已收束）](docs/factory/rspo_diag.md) · [决策日志](research/DECISION_LOG.md)

**2026-12-03 方案 B 正式收束（`claim_cert_b1_v1`）：主测试台 FEVER 正式运行判定为「测不了（深读无余量）」（理想升级增益 0.0971 < 0.10）；备选测试台 HoVer 的预审运行（反馈 #73）经标签预审判定为不通过（`FAIL` / `UNTESTABLE_LABELS`，标签噪声地板 0.163322 > 0.05，预审记录已入库），按协议不做 HoVer 正式运行。双测试台均测不了，按冻结协议第九节第 2 条不再找第三个测试台，方案 B 卖点记为「在标准测试台上测不了」并收束，当时无待执行实验。** [冻结协议（含修订 1–4 与收束记录）](research/protocols/claim_cert_b1.md) · [HoVer 预审记录](research/protocols/claim_cert_b1_hover_preaudit.json) · [FEVER 预审记录](research/protocols/claim_cert_b1_preaudit.json) · [厂内指南（已收束，无需正式运行）](docs/factory/claim_cert_b1.md) · [HoVer 数据与署名](datasets/hover/README.md) · [首个实验的揭盲后记录](research/protocols/claim_cert_b0.md) · [决策日志](research/DECISION_LOG.md)

方案 A 答案先验去留检验已于 2026-11-27 判 NO-GO 并收束。 [方案 A 协议](research/protocols/answer_prior_p0.md)

放大差距自博弈 P0a 已判 NO-GO 并停止。

可验证反馈组合已在方法层面停止，记录见[决策日志](research/DECISION_LOG.md)。

历史 Wikipedia 研究已经收束。P0 通过，P1 NO-GO，NCP 已停止，P2 已取消。微批次消融完成，判定 NO EVIDENCE。

- 历史方向为零数据自博弈搜索智能体。 [P1 诊断协议](research/protocols/P1_noise_diagnosis.md)
- 基线：Dr. Zero（facebookresearch/drzero @ `98c4a6d`，verl 0.5 + SGLang）。
- 历史多跳证据诊断见[决策记录](research/DECISION_LOG.md)。
- 家服实验 Wikipedia 输入审计与冻结回放已收束。
- 2026-12-09 清理：已收束方向的运行入口、厂内指南、模块与单测从 main 删除（RSI / Wikipedia；Dr. Zero P0–P2 的指南、厂内回复与单测；放大差距；预算 RLVR；可验证反馈组合；决策检验；持续 RLVR 的入口），删除前的完整版本见提交 `3c1b1d0`；冻结协议与决策日志都保留。
- 看板：`bash scripts/run_board.sh` → http://127.0.0.1:8766/（只读服务：研究说明 + 实时进度）
- 目标：ICML 2027（纯方法论文）。

仓库：https://github.com/CathyMuo/work3（公开，原名 work3_byd）。协作方式与工作2相同：家服开发并推送，厂内 4×H800 拉取运行、回传汇总。
