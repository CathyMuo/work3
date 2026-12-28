# DGR 第一批 · G0-B 降档接续

**2026-12-28，本轮降档已技术停止。** B1f 的补充种子发生非有限更新，保留原档和降档现场。本页的命令为执行记录，后续实验待另行安排。

本次执行时，正常档 `train-b0-s2` 已因非有限更新停止，运行甲已完成参照评测。

依据为[冻结协议 DGR-P1-v1.2 第三节](../../research/protocols/dgr_p1_v1_2.md)及[决策日志](../../research/DECISION_LOG.md)中 2026-12-22 的 `DGR_G0_R1_NONFINITE_IS_TECHNICAL_STOP`。入口因非有限更新报技术停止，失败运行没有有效成绩。按事前规则裁决视同正常档 B0 崩溃，进入第 3.4 节已规定的降档。协议 SHA-256 仍为 `2caa2583fadca09b5b4482d05d33a44cbe4da9f47a4b3dc96e014e2a81342b9b`。

## 1. 拉取并核对版本

在原 work3 代码仓库根目录、同一终端逐段执行。先确认在 main、工作树干净、前次进程已退出，无人同时运行本项目。遇到本地修改、拉取失败或版本不符，保留现场并回传。第一条拉取命令为

```bash
git pull --ff-only origin main
git rev-parse HEAD
git log -1 --format=%H -- work3/dgr_run.py scripts/dgr/run_g0b.sh tests/test_dgr_fallback.py
```

第二行应得到本次交付的 main 提交号。第三行应得到代码提交 `9af33506152118ded0ecad710aacd043ec34c026`。后续指南和看板提交不改变代码。不要回退到旧代码。拉取后按原离线环境运行。

```bash
export DGR_PYTHON=/root/develop/persistent-miniconda3/envs/searchr1/bin/python3
export WIKI_RSI_ROOT=/root/develop/workspace/work3/outputs/wiki_rsi
unset INIT_GLOBAL_STEP
OUT="$WIKI_RSI_ROOT/dgr-g0"
```

## 2. 只读核验，先留证据

原目录中保留 `runs/train-b0-s1/`、`runs/train-b0-s2/` 的全部内容，包括检查点、配置、事件、逐步记录、扫描结果、训练全日志及已有的各卡日志。保留原先所有摘要和回传包。不要移动、删改、重命名或手工重建。原 s1 只作审计，不评末点。原 s2 不重跑，不补原 s3。不得把原档权重、成绩或优化器状态带入降档。

```bash
df -h "$OUT"
sha256sum "$OUT"/{dgr_g0b,g0r,dryrun,eval_tool,selftest}.json "$OUT"/bundle_dgr_g0b/return_bundle*.txt
sha256sum "$OUT"/runs/train-b0-s{1,2}/{settings.json,train.log,log_scan.json,steps.jsonl}
bash scripts/dgr/run_g0b.sh --check-b0-fallback
```

- 保存上述终端输出。检查点需全部保留，预留足够空间存放最多六个新检查点，入口要求每次新运行前至少有 40 GB 余量。不要靠清理原档腾空间。
- 预检不占卡、不写文件。应为 `PASS`，`source.run=train-b0-s2`、`steps=200`、`tool=sampler`、`r0_run=eval-init-sampler`。它核对原 STOP 摘要、原包分块与各节散列、配置、原日志重扫、干跑与 R0。缺文件、散列不符、原日志无法佐证或来源变化即停，回传终端原因。此时不会覆盖旧包，也可能没有新包。
- 同行 `diagnostics_90_100` 从可用的原始日志读取第 90–100 步梯度范数、损失、KL、裁剪、跳步与旧策略相对参考策略的对数概率平均绝对差。空字段或 `unavailable` 表示缺记录。驱动指标不能代表所有卡。若有各卡记录，另附脱敏的首次非有限、跳步、同步异常或设备报错的时间与步号。勿传完整日志、环境变量、问答文本或验证指标。未定位根因，发现独立实现或设备故障时先停报。

## 3. CPU 单测与离线自测

```bash
"$DGR_PYTHON" -B -m unittest discover -s tests -p 'test_dgr_*.py' -q
"$DGR_PYTHON" -B -m work3.dgr_run selftest
"$DGR_PYTHON" -B -c 'from work3 import dgr_run as d; print(d.code_fingerprint(d.REPO, d.CODE_FILES)[0], d.protocol_digest())'
```

预期 314 项，结果为 `OK`，报告跳过项。仓库已补空的 `tests/__init__.py`，避免试验环境中同名的第三方包遮蔽测试目录。离线自测应为 `PASS`。代码指纹应为 `4ce878a475ace504e7dcff8df673fda47cc5aea72882adad26102fc47d2dcf0a`，协议散列见文首。任一不符就停。

## 4. 四卡自检

确认独占四张 H800 的排期，暂停保活及其自动拉起，检索服务全程保持运行。先核实状态，不要终止其他任务。若保活已停，只查状态。

```bash
bash /root/sr1_overlay/keepalive_up.sh down
bash /root/sr1_overlay/keepalive_up.sh status
nvidia-smi
```

仅在检索服务正常、保活停止、四卡除检索外空闲时继续。代码指纹已变，必须重新自检。先将原自检的 `selftest.json` 另存一份，旧自检回传包和摘要仍留在原处。

```bash
cp -pn "$OUT/selftest.json" "$OUT/selftest.before_b0_fallback.json"
bash scripts/dgr/run_g0a.sh --selftest
```

终端必须为 `PASS`，新 `selftest.json` 应带本次指纹且 `census=true`。立即保留并回传 `bundle_dgr_g0a_selftest_fallback/`。自检会复用相同配置下可复用的产物。无须重选工具、重测 R0、重跑干跑、G0-C、F3 或参照评测。

## 5. 单独启动降档

```bash
bash scripts/dgr/run_g0b.sh --resume-b0-fallback
```

入口再次核验证据。已有降档命令运行时，重复启动会直接停止并报告锁占用，原运行继续执行。每个新种子均从 INIT 的第 0 步开始，跑满 200 步，训练与评测参数按冻结配置，四卡全用。只评末检查点，沿用已定的贪心采样模块与 R0。筛选只读 TEST-S，TEST-C 继续封存。

| 顺序 | 运行 | 学习率 | KL | 验收 |
|---|---|---|---|---|
| 1 | `train-b0f-s1` 到 `train-b0f-s3` | 5e-7 | 0.005 | 三训三评。任一 TEST-S M6 低于 R0 超过 3 点，或末 20 步训练 EM 均值低于前 20 步的一半，降档仍崩溃，收束续训 |
| 2 | `train-b1f-s1`、`train-b1f-s2` | 1e-6 | 0.005 | 仅在 B0f 稳定后运行。两种子 M6 均值比 B0f 三种子均值高至少 0.5 点才选 B1f |
| 3 | `train-b1f-s3` | 1e-6 | 0.005 | 只在 B1f 入选时补第三种子。否则直接取 B0f |

各臂先训完再评，评测目录在训练名后加 `-eval`。顺利完成共 5 训 5 评或 6 训 6 评，每评 51,713 行。以此前一次训练约 5.31 小时、相近 3B 评测约 0.48–0.58 小时外推，前三训三评约 17–18 小时，全部约 29–36 小时，另计自检、排队与中断。均为估计，降档尚无实测。

- `PASS` 时查看 `g0b_fallback.json`。应只有 `fallback` 配置。按 3.6 以 B* 三种子和种子 1、2 的逐题差，取 3、5、8 对中合成标准误不超过 0.377 的最小值。8 对仍超才是 `UNDERPOWERED`，此时终端仍可为 `PASS`，停下回传，勿开启后续训练或自行改门槛。
- `STOP`、`FAIL`、`REFUSED` 均停下回传。非有限更新没有有效成绩，不跳过种子、不改选另一臂、不再降档、不回正常档。任何训练超过一小时无新步骤且未到 200 步，先回传脱敏日志末段，勿另开任务。
- 仅普通外部中断且原进程已退出、无技术停止时，核对同一环境、版本和四卡状态后重发本节同一命令。匹配的已完成运行复用，未完成的训练从 INIT 重做，采样评测按分块续接。遇到新的非有限停止或降档崩溃须保留全部现场，禁止重跑。

## 6. 结束与回传

所有进程退出后，按四卡排期恢复保活并查状态。若资源已交给其他任务，先协调，避免重叠占卡。

```bash
bash /root/sr1_overlay/keepalive_up.sh
bash /root/sr1_overlay/keepalive_up.sh status
```

1. 回传两个提交号、指纹、协议散列、只读预检及诊断输出、单测和离线自测结果、自检和降档各自的终端末行 JSON、最终保活及检索状态。
2. 分两次回传 `$OUT/bundle_dgr_g0a_selftest_fallback/` 和 `$OUT/bundle_dgr_g0b_fallback/` 内全部 `return_bundle*.txt`，每块原样保存，按序完整回传。各阶段失败也回传已有包。预检或准入失败只传当次错误，不把旧包当新包。
3. 新摘要为 `dgr_g0a_selftest_fallback.json`、`dgr_g0b_fallback.json`。降档来源 `g0b_fallback_source.json` 及结果 `g0b_fallback.json` 在生成后随包回传。提前停止时可无结果文件。所有检查点、逐题记录和完整日志保留在原设备。
