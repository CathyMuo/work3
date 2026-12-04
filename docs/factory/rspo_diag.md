# 厂内运行：检索平滑第一轮诊断（`rspo_diag_v1`）

> **本轮已完成并收束（2026-12-04），无需再运行。** 正式运行 `rspo-diag-run1`（反馈 #74）判定为 `UNTESTABLE_NO_NEARMISS`（测不了：无近失）；按协议不放宽、不重跑，A4 未触发。结果见[决策日志](../../research/DECISION_LOG.md)与[汇总记录](../../research/results/rspo_diag_summary_20261203.json)。以下保留运行时的指南原文。

单一入口、一轮跑完。入口先只用 CPU 做清点（S0，数分钟）：清点不过就写出清点文本包、以退出码 4 结束，**一张显卡都不占**；清点通过后自动进入四卡抽样（S1）、σ₀ 自动定标、S2 两个世界重跑、可选并报臂、分析与打包。门槛与读数的定义见[冻结协议](../../research/protocols/rspo_diag_v1.md)。

- **只推理，不训练，不联网。** 不带入任何新资产。
- **四卡满载，运行期间请暂停保活训练。** 预计约 1–1.5 小时（推算，首次实测后更新），硬上限 4 小时。
- **不要中途看结果决定下一步：** S1、定标、S2 不看前两条判据的结果，一律跑完。

## 一、冻结条件

- 四张 H800 全开，暂停保活；运行结束后再恢复。
- GPU 0 上常驻的检索服务也须暂停（启动检查要求每张卡已用显存不超过 1,024 MiB）；实验结束后先拉起检索服务，再拉起训练。
- 入口设了离线环境变量（`HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`、`VLLM_NO_USAGE_STATS=1`、`DO_NOT_TRACK=1` 等），不下载任何东西。
- 协议参数（样本量、门槛、σ 的定标规则、提示与交互契约、解码参数）全部写死在代码里。命令行只有路径、批量参数与两项显存兜底（`--gpu-memory 0.65`、`--search-query-block 1024`），**没有改样本量、门槛、σ 或跳过阶段的参数**。
- 工作区干净（`git status --porcelain` 无输出）；运行名须形如 `rspo-diag-<小写字母、数字、连字符>`，目录已存在即拒绝启动。
- 正式运行名固定为 `rspo-diag-run1`。**一旦得到研究判定（见第五节），不得重跑**；技术原因的 `INCOMPLETE` 或中途停下，可换新运行名、用同一份代码与参数重跑。

## 二、需要在厂内已有的东西

| 名称 | 位置 | 说明 |
| --- | --- | --- |
| FlashRAG 数据目录 | 此前数据清点 `--root` 用过的那个目录 | 含 `nq/train.jsonl`、`hotpotqa/train.jsonl`（两者去重后各须 ≥ 50,000 条），评测集有则清点 |
| 语料准备产物 | `$WIKI_RSI_ROOT/answer-prior-prepare/` | 汇总判定须为 `READY`，含 `offsets.npy` |
| 已存语料向量 | `/root/develop/workspace/answer-prior-index`（其中 `e5/` 的分片与清单） | 不重新编码 |
| wiki-18 语料 | `$DRZERO_DIR/corpus/wiki-18.jsonl` | |
| 策略模型 | Qwen3-4B | 与方案 B 主臂相同的路径 |
| 检索编码器 | e5-base-v2 | 与已存向量同一份（逐文件散列须一致） |
| 可选：Search-R1 v0.3 3B GRPO 检查点 | 若知道路径就加 `--searchr1-ckpt <目录>` | 不知道不用管，入口会按固定规则查找；缺失不影响判定 |
| 可选：训练链路解释器 | 已知的 verl 环境可用 `--chain-python <python>`（可多次），Search-R1 仓库可用 `--searchr1-dir <目录>` | 只记录版本供下一步规划，不阻断 |

Python 环境与此前方案 B 的运行相同（`AP_PYTHON`），需要 `vllm`、`torch`、`transformers ≥ 4.51`、`numpy`；`pyarrow` 仅在需要读训练 parquet 时用到。`WIKI_RSI_ROOT` 须指向含 `answer-prior-prepare/` 的那个目录（运行结果也写在这里）。运行目录所在盘剩余空间须 ≥ 20 GiB。

## 三、运行

在 Work3 仓库根目录依次执行：

```bash
git fetch origin refs/heads/main && git merge --ff-only FETCH_HEAD
git rev-parse HEAD          # 应为家服交付的提交号
git status --short          # 应无输出

export AP_PYTHON=/path/to/amp-env/bin/python
export WIKI_RSI_ROOT="$PWD/outputs/wiki_rsi"
export DRZERO_DIR=/root/develop/workspace/drzero

# 1. 单元测试（CPU，约 1 分钟）：应全部 OK，共 142 项
$AP_PYTHON -m unittest discover -s tests -p "test_rspo_*.py"

# 2. 暂停保活后启动（四卡，约 1–1.5 小时）
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/run_rspo_diag.sh run --id rspo-diag-run1 \
  --data-root /path/to/FlashRAG_datasets --corpus "$DRZERO_DIR/corpus/wiki-18.jsonl" \
  --index-root /root/develop/workspace/answer-prior-index \
  --policy /path/to/models/Qwen3-4B --e5 /path/to/models/e5-base-v2
echo "exit=$?"
```

批量设置按惯例拉满（`max_num_seqs=1024`、`max_num_batched_tokens=131072`），检索分块为 1,048,576 篇 × 2,048 条查询。**显存比例默认 0.72（低于惯例的 0.92），因为精确检索要与生成同卡常驻**，请不要调高。

## 四、这一步做什么

1. **S0 清点（CPU）：** 训练集与评测集的行数、字段与去重计数，语料、已存向量、策略模型、编码器、环境与硬件，以及训练链路、检查点、第二骨干的清点（后三项只记录）。
2. **S1 抽样（四卡）：** NQ、HotpotQA 训练集各按散列取 1,000 题，每题 5 条轨迹（温度 1.0，最多 4 次检索加一次收尾，展示前 3 篇）。
3. **σ₀ 定标（CPU 多进程）：** 用 S1 的检索池自动求扰动温度，使扰动前 3 与原前 3 的平均重合为 0.60。
4. **S2 重跑（四卡）：** 全错组与 500 个其他组，分别在确定性检索与按 rollout 固定噪声的扰动检索下各跑 5 条，两个世界采样种子相同。
5. **可选并报臂（四卡）：** 找到 Search-R1 检查点且已用时不到 3 小时才跑；失败、缺失或超时都只记录。
6. **分析（CPU）：** 计算全部读数、有效性与判定，抽取少量样例。
7. **打包：** ASCII 文本包，单片不超过 90,000 字节。

**进度：** 阶段时间线（各阶段状态、已完成/总数、起止时间）写在 `$WIKI_RSI_ROOT/rspo-diag-run1/progress.json`，终端可直接 `cat` 查看；现有看板不识别本实验的阶段名，不会显示它。运行期间不显示任何读数。

## 五、预期输出与验收

终端最后一行是一条 JSON：

```text
{"verdict": ..., "exit_code": ..., "run": "rspo-diag-run1", "code_fingerprint": ...,
 "validity": {...11 项...}, "gates": {"A1": {num, den, pass}, "A2": ..., "A3a": ..., "A3b": ...},
 "sigma0": "...", "bundle": [{"path", "bytes", "sha256"}, ...], "bundle_total_sha256": ...,
 "seconds": {各阶段用时}}
```

| 退出码 | `verdict` | 含义 |
| --- | --- | --- |
| 0 | `UNTESTABLE_NO_PLATEAU`、`UNTESTABLE_NO_NEARMISS`、`NO-GO`、`PASS_TO_A4` | 研究判定（运行有效） |
| 1 | `INCOMPLETE` | 有效性条件有一项不满足（看 `validity` 里哪一项为 `false`） |
| 2 | `REFUSED` | 启动前拒绝，什么都没写（原因在 `reasons`） |
| 3 | `INCOMPLETE` | 运行中途因错误停下（已写 `incomplete.json` 与部分文本包） |
| 4 | `INCOMPLETE` | S0 清点不过，未占用显卡（最后一行含 `"stage": "S0"` 与 `reasons`） |

**验收（通过 = 退出码 0）：**

- 单元测试 142 项全部 OK；
- 最后一行的 `validity` 全部为 `true`（协议第十一节十项，第 1 项在这里分成两个键）；
- 各文本包分片 ≤ 90,000 字节（最后一行的 `bytes`）；
- 最后一行的 `code_fingerprint` 与 `git rev-parse HEAD` 一并回传，供核对。

## 六、回传

1. `git rev-parse HEAD`；
2. 单元测试的终端输出；
3. 入口的终端输出（至少最后一行）；
4. **文本包全文**：`$WIKI_RSI_ROOT/rspo-diag-run1/return_bundle.txt`；超过 90,000 字节时是 `return_bundle.part<i>of<n>.txt` 多个文件，按序号逐个整体粘贴，每块不超过 90 KB、在行边界切块，片间不留空行。

**回执正文只写最后一行与是否通过，不摘录包内数字。**

## 七、常见问题

- **显存不足（OOM）：** 只允许依次改用 `--gpu-memory 0.65`、`--search-query-block 1024`（可同时用），**换新运行名**重跑（如 `rspo-diag-run2`）；这两项不影响任何读数，实际取值会记进 `inputs.json`。
- **`REFUSED`（退出码 2）的原因与处理：** ① 参数不合法（改命令行）；② 运行名不合规或目录已存在（换名）；③ 工作区不干净（`git status` 查出本地改动并清理）；④ 可见显卡少于 4 张（检查 `CUDA_VISIBLE_DEVICES`）；⑤ 某张卡显存超过 1,024 MiB 或有计算进程（先暂停保活）。
- **S0 不过（退出码 4）：** 把 `return_bundle.txt` 原样贴回即可，不要改参数硬跑。
- **中途停下（退出码 3）：** 附上 `incomplete.json` 与各 `worker-*.log` 的最后 100 行，修复后换新运行名重跑。
- 只想单独排查清点时可把 `run` 换成 `s0`（不占显卡；运行名另取，如 `rspo-diag-s0-1`；启动条件与 `run` 相同）。
- 不要改任何协议参数，不要只跑其中一部分。

## 八、留在厂内（不回传）

运行目录里的 `traj-*.jsonl`（逐条轨迹、检索池与文本）、`plan-*.json`、`status-*.json`、`worker-*.log`、`progress.json`、`calibration.json` 与 `s0_inventory.json`（清点内容已并入文本包的 `inputs.json`）。
