# 厂内运行：DGR 第一批 G0（复现、`lr=0` 干跑、死组普查、F3、续训基线）

协议 [`DGR-P1-v1`](../../research/protocols/dgr_p1_v1.md)，公开文件 SHA-256 `3b1cd0b6667075737539f7d95e81aa02826a164970ddbb0410ec1bcc4f1509b9`。入口在运行前核对这个散列，不一致即技术停止。

本指南覆盖协议第八节的运行甲（不含 F2，它另有入口）与运行乙：

- **甲**：G0-R（官方检查点复现与评测一致性，第二节）→ `lr=0` 干跑（4.6）→ G0-C（死组普查与上界，4.1 至 4.5；自教师有效性，7.2）→ F3（任务向量外推，第五节）。
- **乙**：G0-B（续训基线 B0、B1，第三节），只依赖甲里干跑量出的步时 τ。

**执行顺序：G0-R → 干跑 → G0-C → G0-B → F3。** 乙只依赖 τ，所以插在甲的 G0-C 与 F3 之间：G0-C 最短（约 1–2.5 小时），它的前提决定后面两个组件做不做，先出；G0-B 最长（约 1.5–3 天），后面的筛选训练都等它，紧接着跑；F3 不卡任何后续步骤，放在最后。甲内部 G0-C 先于 F3 的顺序不变。

**这一版改了什么。** 协议、门槛、判定规则与已有运行的配置都没有变，已完成的运行（`smoke-init`、`eval-*`、`dryrun-init`）与 `g0r.json`、`dryrun.json`、F3 自检结果全部复用。

- 第 3 步的命令加了 `--skip f3`：跑到 G0-C 为止，F3 留给后面再执行一次不带参数的同一条命令。
- 第 2 步分两层：核心部分（到 F3 自检为止）通过后，G0-R、干跑与第 4 步就可以跑；最后的 G0-C 小样只决定 G0-C 能不能启动。
- 技术停止补了两处：分词器为左填充即停；G0-C 的打分位置核对不过时，`g0c.json` 只留核对结果，不写任何比例与前提。干跑的权重比较若失败过、检查点还在，重跑同一条命令会重新比较。
- G0-C 的各阶段不会再无限期等下去：分块全部写完即算完成，工作进程不退出也不影响；连续 60 分钟没有写出新的分块就停下（已完成的分块保留），命令链接着往下走。
- G0-C 的 `bounds_other_readings` 多一个只报告的口径 `first_token_rank_strict`。

代码指纹 `7dfd102736edafe1f28c8be82d3ce45b56ccbf4403cacfccc360ec88dc67b84a`（下列文件逐个算 SHA-256 后合成：`scripts/dgr/run_g0a.sh`、`scripts/dgr/run_g0b.sh`、`work3/` 下的 `dgr_run.py`、`dgr_stats.py`、`dgr_panels.py`、`dgr_verl.py`、`dgr_train.py`、`dgr_extrap.py`、`dgr_census.py`、`dgr_census_gpu.py`、`rspo_text.py`、`answer_prior_text.py`、`mv_core.py`、`mv_votes.py`、`sr1_reference.json`、`rspo_bundle.py`、`asset_inventory.py`、`asset_formats.py`、`wiki_rsi_progress.py` 与协议文件）。回传包包头的 `fingerprint` 应与它相同。

## 第 3 步（G0-R 与干跑）`PASS` 之后：一条命令链接着跑

正在运行的第 3 步用的是上一版代码，它跑完 G0-R 与干跑就结束（`stages.g0c` 为 `not run`）。**最后一行是 `"verdict": "PASS"` 时，不用等答复，按下面接着跑**；回传包照常回传，家服在 G0-C 运行的这段时间里看，需要叫停时会通知。是 `STOP` 或 `FAIL` 时回传并等答复，不要执行下面的命令。

**等正在运行的命令结束后再更新代码**（运行中的命令会为后面的运行启动新的子进程，中途换代码会混用两版）。在 Work3 仓库根目录：

```bash
export DGR_PYTHON=/root/develop/persistent-miniconda3/envs/searchr1/bin/python3
export WIKI_RSI_ROOT=/root/develop/workspace/work3/outputs/wiki_rsi   # 与第 2、3 步用同一个输出目录；代码目录不在这里时也不要改成 $PWD
unset INIT_GLOBAL_STEP
ls "$WIKI_RSI_ROOT/dgr-g0/runs"             # 应列出 smoke-init、eval-*、dryrun-init；列不出说明输出目录不对，停下回传
cp -r "$WIKI_RSI_ROOT/dgr-g0/bundle_dgr_g0a" "$WIKI_RSI_ROOT/dgr-g0/bundle_dgr_g0a.step3"   # 第 3 步的回传包留底，后面的命令会改写原目录

git status --short                       # 预期只列出 work3/dgr_extrap.py 与 work3/dgr_train.py
git checkout -- work3/dgr_extrap.py work3/dgr_train.py
git fetch origin refs/heads/main && git merge --ff-only FETCH_HEAD
git rev-parse HEAD                       # 应等于交付的提交号
"$DGR_PYTHON" -m unittest discover -s tests -p 'test_dgr_*.py'     # OK，共 204 项
bash /root/sr1_overlay/keepalive_up.sh down
```

- `git status --short` 列出的那两个文件是上一轮在厂内改的两处，内容已原样并入公开仓库；不先丢掉，`git merge` 会因为本地改动拒绝更新。**如果它还列出别的已修改文件（`??` 开头的未跟踪文件不算），先不要往下执行，把这条命令的输出回传。**
- 单测不是 `OK` 时停下回传。

然后是一条命令链（分号连接，前一条停了后一条照样执行）：

```bash
bash scripts/dgr/run_g0a.sh --selftest ; bash scripts/dgr/run_g0a.sh --skip f3 ; bash scripts/dgr/run_g0b.sh ; bash scripts/dgr/run_g0a.sh ; bash /root/sr1_overlay/keepalive_up.sh
```

| 顺序 | 命令 | 做什么 | 估计耗时 |
| --- | --- | --- | --- |
| 1 | `run_g0a.sh --selftest` | 指纹变了，第 2 步重过一遍：小评测与 F3 自检复用，新跑 G0-C 小样 | 10–15 分钟 |
| 2 | `run_g0a.sh --skip f3` | G0-R 与干跑复用，跑 G0-C，写出 `g0c.json` | 1–2.5 小时 |
| 3 | `run_g0b.sh` | G0-B | 1.5–3 天 |
| 4 | `run_g0a.sh` | G0-R、干跑、G0-C 复用，只跑 F3 | 约三次全量评测 |
| 5 | `keepalive_up.sh` | 全部结束后恢复保活训练 | — |

- **哪一条停了都不用守着处理**，链会自己往下走，能跑的照跑：
  - 第 1 条核心部分没过：后面三条各自在几秒内 `STOP`（要求先过自检），随后保活恢复。回传，等答复。
  - 第 1 条只有 G0-C 小样没过（`stages.core` 为 `PASS`，终端判定 `STOP`）：第 2 条到 G0-C 处 `STOP`，第 3 条 G0-B 照常跑，第 4 条仍在 G0-C 处 `STOP`（F3 排在 G0-C 之后，不单独跑）。
  - 第 2 条的 G0-C 技术停止，或某一阶段 60 分钟没有进展而停下：第 3 条 G0-B 照常跑；第 4 条会把 G0-C 从已完成的分块接着重试一次，过了就跑 F3。
  - 第 3 条 G0-B 停了：第 4 条照常跑 F3。
- **要中途叫停**：在运行的终端按 Ctrl-C，整条链随之结束（若下一条命令仍然启动，再按一次）。已完成的运行与分块都保留，之后重跑同一条命令即可接上。
- **回传分三次，不用等整条链结束**：
  1. 第 2 条结束后（`dgr-g0/g0c.json` 出现，或 `dgr-g0/runs/` 下出现 `train-b0-s1`）：回传 `bundle_dgr_g0a_selftest/` 与 `bundle_dgr_g0a/`，以及这两条命令的最后一行 JSON。此时第 3 条在跑，另开一个终端取文件即可。
  2. 第 3 条结束后：回传 `bundle_dgr_g0b/`。
  3. 第 4 条结束后：再回传一次 `bundle_dgr_g0a/`（这时多了 `f3.json`）。

## 冻结条件

- **放行前提。** 只读差异导出（[sr1_diff.md](sr1_diff.md)）已回传并审过：厂内 Search-R1 仓库相对上游只有 4 个 Python 文件不同（`verl/trainer/main_ppo.py`、`verl/trainer/ppo/ray_trainer.py`、`verl/utils/torch_functional.py`、`verl/workers/actor/dp_actor.py`），改动是 NaN/Inf 防护、起始步环境变量与死策略熔断，数值有限时不改变任何计算，不影响协议引用的官方默认值。协议冻结日期 2026-12-21。
- **用仓库，不用 overlay。** Search-R1 目录为 `/root/develop/workspace/Search-R1-main`，检索服务为 `http://127.0.0.1:8000/retrieve`。两者都是入口的默认值，命令不用加参数。
- **源码绑定到已审的版本。** 接口探针与每个运行启动前都核对 245 个参照文件：上面 4 个必须是已审的内容（git blob 号写在 `work3/dgr_train.py` 的 `REVIEWED_BLOBS`），其余必须与上游相同，缺一个或变一个即技术停止。运行期间请不要改动这个目录。训练进程实际导入的 `verl` 路径也会落盘核对。
- **非有限更新是技术停止线。** 官方代码遇到非有限的损失或梯度会把权重写成 NaN；厂内版的防护会跳过这次更新，运行照常结束。所以每个续训与干跑运行结束后，入口先扫描整份 `train.log`（任何一张卡的防护打印、逐步指标里的非有限值与跳过比例），并核对步数跑满；命中即技术停止，不读该运行的验证结果。中途崩溃或被终止的运行同样扫描，有命中时不会重跑。
- **起始步必须为 0。** 厂内版训练器把环境变量 `INIT_GLOBAL_STEP` 当作起始步；入口脚本、子进程环境与训练进程三处都清掉它，仍非 0 时拒绝开始。
- **模型与数据（协议 1.1、1.2）。** 入口逐个核对五个检查点的指纹（`digest16`），不符即技术停止：

  | 代号 | 目录（`/root/develop/workspace/models/` 下） | `digest16` |
  | --- | --- | --- |
  | INIT | `SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-grpo` | `e39e052bb32c0685` |
  | BASE0 | `Qwen2.5-3B-Instruct` | `a72cb172fedd4457` |
  | 参照 1 | `SearchR1-nq_hotpotqa_train-qwen2.5-3b-em-grpo` | `a176c10ecfef4fec` |
  | 参照 2 | `SearchR1-nq_hotpotqa_train-qwen2.5-3b-em-grpo-v0.3` | `b8b4e3d540b1f9bc` |
  | 参照 3 | `SearchR1-nq_hotpotqa_train-qwen2.5-7b-it-em-grpo-v0.3` | `9dd37a6564521274` |

  数据为 `models/nq_hotpotqa_train/{train,test}.parquet`（169,615 与 51,713 行）。检索为常驻的 E5（e5-base-v2）+ wiki-18 Flat 索引服务，每次前 3 篇；`max_turns=4`；长度上限 4096、500、2048、500；判分为官方 `qa_em`。
- **冻结的配置（协议 3.1）。** GRPO，每步 128 题、每题 5 条，小批 64；学习率 1e-6（B1 为 2e-6），预热 10 步后恒定；KL 损失 0.001、`low_var_kl`，参考策略为 INIT；状态掩码；温度 1；裁剪 0.2、熵系数 0.001、梯度裁剪 1.0、每步 1 个 PPO 轮次；只保存并评测末检查点。评测走官方验证路径（`val_only`、贪心）。
- **verl 0.1 的步数约定。** 它在 `global_steps >= total_training_steps` 时停，实际跑 `total - 1` 步，所以入口传 `T + 1`；预热比例按 verl 的取整算出恰好 10 步。这两点有单测覆盖。
- **进程内挂钩，不改 Search-R1 的任何文件。** 启动器替换 `main_task` 这个 Ray 任务：先设 Python、NumPy、Torch 种子，再在训练进程里挂三处：数据加载器（设种子，并把验证加载器换成不丢尾批的同序版本）、验证（逐题落盘：位置、数据源、键、提取的答案、EM、检索次数）、优势计算（空实现：原样调用 verl 的 GRPO，只记每步的组状态与配对核对用的题目散列）。
- **一致性核对是技术停止线。** 每次评测的逐题记录在数据源、键与顺序上必须与 parquet 行一一对应，各数据源均值必须与 verl 自己报告的 `val/test_score/*` 相等，否则技术停止。
- **工程参数（不冻结，只影响吞吐）。** 默认值：高吞吐验证批 1024（`--val-batch-fast`）、`gpu_memory_utilization=0.55`（与常驻检索服务同卡共存，`--gpu-memory-utilization`）、`max_num_batched_tokens=8192`、actor 微批 64、对数概率微批 128、参数与梯度及优化器卸载开启。验证批 256 与 1024 是否等价由 G0-R 的评测一致性规则决定。
- **资源读数只报告。** 显卡利用率、功率、显存、墙钟每 60 秒采样一次写进每个运行的 `run_done.json`，不作任何停止或通过判据。
- **读数顺序（协议第八节）。** 技术自检 → 前提 → TEST-S 上的读数。训练运行与 F3 的汇总只算 TEST-S；TEST-C 只以逐题 EM 位图随包回传并封存，任何汇总都不计算它；verl 在日志里打印的全量验证均值在回传的日志末段里换成 `<validation metrics withheld>`。全量（含 TEST-C）汇总只用于 G0-R 对官方检查点的复现对照。
- **四卡满载，暂停保活训练，保留常驻检索服务。** 每个占卡运行启动前，入口等待到卡上只剩检索服务进程（每 30 秒查一次，等待中写 `gpu_wait.json`）；不会自己停任何进程。具体口径见「保活训练的暂停与恢复」。
- **磁盘。** 全部产物写在 `$WIKI_RSI_ROOT/dgr-g0/`（`/root/develop` 的 NFS），不需要改到别的盘。续训、干跑、F3 自检与外推启动前要求该处可用空间不少于 40 GB，否则技术停止。本批总量估计不超过 250 GB：F3 外推模型 3 个约 42 GB；续训末检查点每个约 14 GB，不降档 5 至 6 个（70–84 GB），降档重跑时至多约 170 GB；干跑与 F3 自检的临时检查点核对完即删；日志与逐题记录不到 5 GB。Ray 与 vLLM 的临时文件在 `/tmp`，可用空间只记录、不作停止条件。

## 运行顺序与第一条命令

在 Work3 仓库根目录：

```bash
git fetch origin refs/heads/main && git merge --ff-only FETCH_HEAD
git rev-parse HEAD                       # 应等于交付的提交号

export DGR_PYTHON=/root/develop/persistent-miniconda3/envs/searchr1/bin/python3   # 保活所用的 Search-R1 环境
export WIKI_RSI_ROOT=/root/develop/workspace/work3/outputs/wiki_rsi              # 输出在 $WIKI_RSI_ROOT/dgr-g0/，各步都用同一个

unset INIT_GLOBAL_STEP

# 0. 单元测试（CPU，约半分钟）：应为 OK，共 204 项（装了 torch 与 safetensors 时不跳过任何一项）
"$DGR_PYTHON" -m unittest discover -s tests -p 'test_dgr_*.py'

# 1. 离线自测（CPU，几秒）：最后一行应含 "selftest": "PASS"
"$DGR_PYTHON" -m work3.dgr_run selftest

# 暂停保活训练；常驻检索服务保持运行
bash /root/sr1_overlay/keepalive_up.sh down
bash /root/sr1_overlay/keepalive_up.sh status    # 应为：检索服务 OK，保活训练 STOPPED

# 2. 第一条占卡命令：厂内自检（约 30–60 分钟，估计）：最后一行应含 "verdict": "PASS"
bash scripts/dgr/run_g0a.sh --selftest

# 3. 运行甲到 G0-C 为止：G0-R、干跑、G0-C（约 5–12 小时，估计；分项见「预期完成数」）：最后一行应含 "verdict": "PASS"
bash scripts/dgr/run_g0a.sh --skip f3

# 4. 运行乙：G0-B（约 1.5–3 天，估计；取决于 τ 与是否降档；前置条件见下）：最后一行应含 "verdict": "PASS"
bash scripts/dgr/run_g0b.sh

# 3（续）. 运行甲补上 F3：同一条命令不带 --skip，G0-R、干跑、G0-C 复用（约三次全量评测）：最后一行应含 "verdict": "PASS"
bash scripts/dgr/run_g0a.sh
```

- 上面是从头执行的完整顺序。第 0 至 3 步已经用上一版代码跑过（第 3 步跑到干跑为止）的，按文首「一条命令链接着跑」一节执行，不用从头来。
- 第 2 步过了再跑第 3 步。第 3 步的命令可以重复执行：已完成的运行与 G0-C 分块直接复用；带不带 `--skip f3` 不改变任何结果，只决定这一次跑不跑 F3。
- 所有占卡命令都可断点续跑：中断后重跑同一条命令，完成的运行复用，未完成的那个改名为 `<运行名>.failed-<时间>` 后重跑；G0-C 按分块续跑，只补没写完的块。
- 代码一变（指纹不同），第 3、4 步会要求先重跑第 2 步。

### 第 4 步的前置条件

入口自己核对下面几条，不满足即 `STOP`：

1. 第 2 步的核心部分已用现在这份代码通过（`selftest.json` 的指纹与代码一致；G0-C 小样过没过不影响第 4 步）。
2. 第 3 步的 G0-R 与干跑已完成（`g0r.json`、`dryrun.json` 都在）。它们若是用更早的代码跑完的，**不用重跑**：运行配置没有变，直接复用。G0-C 与 F3 完成与否不影响第 4 步。
3. 第 4 步开头先扫描第 3 步干跑的日志（保留 `dgr-g0/runs/dryrun-init/`），有非有限更新、或日志里读不到逐步指标时技术停止，不启动任何续训。

另外需要人来保证：保活训练已停，检索服务在运行，输出目录可用空间不少于 40 GB；更新代码只在两条命令之间进行。

### 保活训练的暂停与恢复

- 暂停用 `bash /root/sr1_overlay/keepalive_up.sh down`，恢复用不带参数的 `bash /root/sr1_overlay/keepalive_up.sh`，查看用 `status`。检索服务全程不停。
- **DGR 运行期间不要执行不带参数的 `keepalive_up.sh`**，也请先停掉任何定时或自动拉起保活的机制：它认不出 DGR 的进程，会在同样的卡上再拉起保活训练。
- 入口每 60 秒查一次有没有保活训练在同时运行，次数与进程号写进该运行的 `run_done.json`。干跑期间命中时步时 τ 无效，技术停止且不记为完成，停掉保活后重跑同一条命令即可；其他运行只记录。
- 第 2 步 `PASS` 后直接接第 3 步，中间不恢复保活。整条命令链结束后（链的最后一条命令就是恢复保活），或者任何一步停下来等答复时，恢复保活；下次开跑前再 `down`。

### 第 2 步做什么（`--selftest`）

1. 离线自测再跑一遍；核对协议散列与五个检查点指纹。
2. 接口探针（CPU 子进程）：在所用的 Search-R1 目录里导入 verl，核对启动器依赖的 23 项接口（`main_task` 是 Ray 任务、`compute_advantage` 的签名与调用处、步数与末次验证、`val_only`、`uid` 取自 `index`、保存规则与 HF 格式、验证贪心、各数据源指标名、数据集的 `index`、GRPO 的组标准差、`qa_em`、恒定预热调度、配置键），核对 `verl` 确实从 `--sr1-root` 导入，并把 245 个参照文件逐个与已审内容比对。任一项不符即技术停止。`stages.env.blobs_differ` 列出与上游不同的文件，恰好是上面那 4 个是预期结果；`stages.env.blobs_unreviewed` 应为空。
3. 检索服务：进程命令行里要有 E5 Flat 索引、wiki-18 语料、e5-base-v2；向 `--retriever-url`（默认 `http://127.0.0.1:8000/retrieve`）发一条查询，应返回 3 篇带正文的段落。
4. 题集（协议 1.3，CPU）：按散列分出 TEST-S 与 TEST-C、S-sub（六集各 350 题）、TRAIN-P 与 MINE，并从 TEST-S 取 256 题（七个数据源按 37、37、37、37、36、36、36）写成小评测集。
5. **256 题小评测**：INIT 在官方验证批 256 上走完整的验证路径。逐题记录与小评测集的行一一对应，且逐数据源均值与 verl 报告的指标相等。
6. **F3 自检（协议 5.2，CPU）**：对全部张量在内存里核对 α = 1 的外推等于 INIT、α = 0 等于 BASE0（`lm_head.weight` 的 θ₀ 取 BASE0 的词嵌入），再把 α = 1 的检查点按 INIT 的格式写盘、读回，与 INIT 逐张量完全相等，然后删掉。
7. **G0-C 小样**（放在最后）：同样这 256 题由 G0-C 自己的采样进程贪心各跑一条，TRAIN-P 的 16 题温度 1 各跑 5 条，再走一遍打分。它只查链路，不出任何比例：检索服务能一次返回 50 篇且前 3 篇与平时一致；分词器为右填充，往返与字符位置核对通过；采样、检索、打分四卡都跑通；打分位置与生成的 token 对得上。`stages.g0c_smoke` 里的 `flips`、`same_answer`、`same_length` 是与 `smoke-init` 逐题比较的结果，只报告；协议 4.2 的判定在第 3 步的 2,100 题上做。

第 1 至 6 项是核心部分，全部通过后 `stages.core` 为 `PASS`，此时 G0-R、干跑与第 4 步已经可以跑。第 7 项只有 G0-C 用到：它没过时终端判定是 `STOP`，G0-C 不会启动（排在它后面的 F3 也等着），其余不受影响。

### 第 3 步做什么（运行甲）

1. **G0-R（协议第二节）**：INIT 在验证批 256 与高吞吐批上各评一次全量测试集。翻转率 φ ≤ 1.0% 且全量 M6 之差的绝对值 ≤ 0.20 时此后都用高吞吐批；否则用 256，并把 256 再评一次，重复仍有 φ > 1.0% 即技术停止。R0 取此后所用批的那次 INIT 评测。M7 与已发表数字（均值 33.6）之差超过 3.0 即技术停止；1.5 到 3.0 之间继续、以实测 R0 为准。三个参照检查点各评一次，只报告。
2. **`lr=0` 干跑（协议 4.6）**：续训入口把学习率设为 0，在训练数据流上跑 16 步（2,048 题），不做验证。读出 τ（第 6 至 16 步 `timing_s/step` 的中位数）与步数规则给出的 T、训练流上的全错组占比 π_dead,train（前提 ≥ 0.20）、每步的组状态与 KL。干跑的日志先过非有限更新的扫描。τ 只读一次：重跑本命令时，已读出的 τ 与 T 保持不变（协议 3.2）。**一致性自检**：第 16 步保存的检查点与 INIT 按张量名、形状、数值逐个完全相等，否则技术停止；核对完删除该检查点。比较不过时检查点留在原处，之后重跑同一条命令会重新比较，G0-R 与干跑运行本身不用重跑。
3. **G0-C（协议 4.1 至 4.5、7.2）**，结果写进 `g0c.json`：
   1. **贪心**：INIT 在 S-sub（2,100 题）上每题一条。每条查询取检索前 50 名落盘（编号与分数），前 3 名展示给策略。
   2. **路径一致性（4.2）**：与 R0 的逐题 EM 比较。翻转率 ≤ 3.0% 且 EM 之差 ≤ 1.0 时走本模块（`route` 为 `sampler`）；否则自动改走 verl 路径（`route` 为 `verl`）：用 verl 自己的贪心评测（`census-greedy`）与 `lr=0` 采样（`census-sample`）重做，两者落盘完整回复，再用记录的查询重新检索前 50 名。这是路由，不是停止线。
   3. **采样**：INIT 在 S-sub 与 TRAIN-P（2,000 题）上温度 1 每题 5 条（`top_p` 为 0.95，与续训的采样相同）。
   4. **打分（fp32）**：READ 类贪心错题在最后一处 `<answer>` 之后的位置上，金答案首 token 的名次（4.5）；TRAIN-P 每条有合规答案的轨迹，两个提示下答案段的对数概率差（7.2）。
   5. **统计**：两个题面板的基线率（4.4）；a_vis、U_QTA（前提 ≥ 1.0）、ρ_conv、U_DGA（前提 ≥ 0.8）；自教师的 AUC（≥ 0.85）与 READ 类全错组错答 s < 0 的比例（≥ 0.80）。前提不成立是结果，不是失败，后面的 F3 照跑。`bounds_other_readings` 是同一批数据的其他口径，只报告，不参与判定；其中 `first_token_rank_strict` 不计以数字或冠词开头的金答案（这类答案的首 token 只是空格、一位数字或冠词）。
   6. **打分位置核对（技术自检，先于一切读数）**：打分所用的上下文与轨迹的 token 一致的那些位置上，fp32 的首选 token 与贪心实际写出的下一个 token 相同的比例不低于 80%。不过即技术停止，`g0c.json` 只留核对结果，不写任何比例与前提；已采样的分块保留。
4. **F3（协议第五节）**：接在 G0-C 之后，命令带 `--skip f3` 时这一次不跑。外推 α = 1.15、1.30、1.50 三个检查点（fp32 计算，按 INIT 的格式保存在 `dgr-g0/f3/`，各约 14 GB），各评一次 TEST-S，按 5.3 判定过筛与否及 α*。

### 第 4 步做什么（运行乙）

先扫描第 3 步干跑的日志（见前置条件）。然后按协议第三节：B0 种子 1、2、3，B1 种子 1、2，每个运行 T 步、只存末检查点并在末尾评一次。每个运行结束后先过非有限更新的扫描，再读它的验证结果。任一 B0 崩溃（M6 低于 R0 超过 3.0，或末 20 步训练 EM 低于前 20 步一半）即整套降为学习率 5e-7、KL 0.005（B1 为 1e-6）重跑一次；仍崩溃即技术停止。B1 的 M6 均值高出 B0 不少于 0.5 时 B* = B1，并补跑 B1 种子 3。最后按 3.6 算筛选用的种子对数 S_scr；8 对仍不够时判 `UNDERPOWERED`（前提不成立，须改协议），终端判定仍为 `PASS`。

## 预期完成数

| 步骤 | 完成后 `dgr-g0/runs/` 里新增的运行 | 其他产物 |
| --- | --- | --- |
| 第 2 步 | `smoke-init`（1 个，256 题） | `selftest.json`、`panels/`、`g0c/smoke.json`、`f3/selfcheck.json` |
| 第 3 步：G0-R 与干跑 | `eval-init-b256`、`eval-init-fast`、`eval-ref1`、`eval-ref2`、`eval-ref3`、`dryrun-init`（6 个；高吞吐批被否决时另有 `eval-init-b256-repeat`） | `g0r.json`、`dryrun.json` |
| 第 3 步：G0-C | 走本模块时没有；走 verl 路径时有 `census-greedy`、`census-sample`（2 个） | `g0c.json`、`g0c_rows.json`、`g0c_examples.json`；`g0c/` 下 `greedy-*` 5 块（2,100 条）、`sampled-*` 41 块（20,500 条）、`score-sampler-*` 46 块 |
| 第 3 步：F3 | `eval-f3-1.15`、`eval-f3-1.30`、`eval-f3-1.50`（3 个） | `f3.json`、`f3/alpha_*/` |
| 第 4 步 | `train-b0-s1..s3`、`train-b1-s1..s2`（5 个）；B* = B1 时加 `train-b1-s3`；降档时另有 `train-b0f-*`、`train-b1f-*` | `g0b.json` |

耗时都是估计，未实测：全量评测一次约 0.5–1.2 小时（7B 参照更慢；第 2 步实测 256 题验证 74 秒，只按这一批外推，验证批 256 的全量评测可能到约 4 小时，评测期间没有逐批输出，不要当作挂起）；G0-C 走本模块约 1–2.5 小时：22,600 条轨迹按第 2 步实测的 256 题 74 秒线性外推，采样上限约 1.8 小时，每卡同时跑的题数是那次的 8 倍，实际应更短；打分约 10–30 分钟；改走 verl 路径时再加约 33 × τ 与半小时。F3 约三次全量评测。续训一次约 T × τ 加末次评测；单次续训检查点约 14 GB。第 3 步的 G0-R 跑完后，全量评测的实际耗时以它的 `run_done.json` 为准。

## 验收规则

每条命令终端最后一行是一行 JSON：

| `verdict` | 退出码 | 含义 | 处理 |
| --- | --- | --- | --- |
| `PASS` | 0 | 本步按协议走完。判定结果（复现成立或以实测为准、π_dead 前提、G0-C 的路由与各项前提、F3 过筛与否、B*、S_scr、`UNDERPOWERED`）都在 `stages` 与结果文件里，它们不是失败 | 回传 |
| `STOP` | 1 | 技术停止或协议停止线：指纹不符、接口探针不符、检索服务不可用、逐题记录与指标不一致、评测不可复现、与已发表数字差距超过 3.0、`lr=0` 改变了权重、续训两档都崩溃、F3 自检不过；Search-R1 源码不是已审内容；`verl` 不是从 `--sr1-root` 导入；可用空间不足 40 GB；续训或干跑出现非有限更新、步数没跑满、日志读不到逐步指标；干跑期间有保活训练；G0-C 的工作进程出错或某一阶段 60 分钟没有写出新的分块（`reason` 含 `stalled`）、检索服务不能返回合格的前 50 名、分词器核对不过或为左填充、打分位置与生成的 token 对不上（一致率低于 80%）、第 2 步的 G0-C 小样没过就要跑 G0-C。`reason` 写明原因 | 回传，不要自行改参数重跑；命令链里后面的命令照常执行，不用拦。只有「磁盘不足」与「干跑期间有保活」这两种可以在排除原因后自行重跑同一条命令 |
| `FAIL` | 1 | 意外异常，`reason` 带调用栈末段 | 回传 |
| `REFUSED` | 2 | Search-R1 目录不存在 | 核对 `--sr1-root` |

单测或离线自测不是 OK、PASS 时停下，回传完整输出与 `git rev-parse HEAD`。

- **出现非有限更新时（`reason` 含 `non-finite updates`）**：不要重跑，也不要移动或删除那个运行目录。这次运行不产生读数，后续怎么处理由家服按协议决定。
- **`lr=0` 改变了权重（`reason` 含 `changed the weights or their names`）**：不要删 `dgr-g0/runs/dryrun-init/`，把 `reason` 全文回传（里面列出只在一侧出现的张量名与不相等的张量）。G0-R 的全部评测与干跑运行都保留；等家服答复后更新代码，重过第 2 步，再执行同一条第 3 步命令，它只重做这一次比较。
- **挂起。** 续训与评测没有挂起检测。续训期间 `runs/<运行名>/steps.jsonl` 每步加一行；超过 1 小时没有新行、又还没到第 T 步时，请回传该运行 `train.log` 的末段，等答复，先不要终止。跑满 T 步后的末次评测期间没有新行是正常的。G0-C 有检测：某一阶段连续 60 分钟没有写出新的分块即 `STOP`（按第 2 步实测的速度外推，采样的一个分块至多约 10 分钟）；已写完的分块保留，重跑同一条命令从断点接着跑。是卡住还是只是慢，由家服看回传判断，需要时会让加 `--census-stall-minutes 0` 关掉这条检测。

## 回传清单

- `$WIKI_RSI_ROOT/dgr-g0/` 下 `bundle_dgr_g0a_selftest/`、`bundle_dgr_g0a/`、`bundle_dgr_g0b/` 里全部 `return_bundle*.txt` 的全文（分块时每块都要，整份粘贴，不删改、不截断）。按命令链执行时分三次回传，见文首；`bundle_dgr_g0a/` 会被后面的命令改写，所以 G0-C 跑完与 F3 跑完各传一次。
- 每条命令终端的最后一行 JSON，以及 `git rev-parse HEAD`。
- `STOP` 或 `FAIL` 时不用另附 `train.log`：包里带没跑完的那个运行的日志末段（20,000 字节，已脱敏）。要手工贴日志时，请先去掉含 `val/test_score` 与 `validation metrics` 的行。

包里有：各步结果文件（`g0r.json`、`dryrun.json`、`g0c.json`、`f3.json`、`g0b.json` 等）；G0-C 的逐题结果（`g0c_rows.json`）与每类 5 个贪心错例（`g0c_examples.json`）；环境与接口探针（`env_*.json`、`probe_*.json`）；题集摘要；每个运行的摘要（`run.json`：逐题 EM 位图、TEST-S 汇总、检索次数）、配置与耗时及资源读数（`run_done.json`）、事件、每步统计、非有限更新的扫描结果（`log_scan.json`）、日志末段（脱敏）。逐题完整记录（`runs/*/val/val_1.jsonl`，含提取的答案；`g0c/` 下的分块，含每条轨迹与每条查询的前 50 名，约 0.3 GB，估计）留在厂内磁盘，请保留，家服按需再取。检查点与外推模型不用回传，也请保留。

## 路径或环境与预想不同时

| 情况 | 做法（加在第 2、3、4 步命令后面；三步要一致） |
| --- | --- |
| 工作区不在 `/root/develop/workspace` | `--workspace <目录>`（模型与数据按协议的相对位置查找） |
| 数据不在默认位置 | `--train-files`、`--test-files` |
| 用别的 Search-R1 目录 | `--sr1-root <目录>`，须先经家服确认；目录里的 245 个参照文件必须是已审内容 |
| 检索服务不在 8000 端口 | `--retriever-url http://127.0.0.1:<端口>/retrieve` |
| 换输出目录 | `--out <目录>`（续跑须用同一个） |
| 显存不够或想提吞吐 | 工程参数 `--val-batch-fast`、`--gpu-memory-utilization`、`--max-num-batched-tokens`、`--ppo-micro-batch-size`；改了它们，已完成的运行不复用。G0-C 单独用 `--census-gpu-memory-utilization`（默认 0.78）、`--census-chunk`（每卡同时跑的轨迹数，默认 512；改了它已完成的分块不复用）、`--census-max-num-batched-tokens`（32768）、`--census-score-tokens`（24576）、`--census-stall-minutes`（多久没有新分块就停下，默认 60，0 为不检测；不影响已完成的分块） |

## 跑完之后

恢复保活训练：`bash /root/sr1_overlay/keepalive_up.sh`（命令链的最后一条已经执行过的不用再执行），再用 `status` 确认。检索服务本来就没停。

## 未验证

- 训练与评测路径（Ray、verl、vLLM、FSDP、检索交互）的 256 题小评测已在厂内跑通；干跑与续训以第 3、4 步的回传为准。
- G0-C 的 vLLM、transformers、分词器与检索调用没有在厂内环境里跑过，家服也没有这些库：多轮语义已用官方 `generation.py` 的源码逐 token 对过（替身张量库与替身分词器，418 条构造的轨迹完全相同），真实分词器与引擎以第 2 步的 G0-C 小样为准。
- G0-C 的 verl 备用路径只用替身做过单测，第 2 步不覆盖它；只有 4.2 不满足时才会走到。
- 分词器的填充方向与切分方式（数字逐位切分、空格与数字不合并）没有在真实词表上核过；填充方向由第 2 步的核对把关，切分方式只影响 `first_token_rank_strict` 这个只报告口径与主口径的差距。
- 接口探针的 23 项检查与 245 个文件的参照取自公开的上游提交 `598e61bd`，已在厂内 4 个改动文件的原文上静态核对过，没有在厂内环境里跑过 r1 版。
- 非有限更新的扫描只用构造的日志做过单测。它依赖 Ray 把各卡的打印转发进 `train.log`；逐步指标的格式以第 3 步干跑的真实日志为准（第 4 步开头会核对，读不到就停）。
- 可用空间取自文件系统的报告；如果 NFS 另设配额，入口看不到。
- `lr=0` 时 AdamW 是否逐位不改权重、verl 保存的检查点与 INIT 张量名是否一致，以第 3 步的干跑自检为准。
- 启动器设的种子能否完全决定数据顺序，以第 4 步 `g0b.json` 的 `pairing`（同种子 B0 与 B1 前 20 步题目散列相同、不同种子不同）为准。
- 步时、评测耗时、显存占用都未实测，上面的耗时都是估计。
