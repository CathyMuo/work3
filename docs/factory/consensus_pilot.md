# 厂内运行 · 数学同答解法重复错误校正

**2026-12-31 排期。** 本案暂缓。共享 KV 已收束，厂内先核相邻干扰首试资产与划分。 [相邻干扰指南](neighbor_pilot.md)

本次只跑 [consensus_pilot_v1](../../research/protocols/consensus_pilot_v1.md)。首试预计占四卡约 6.43 小时，实际耗时待测。运行时使用独立的新目录。

## 更新与自检

在公开仓库根目录执行第一条命令。

```bash
git pull --ff-only origin main
```

将下列 `git rev-parse HEAD` 的完整 40 位结果和发布交接给出的提交逐字核对。发布提交也是本版协议、脚本和统计实现的运行基准。确认工作树内没有改动这些文件。脚本支持从其他目录用绝对路径调用，资产和输出的相对路径按调用目录解析。

```bash
git rev-parse HEAD
git status --short
bash -n scripts/run_consensus_pilot.sh
bash scripts/run_consensus_pilot.sh --help
bash scripts/run_consensus_pilot.sh --selftest
python3 -B -m unittest discover -s tests -p 'test_consensus_pilot*.py' -q
```

代码与协议定版于 `0ad78a7e7895d63d3915cac86f4b1581937b9689`。拉取后，HEAD 应与交接消息的公开发布号一致。下面的命令可复核定版时已有的脚本、实现和协议字节。

```bash
git diff --exit-code --diff-filter=DMRTUXB 0ad78a7e7895d63d3915cac86f4b1581937b9689 HEAD -- scripts/run_consensus_pilot.sh work3/ research/protocols/consensus_pilot_v1.md
```

默认无参数也运行 CPU 自检。预期打印 `consensus_pilot_v1 CPU 自检通过`，单测须全部通过。四卡命令另用厂内已有的 Python 环境，需能导入 torch、transformers、pyarrow 与支持逐请求 SamplingParams、返回逐词元对数概率的 vLLM。脚本默认使用 `python3`，可先将 `CONSENSUS_PYTHON` 设为既有解释器的绝对路径。启动后强制离线。

## 输入原件

下面是变量与原件的对应。采用厂内现有路径，保留所有历史运行和原始数据。脚本自行抽取、排重、分层、生成及训练。

| 变量 | 路径与核对 |
|---|---|
| `MATH_ROOT` | 原版 EleutherAI/hendrycks_math 全七科根目录，含名称为 train/test 或以其开头并用点、短划线或下划线分隔的文件或子目录。接受 Parquet、JSONL、JSON 对象或数组，每份只留一种完整表示。训练 7,500 条，字段 problem、solution、type、level，难度 1–5 或 Level 1–5。测试 5,000 条只用 problem 排重 |
| `GSM_TEST` | 原版 GSM8K main 整个 test 的一个 Parquet、JSONL 或 JSON 文件，1,319 个 question，只用题面 |
| `QWEN7B` | Qwen2.5-7B-Instruct 本地完整目录，核对官方来源、版本、配置、分词器、生成配置和全部 safetensors 分片。脚本核架构 qwen2、宽 3,584、28 层、EOS 151645 及文件指纹。架构检查不足以区分所有同形权重，需对照厂内资产记录 |
| `P0A_PLAN` | [P0a](../../research/protocols/amp_gap_p0a.md) 任一取满 1,000 道的正式运行原件 `plan.json`，含 settings.samples=8 与 problems 数组，每题 id、problem、level。取原始正式目录文件，冒烟、汇总和重抄列表都会被拒 |
| `RLVR_TRAIN` | 旧 C1 用的 allenai/RLVR-MATH 训练 parquet，SHA-256 `2fb8483bf7a4ae9821bee1e715490fb8de5b59f0d2b58bd4de78cc75094d9422` |
| `C1_TOKENIZER` | C1 的 Qwen2.5-3B-Instruct 原分词器目录，保留 tokenizer.json、tokenizer_config.json 及原有可选分词文件。用于复算历史分区和校验旧预算面板散列 |
| `CONSENSUS_OUT` | 本次全新运行目录，必须尚不存在。保留逐词元日志和抽样分片所需空间 |

核对以上原件后，把变量指向已有文件或目录。以下逐行读入路径，直接粘贴绝对路径即可，路径首尾无需引号。

```bash
read -r -p 'MATH 七科根目录 ' MATH_ROOT
read -r -p 'GSM8K main test 文件 ' GSM_TEST
read -r -p 'Qwen2.5-7B-Instruct 目录 ' QWEN7B
read -r -p 'P0a 正式 plan.json ' P0A_PLAN
read -r -p 'RLVR-MATH 原始 parquet ' RLVR_TRAIN
read -r -p 'C1 分词器目录 ' C1_TOKENIZER
read -r -p '新运行目录 ' CONSENSUS_OUT
```

## 四卡命令与验收

暂停保活训练，确认本进程恰好能用四张空闲 H800，其他首试已退出。继承现有 `CUDA_VISIBLE_DEVICES`，未设置时取 0、1、2、3。全程保持资产和代码只读。执行下列一条命令，随后立刻记录退出码。

```bash
bash scripts/run_consensus_pilot.sh --run --out "$CONSENSUS_OUT" \
  --math "$MATH_ROOT" --gsm-test "$GSM_TEST" --model "$QWEN7B" \
  --p0a-plan "$P0A_PLAN" --rlvr "$RLVR_TRAIN" --c1-tokenizer "$C1_TOKENIZER"
consensus_rc=$?
printf '运行退出码 %s\n' "$consensus_rc"
```

1. 查 `assets.json`、`coverage.json`、`history.json`、`manifest.json`。历史预算面板须复算通过。分区依次为 768、128、128、512，三池种子 17、29、43，每池八解。每阶段每卡先用拟合题核批量与单条贪心，再离线批量采集。四卡每卡一个 vLLM，显存占比 0.92、并发 1,024、批词元 131,072。预检成本在 `check.json` 内单列。
2. 第一阶段每卡 6,144 解，合计 24,576。脚本运行五折拟合、两档调参，写 `lock.json` 和 `return_plan/`。规划区 128 题、384 题池。机会 U 的单侧上界低于 3% 即 `PREMISE_FAILED`，到此结束。其余为 `OPEN_JUDGE`，自动核对锁定权重、开启裁决区。
3. 裁决每卡再采 3,072 解，合计 12,288。全程共 36,864 解。验收 `return_judge/`、512 题、1,536 题池、所有臂每个种子 512 条。核 `metrics.total` 的分子分母、`paired` 的配对差与区间、`mechanism` 的高共享净改正、低共享损失和三池复现、`u`、`power_primary_only`、`tables` 的分层正反翻转。按协议先看机会，再看明显有害、主比较功效和方向。终态为 `PREMISE_FAILED`、`HARM`、`UNDERPOWERED`、`PRIORITY` 或 `INCONCLUSIVE`。无票题计错。出现判分复核标记时保留原判及分母，待核误差。
4. 到达科学终态退出 0。参数非法退出 2，常规运行异常退出非零。完成或异常退出均确认该运行四卡进程已退出，再恢复保活。全程可查 `events.json`，逐卡进度和错误见 `plan-0.log` 至 `plan-3.log` 或 `judge-0.log` 至 `judge-3.log`。功率与显存用可用的现场快照，缺失值原样保留。

## 回传与恢复

- 回传所有已经完整生成的 `return_plan/`、`return_judge/`、`return_stop/`，每个目录带 `index.json` 和按编号的全部 `part-*.txt`，另附运行提交、终端末尾的总散列、退出码和恢复保活状态。每块最多 80 KiB。索引记录各块和按序拼接后 ASCII 内容的字节数、SHA-256。验过散列再对拼接结果依次做 Base64 解码、gzip 解压、JSON 解析。回传包中逐题字段以本题内编号表示答类，`null` 表示未命中或无票。各臂必须能由 `chosen`、`gold_hit` 和有效票数复算。
- 参数错误、目录已存在时先看终端，既有运行不会被覆盖。创建目录后常规异常会产出 `failure.log` 和 `return_stop/`，即使前一包成功也要交回。断电或外部强杀若来不及写包，保留最后完整包、阶段文件和分卡日志，反馈最后阶段与错误类型。严禁回传原题、原始模型输出、逐词元日志、权重、绝对路径或未脱敏的错误栈。只回脱敏摘要和文件散列。
- 恢复仅适用于技术中断。先确定缺件或错误原因，保留原目录和已产出的分片，恢复同版本与同输入后换全新目录完整重跑。运行目录冲突、跨批拼接、改样本数、调整门槛或用其他模型补票都不接受。研究判定未过即按本版收束。
