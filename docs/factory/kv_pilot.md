# 共享 GQA 整页选择 · 厂内离线首试（已收束）

**2026-12-31 排期。** #105 已完成预检、冒烟、规划和独立裁决，按协议判 `RESEARCH_STOP`。本页下列命令供追溯。当前执行入口为[相邻干扰首试无卡检查](neighbor_pilot.md)，有本地 KV 补丁时按其第 1 节另检出。 [判定依据](../../research/DECISION_LOG.md#2026-12-31--收束共享-kv-并启用相邻干扰首试)

## 历史执行说明

执行[冻结协议](../../research/protocols/kv_pilot_v1.md)。只运行推理。先做 CPU 自检和无卡预检，满足条件再暂停保活，依次运行四卡冒烟、规划及独立裁决。全程只使用已有本地模型、题库和依赖。提交以 A 核验公开 main 后随本指南交接的 40 位提交号为准，运行目录 `version.json` 保存实际提交号与代码、协议摘要。

**2026-12-31 资产补齐。** 上次无卡预检在资产清点处停止，缺 Qasper 训练文件和项目排重清单。已有 Ai2 原始压缩包时，按第 2 节核验并提取训练文件，从本仓复制 [exclusions.json](kv_pilot/exclusions.json)，再用第 3 节的新目录重跑无卡预检。

## 1. 版本与第一条命令

在仓库根目录按交接号快进核对。此后离线。默认用 `python3`，也可提前把 `KV_PYTHON` 设为厂内已有解释器的绝对路径。脚本使用 `-I` 隔离用户路径，从任意目录按脚本实际位置调用本仓模块，相对资产和输出路径以启动目录为准。

```bash
git pull --ff-only origin main
git rev-parse HEAD
git status --short
sha256sum research/protocols/kv_pilot_v1.md
bash scripts/run_kv_pilot.sh --selftest
```

确认 HEAD 与本轮交接一致，协议 SHA-256 为 `7a5ddb67218571e3989e2c5c62e122b9a1dfaf353c074d1e15008db3a6781bb2`。本版冻结代码为 `38a34e8742fda9a268d3dd26ddb6c250969303aa`。以下两条校验均应以 0 退出。

```bash
git diff --exit-code 38a34e8742fda9a268d3dd26ddb6c250969303aa HEAD -- scripts/run_kv_pilot.sh 'work3/kv_pilot*.py' work3/pilot_common.py work3/dgr_stats.py research/protocols/kv_pilot_v1.md
git diff --exit-code HEAD -- scripts/run_kv_pilot.sh 'work3/kv_pilot*.py' work3/pilot_common.py work3/dgr_stats.py research/protocols/kv_pilot_v1.md
```

无参数也运行标准库自检。它覆盖分词、判分、存储与进程替身、异常回传等边界。真实权重、CUDA 数值、可用内核、长文数量和运行速度均须另验。可独立运行 `python3 -B -m unittest discover -s tests -p 'test_kv_pilot*.py' -q` 和 `bash scripts/run_kv_pilot.sh --help`。

## 2. 准备 Qasper 资产与本地配置

### 校验并提取训练文件

在仓库根目录执行下列命令。若压缩包放在其他位置，先改 `archive`。核对通过后只提取 `qasper-train-v0.3.json`，验证集留在包中。如果训练 JSON 已解出，命令会用归档中的训练成员比对字节。任一校验失败则停止，保留现场供复核。 [Ai2 归档校验值](https://huggingface.co/datasets/allenai/qasper/blob/main/dataset_infos.json#L313) · [Ai2 划分文件名](https://huggingface.co/datasets/allenai/qasper/blob/main/qasper.py#L156)

```bash
(
  set -euo pipefail
  archive=qasper-train-dev-v0.3.tgz
  member=qasper-train-v0.3.json
  train="data/qasper/$member"
  printf '%s  %s\n' a28fdf966db827bcee3d873107d6b6669864fb7ca8fbf73a192f5e39191bdb5a "$archive" | sha256sum -c -
  mkdir -p data/qasper
  if [ -e "$train" ]; then
    tar -xOzf "$archive" "$member" | cmp - "$train"
  else
    tar -xzf "$archive" -C data/qasper --keep-old-files "$member"
  fi
  sha256sum "$train"
)
```

最后一条输出的 **训练 JSON 摘要**写入本地配置的 `train_sha256`。保留归档摘要作为来源校验记录。

### 复制项目排重清单

`exclusions.json` 由工作三编制，所以下载包里找不到。`history` 记录项目曾用的论文或题目，`formal` 记录正式评测封存的论文或题目。任一规范键命中即剔除整篇。

截至本次核查，工作三的历史训练、逐题筛查和评测未使用 Qasper。当前拟用的 LongBench 原版正式范围是多文档问答和摘要，Qasper 属于单文档问答。随本指南交付的 [清单](kv_pilot/exclusions.json) 据此在两侧分别记录 `source` 和 `verified_empty: true`。若已另行使用 Qasper 或调整正式范围，先重核对应一侧。 [项目决策记录](../../research/DECISION_LOG.md) · [LongBench 任务分类](https://huggingface.co/datasets/zai-org/LongBench#task-statistics)

将清单放入本地数据目录。已有同名文件时保留原文件。已按上次交接准备且核查范围一致的清单可直接沿用，其他情况先核验来源与适用范围。

```bash
(
  set -e
  mkdir -p data/qasper
  if [ -e data/qasper/exclusions.json ]; then
    printf '%s\n' '已保留现有 data/qasper/exclusions.json'
  else
    cp docs/factory/kv_pilot/exclusions.json data/qasper/exclusions.json
  fi
)
```

### 核对本地配置

使用已被 Git 忽略的 `configs/local.kv.json`。下例中的路径及摘要换成真实值。配置、数据、核查记录及原始日志只留厂内，配置无需凭据。

```json
{
  "model_id": "Qwen/Qwen2.5-7B-Instruct",
  "model": "models/Qwen2.5-7B-Instruct",
  "qasper_version": "0.3",
  "split": "train",
  "qasper_train": "data/qasper/qasper-train-v0.3.json",
  "train_sha256": "填入经来源清单核验的训练文件64位小写十六进制摘要",
  "exclusions": "data/qasper/exclusions.json",
  "candidates": {
    "model": [],
    "qasper_train": [],
    "exclusions": [],
    "longbench": [],
    "longbench_scorer": []
  }
}
```

- `model` 指向完整未量化 7B Instruct 权重目录，含 `config.json`、分片索引与 safetensors 权重或单一 `model.safetensors`、分词器 JSON、聊天模板和 EOS 配置。先核本地来源及变体。使用 Transformers 4.56.2、PyTorch ≥2.5，支持 BF16、GQA 及 PyTorch Flash SDPA，另需 tokenizers、safetensors。Parquet 才需要 pyarrow。预检能识别版本和内容，实际内核由冒烟核。
- `qasper_train` 只接受一份来源完整可核的 Qasper v0.3 原生 train，允许保留整篇结构的本地 JSON、JSONL、Parquet 转换。转换版对照已核原件、转换记录和产物摘要。缺可信依据即停报。 [数据卡](https://huggingface.co/datasets/allenai/qasper)
- 原生 JSON 顶层为论文号到对象的映射，也支持每行或每项一篇、含 `id` 或 `paper_id` 的对象。需 `title`、`abstract`、`full_text[].section_name/paragraphs[]`、`qas[].question_id/question/answers[].answer`。支持嵌套对象数组和等长列。答案保留 `unanswerable` 布尔标记、`yes_no` 布尔或 null、`free_form_answer`、`extractive_spans`。计分代码在 `work3/kv_pilot_data.py` 的 `score`。不接收检索结果、拆散后无文章 ID 的题、只剩标签的记录或暴露的旧测题。
- `candidates` 可选，数组中可列其他已知资产路径。仅记录指定候选的存在性，首选路径缺失时不会切换。正式 LongBench 和官方判分器在此只记路径状态，不打开正式样本。正式前另核原件和作者评分。历史 NQ、HotpotQA 逐题池整体避开，按真实履历核 Qasper 交集。

如需更新排重清单，两侧都保留 `paper_ids`、`question_ids`、`questions` 三个数组与可复查来源。只列题键，封存答案始终隔离。有键的一侧去掉 `verified_empty`。无法证明历史或封存边界时停止。运行会记录来源摘要、键数、剔除数及各层长度和数量。

## 3. 无卡预检

沿用上次已可运行的 `continual` 环境。先激活该环境，再设定 `KV_PYTHON`。保留原停机目录，重跑使用全新的 `outputs/kv-check-r2`。该目录若已存在，选其他新目录，并同步替换后续 `--prior` 和回传路径。各阶段使用相同提交、解释器、配置内容和资产。

```bash
KV_PYTHON="$(command -v python)"
export KV_PYTHON
bash scripts/run_kv_pilot.sh --preflight --config configs/local.kv.json --out outputs/kv-check-r2
```

预检隐藏所有 GPU，读库版本、模型组件及权重摘要，使用实际快速分词器做全提示编码和取样。核 `paths.local.json` 中解释器、评分器、候选路径和缺失项，`inventory.json` 中可用性，`assets.json` 和 `coverage.json` 中版本、内容散列、排重、长短覆盖与划分。前缀长 2,048–6,143 和 6,144–16,384 各至少 148 篇，固定各取 4 篇冒烟、16 篇规划、128 篇裁决。只在 `preflight_metrics.json` 为 `READY_SMOKE` 且有 `complete.json` 时继续。任何缺项或数据不足按第 6 节回传。

## 4. 真实冒烟与一次完整首试

**先暂停四卡保活训练并确认四张 H800 空闲**。可见卡默认 0、1、2、3，已有 `CUDA_VISIBLE_DEVICES` 时须恰好四卡。每进程常驻一份底座，按题分卡、长度降序组批。每卡显存分配上限 0.92，每批最多 16 序列、32,768 个填充前缀位，限制填充、避免完整注意力矩阵。运行中不调批、不切内核、不改数据。

```bash
bash scripts/run_kv_pilot.sh --smoke --config configs/local.kv.json --prior outputs/kv-check-r2 --out outputs/kv-smoke
```

核 `smoke_metrics.json` 的 `READY_PILOT`、`complete.json` 和四卡释放。8 题共 248 次生成，另有 8 题 × 2 路 × 4 步校验。`batches[].validation` 分别给出原模和同选集掩码的四步误差、绝对位置和物理写位。全部通过才继续，首试前再次确认四卡空闲。

```bash
bash scripts/run_kv_pilot.sh --pilot --config configs/local.kv.json --prior outputs/kv-smoke --out outputs/kv-pilot
```

| 阶段 | 独立篇数 | 每卡篇数 | 实际生成 | 完成标志 |
| --- | ---: | ---: | ---: | --- |
| 预检 | 296 | 无 | 0 | `READY_SMOKE` |
| 冒烟 | 8 | 2 | 248 | `READY_PILOT` |
| 规划 | 32 | 8 | 992 | `OPEN_JUDGE` 及 `lock.json` |
| 裁决 | 256 | 64 | 7,936 | `PRIORITY` 或 `RESEARCH_STOP` |

首试命令自动跑完规划并保存强线锁定，再用同一批工作进程跑独立裁决，合计 8,928 次。每题稠密 1 次加十个压缩臂各三窗，共 31 次。判定看 `pilot_metrics.json`。4 点机会至少 31/768，配对区间以 256 个簇计，joint F1 须胜规划锁定线、裁决最强轻量线和两个交换消融，绝对稠密差距缩小，持久存储和含选择总峰值均下降。完整结果与区间一起复核。进程退出后确认四卡释放并恢复保活。技术异常、研究停止均不自行启动备选。

## 5. 工时复算

原先首试约 11.24 小时、正式约 79.91 小时为四卡情景。看 `events.json`、`generation_wall_s`、`wall_s_through_release` 与 `validation_gpu_s` 区分墙钟和额外校验卡秒。规划与裁决共用一次载入，`pilot_metrics.json` 的累计墙钟已含规划。`arms` 按臂汇总卡秒、最大已分配峰值和实际生成。`batches` 可按卡、批、臂、窗与匿名题行对齐，包含预填、观测、选择、搬运、首词、解码、端到端、实际物理存储、填充、临时量、解码槽和吞吐。首词时延与各阶段有重叠，勿加两次。

`forecast` 将每臂四项预填合计除以填充前缀位，将解码秒除以实际批槽，剩余端到端开销按批均摊。按真实分片、每题最多 128 个解码位代入，取最慢卡估算规划与裁决的生成墙钟。正式情景暂按 2,048 题、每卡 512 题、每题 16,384 输入位、128 输出位、每题单批、稠密一次、十压缩臂各三次。`formal_remaining_h` 是 120 小时减这些已实现臂估时的余额。须再用实际长度和有效批重算，加入 CORE、ResKV、正式评测与验证、较长摘要、加载和其他固定开销，避免和原固定项重复计费。120 小时仅限制正式单轮。缺关键资产、截至 2027 年 1 月 2 日仍无首试回传或正式工时超限时，回报后评估首备。

## 6. 回传与故障

- 报交接提交、退出码、最后阶段、用时及四卡释放状态。回传 `outputs/kv-check-r2/return_preflight/`、`outputs/kv-smoke/return_smoke/`、`outputs/kv-pilot/return_plan/` 和 `outputs/kv-pilot/return_pilot/`。技术失败另回对应目录的 `return_stop/` 及所有已完成阶段包。
- 每个包保留 `index.json` 与全部 `part-*.txt`，按索引顺序逐块核字节数与 SHA-256，再原字节拼接核整体摘要，依次作 base64 解码、gzip 解压、JSON 读取。每块至多 80 KiB，勿加换行。包含版本、资产摘要、匿名簇键、得分、计数、资源和决策。完整配置、`paths.local.json`、题及答案、模型、原始日志和各卡报错仅留厂。
- 退出 0 表示执行完协议，去留读阶段 decision。退出 1 表示技术停止，2 为命令参数错误。核 `failure.log`、`worker-卡号.log`、`progress.json` 和对应阶段 `*.progress.jsonl`，只补充脱敏故障位置。目录已存在、创建失败、参数错误、断电或硬杀可能没有失败包，回已有完整包、脱敏终端摘要及最后完整计数。禁止复用旧目录或拼接残批。技术恢复仅可按相同冻结条件从新目录重做失败阶段。资产、配置或代码变动从预检重新核对，涉及条件或门槛的改变须先另版冻结。
