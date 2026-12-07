# 厂内运行：知识随机化（收窄版）G-H1-1 与 G-H1-2（`kr_h1_v2.2`）

单一入口、无人值守、可续跑。入口先只用 CPU 做清点（S0），清点不过就写出失败原因、以退出码 4 结束，**一张显卡都不占**；通过后依次做词表、透镜自检、冒烟、G-H1-1 主回合（只推理）、判定，再按协议自动进入 G-H1-2（短训练，GRPO 对 KR-GRPO，第 50 步中期读数、第 100 步判定），最后无论成败都打包。门槛与读数的定义见[冻结协议](../../research/protocols/kr_h1_v2.2.md)。

**v2 相对 v1 的变化（v1 没有产生读数）：** v1 的两次运行都在 `VOCAB` 阶段失败（短名字的虚构词不够）。v2 把虚构词池改成一个 7 字母大池、容量先证再用，空词前缀改为可证存在的规则，`searchR1_` 前缀在所有取模板行的地方统一处理；`VOCAB` 无论成败都写出清单（`vocab/vocab.json`，进文本包）；新增只用 CPU 的 `preflight`，可以**在保活训练继续运行时**先在真实语料上验过词表与透镜。门槛、题目、种子与 v1 完全相同。

**v2.1 相对 v2 的变化（v2 没有产生读数）：** v2 的 `preflight` 中 `S0`、`VOCAB` 通过，`LENSCHECK` 的改名往返自检失败：金答案别名里有两个词不在 wiki-18 里，却恰好落在虚构池里，改名时原样保留、反改名时被换成真名；没有进入任何显卡阶段。v2.1 的改动只有三处：（1）`VOCAB` 先抽好 G-H1-1 的 3,000 题、G-H1-2 开发集与训练表，把这些题面与金答案里的词也从虚构池里排除（只删候选，名称词表、双射、仿射置换、容量定义、空词前缀、题目、种子、门槛都不变）；（2）`LENSCHECK` 的往返核对加上开发集与训练表（只加不减），失败原因码按类别给；（3）**取消软截止时间，所有阶段都必须跑完**（含 A3/A4、RA 臂）；另外训练题来源改成与协议一致（先用 Search-R1 的 `train.parquet`，无则 FlashRAG），`resume` 会核对代码指纹。

**v2.2 相对 v2.1 的变化（v2.1 没有产生读数）：** v2.1 的 `preflight` 中 `S0`、`VOCAB` 通过（v2 的两处碰撞已排除），`LENSCHECK` 的改名往返自检在训练表 1 行失败：真名置换透镜把首字母大写的 `Iğdır` 写成目标名字的全大写写法 `PRISA`，反改名按全大写写回 `IĞDIR`，而土耳其字母 `ı` 的大小写映射不可逆；没有进入任何显卡阶段。v2.2 只改改名时的大小写写法：按该次出现的形态写（全小写、全大写、首字母大写；目标名字的规范写法是全大写缩写时，首字母大写写成 `Prisa` 这样）；这样写出的词若不是一个完整的词、或 `casefold` 后回不到原名（含 `ı` 的名字写成全大写、`İzmir` 这类 `casefold` 后带组合符的名字写成全小写或全大写等），就改用该名字的规范写法。`LENSCHECK` 另加一项穷举自检：名称词表与虚构池里每个词在三种大小写形态下的写法都合法（只加不减，失败原因码 `LENS_RENDER_FAIL`）。名称词表、虚构池、空词前缀、双射与仿射置换、题目、种子、门槛都不变，所以 `VOCAB` 清单里的数字与散列应与 v2.1 的运行完全相同（回传后由我们核对，厂内不必比对）。

- **不训练之外不带入任何新资产，不联网。** 用到的全部是厂内已有的模型、数据、索引与 Dr. Zero 仓库。
- **`preflight`（S0 + VOCAB + LENSCHECK）只用 CPU，可以在保活训练和常驻检索服务继续运行时执行；其后的全部阶段四卡满载，进入这些阶段之前请暂停保活训练和常驻检索服务。**
- **不要中途看结果决定下一步：** 判定路径不因中途读数提前停下，也不因看到读数而改任何参数。
- 耗时与卡时都是估计（首次实测后更新）：判定路径约 19–37 小时、约 80–150 卡时；**所有阶段（含 RA 臂与 A3/A4）都要跑完**，全程约 28–53 小时、约 110–215 卡时；判定在 `J2` 结束时已写进 `decision.json` 与 `STATUS.txt`，不必等 RA 臂跑完才能看到。

## 一、冻结条件

- `preflight` 不要求显卡空闲，也不占端口 8200 与 8201。
- 四张 H800 全开（`run`，以及 `preflight` 之后接着 `resume` 进入 `G1_SMOKE` 之前）。**暂停保活训练，并停掉 GPU 0 上常驻的检索服务**（启动检查要求每张卡已用显存不超过 1,024 MiB，且没有计算进程）；保活训练要一直暂停到 `BUNDLE` 结束；实验结束后先拉起检索服务，再拉起保活。
- 端口 8200（检索）与 8201（SGLang）须空闲。运行中不要单独执行 `run_p0.sh cleanup`（它会杀掉同一 `DRZERO_DIR` 下的流程）。
- 检查点盘留出 ≥ 350 GiB 空闲（可清 P0 与 RSPO 的旧检查点、旧运行目录），运行目录盘 ≥ 50 GiB，内存 ≥ 256 GiB。
- 入口设了离线环境变量（`HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`、`HF_DATASETS_OFFLINE=1`、`VLLM_NO_USAGE_STATS=1`、`DO_NOT_TRACK=1`、`WANDB_MODE=disabled`），不下载任何东西。
- 协议参数（样本量、盐、种子、门槛、透镜规格、回合数、解码参数、步数）全部写死在代码里。命令行只有路径、端口、显存兜底初值，以及只用于 CPU 阶段的 `--stop-after`（可选值只有 `S0`、`VOCAB`、`LENSCHECK`，`preflight` 与 `s0` 用它）；**没有软截止时间，没有改样本量、门槛、种子或跳过任何阶段的参数；命令行里已没有软截止时间的选项，传入旧的软截止选项会被当作未知参数拒绝启动（退出码 2）。**
- 工作区干净（`git status --porcelain` 无输出）；运行名须形如 `kr-h1-<小写字母、数字、连字符>`，目录已存在即拒绝启动；同一运行目录同时只允许一个编排器（`flock`）。
- 正式运行名固定为 `kr-h1-v22-run1`（`preflight` 与之后的 `resume` 用同一个名字；名字里不能带点号）；v1、v2 与 v2.1 留下的运行目录（含 `kr-h1-v2-run1`、`kr-h1-v21-run1`）原样保留，不要删，**也不要在其上续跑**（v2 的 `F.tsv` 是旧的，续跑会再次在 `LENSCHECK` 失败；`kr-h1-v21-run1` 是用旧代码开的，`resume` 会以 `RESUME_CODE_MISMATCH` 拒绝）。**一旦得到研究判定，不得重跑**；技术原因的 `INCOMPLETE` 或中途停下，可 `resume` 续跑同一运行，或换新运行名、用同一份代码与参数重跑。
- 运行目录与检查点目录放在厂内可写的 overlay 盘上，路径由厂内用环境变量 `KR_ROOT`（运行目录的父目录）与 `KR_CKPT_ROOT`（检查点目录）指定，下文一律用占位符 `/path/to/...`，具体路径不写进仓库；检查点目录所在盘须在整个运行期间都保留（容器重建或节点重启后不得清空），要能连续跑一两天。

## 二、需要在厂内已有的东西

| 名称 | 说明 |
| --- | --- |
| FlashRAG 数据目录 | 含 NQ test、TriviaQA test、PopQA test、HotpotQA dev、2Wiki dev、MuSiQue dev（各 ≥ 1,000 条有效题）、Bamboogle（125 题）与 `nq`、`hotpotqa` 的训练集 |
| 语料准备产物与已存语料向量 | 与 `rspo_diag` 用过的相同（`$WIKI_RSI_ROOT/answer-prior-prepare/` 与 `answer-prior-index`），不重新编码 |
| wiki-18 语料与 FAISS 索引 | `$DRZERO_DIR/corpus/wiki-18.jsonl` 与 Dr. Zero 检索用的 `e5_Flat.index` |
| 检索编码器 | e5-base-v2 |
| 起点模型 | Qwen2.5-3B-Instruct（Dr. Zero 第 1 轮解题者的起点，必需） |
| 智能体 A1（必需） | Search-R1 v0.3 3B（GRPO） |
| 智能体 A2 | Search-R1 qwen2.5-3b-it（GRPO，EM 奖励）；找不到则学生侧只用 A1，并记录缺失 |
| 教师 T | Qwen3-32B；找不到则教师侧记为「未测」 |
| 可选 | Qwen3-4B（A3）、任意 ≥ 7B 的 Search-R1 检查点（A4）；不进判定、只并报，**找到就必须跑完**；找不到记 `MISSING_MODEL`（`g1/optional_done.json`），不算失败 |
| Dr. Zero 仓库 | `$DRZERO_DIR`，提交 `98c4a6d`，含 `data/test.parquet`（其 `data_source` 带 `searchR1_` 前缀，入口按去前缀后的数据集名取模板行，行内保留上游原有的字符串）；训练模板由 `scripts/p0/run_p0.sh patch` 在本运行的独立目录下生成，不碰 P0 的旧目录 |
| 两个 Python 环境 | `AP_PYTHON`（rspo 用过的推理环境，vLLM 0.8.5.post1）与 `DRZERO_PY`（P0 用过的 `drzero` 环境） |
| 训练题 | 先用 Search-R1 的 `nq_hotpotqa_train/train.parquet`（`nq` 与 `hotpotqa` 各有足够多的去重有效行时就用它），否则才用 FlashRAG 的 `nq`、`hotpotqa` 两份训练集；`S0`、`VOCAB`、`PREP` 三处按同一规则取来源，来源不一致即失败（`LENS_TEXTS_SOURCE`、`LENS_TEXTS_MISMATCH`） |

模型路径没给时，入口按固定规则查找，并把找到的路径写进 `inputs.json`；A1、起点模型、e5 找不到会在 S0 直接报出（退出码 4，不占卡）。

## 三、第一条命令（在 work3 仓库根目录运行，建议放进后台会话）

```bash
git fetch origin refs/heads/main && git merge --ff-only FETCH_HEAD
git rev-parse HEAD          # 应为交付的提交号
git status --short          # 应无输出

export AP_PYTHON=/path/to/amp-env/bin/python
export DRZERO_PY=/path/to/conda/envs/drzero/bin/python
export DRZERO_DIR=/path/to/drzero
export WIKI_RSI_ROOT=/path/to/wiki_rsi_root
export KR_ROOT=/path/to/kr_h1_runs                 # 运行目录的父目录（厂内自行指定）
export KR_CKPT_ROOT=/path/to/large-disk/kr_h1_ckpt # 检查点目录（厂内自行指定，须跨重启保留）

# 1. 单元测试（CPU，两个环境各约 1 分钟），应全部 OK
$AP_PYTHON -m unittest discover -s tests -p "test_kr_*.py"
$DRZERO_PY -m unittest discover -s tests -p "test_kr_*.py"

# 2. preflight：S0 + VOCAB + LENSCHECK，只用 CPU，保活训练与检索服务可以继续运行（约 6–10 分钟，估计）；命令行不带软截止选项，也不带 --stop-after
bash scripts/run_kr_h1.sh preflight --id kr-h1-v22-run1 \
  --data-root /path/to/FlashRAG_datasets --corpus "$DRZERO_DIR/corpus/wiki-18.jsonl" \
  --index-root /path/to/answer-prior-index --faiss-index /path/to/wiki-18/e5_Flat.index \
  --e5 /path/to/models/e5-base-v2 --base /path/to/models/Qwen2.5-3B-Instruct \
  --a1 /path/to/SearchR1-v0.3-3B-grpo --a2 /path/to/SearchR1-qwen2.5-3b-it-em-grpo \
  --teacher /path/to/models/Qwen3-32B --qwen3-4b /path/to/models/Qwen3-4B \
  --train-parquet /path/to/nq_hotpotqa_train/train.parquet
echo "exit=$?"
```

**`preflight` 之后的分叉（不要自己改参数）：**

- 退出码 `0`、`STATUS.txt` 里 `S0`、`VOCAB`、`LENSCHECK` 都是 `DONE`：把 `STATUS.txt` 与文本包（里面有 `vocab` 节，即词表清单）回传；然后暂停保活训练、停掉检索服务，用**同一运行名** `resume` 跑完其余阶段，不带 `--stop-after`（`resume` 在进入 `G1_SMOKE` 之前会再检查一次四卡与端口是否空闲；它还会核对当前代码指纹与 `inputs.json` 里记的是否相同，不同即拒绝启动，原因码 `RESUME_CODE_MISMATCH`）：

  ```bash
  CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/run_kr_h1.sh resume --id kr-h1-v22-run1
  echo "exit=$?"
  ```

  所有阶段（含 RA 臂与 A3/A4）都会跑完，全程约 28–53 小时（估计）；并报阶段若技术失败，记 `FAILED` 并写 `FAILED_<阶段>.txt`，运行继续到打包，回传时一并带上。结束后先拉起检索服务，再拉起保活。
- 退出码 `4` 或 `3`（`S0` 或 `VOCAB`、`LENSCHECK` 失败）：不要改代码、不要删运行目录；把 `STATUS.txt`、文本包与每个 `FAILED_*.txt` 回传即可（词表清单无论成败都在 `vocab` 节里）。
- 不做 `preflight`、直接一次跑完时，把 `preflight` 换成 `run`（需要四卡与端口空闲），其余参数相同：`CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/run_kr_h1.sh run --id kr-h1-v22-run1 …`。

补充说明：

- 不知道的模型路径可以不写（`--a2`、`--teacher`、`--qwen3-4b`、`--a4`）；没有软截止时间，没有任何阶段会因为时间被跳过。仍保留的跳过只有一种：`J1` 判为 `G1_LENS_FAIL` 或 `G1_INCOMPLETE` 时按冻结判定表不跑 G-H1-2（记 `SKIPPED_PROTOCOL`）。
- 只想先确认清点：把 `preflight` 换成 `s0`（运行名另取，如 `kr-h1-s0-1`）。
- 入口以循环方式运行编排器：编排器自身被信号杀掉或内部异常（退出码 ≥ 70）时，自动以 `resume` 重启，最多 3 次。

## 四、运行顺序（阶段表，顺序固定）

| # | 阶段 | 做什么 | 估计耗时 |
| --- | --- | --- | --- |
| 1 | `S0` | CPU 清点：提交与代码指纹、两个环境的版本与导入、两个环境里的单测、数据与索引、模型、训练模板、磁盘与内存 | 5–10 分钟 |
| 2 | `VOCAB` | **先抽好三份要过透镜的样本（G-H1-1 的 3,000 题、G-H1-2 开发集、训练表）并存盘，排除其题面与金答案的词**（只用题面与金答案，不用任何模型输出）；再扫 wiki-18 建名称词表与 7 字母虚构词池，检查容量不等式，选空词前缀。无论成败都写 `vocab/vocab.json`（扫描行数、词形数 $\lvert W\rvert$、$\lvert W_7\rvert$、被排除文本词在池内的个数 $\lvert E_7\rvert$ 及清单、$\lvert V\rvert$、长度直方图、容量不等式两边的数、空词前缀） | 约 4–10 分钟（估计） |
| 3 | `LENSCHECK` | 透镜自检：双射、无不动点、写法穷举（名称词表与虚构池每个词在三种大小写形态下的写法都是一个完整的词、`casefold` 后回到原词）、改名往返（G-H1-1 的 3,000 题、开发集 3,125 题在评测世界 0–2、训练表全部行在训练世界、随机 10,000 个段落）、恒等透镜与原函数逐字节一致；`lenscheck.json` 另记写法的诊断计数（只依赖词表，不是读数） | ≤ 10 分钟 |
| 4 | `G1_SMOKE` | A1、A2 各 20 题 × 每个条件 1 回合 | 10–15 分钟 |
| 5 | `G1_MAIN` | 主回合：R / F / S / C / CF / CS 与阅读探针，分块写盘、可续 | 2–4 小时 |
| 6 | `J1A` | 选主透镜（透镜税与再识别率） | ≤ 5 分钟 |
| 7 | `G1_SCORE` | 教师侧打分（非关键：失败则教师侧记为「未测」） | 1–1.5 小时 |
| 8 | `J1` | G-H1-1 判定，立即刷新 `STATUS.txt` | ≤ 5 分钟 |
| 9–10 | `PREP`、`G2_SMOKE` | 三张训练表、开发集、闭卷过滤、模板与奖励自检；每臂训 2 步 | 约 1–1.5 小时 |
| 11–13 | `TRAIN_GRPO_50`、`TRAIN_KR_50`、`EVAL_50` | 两臂各训到第 50 步并评测（中期读数，不进判定） | 约 8–15 小时 |
| 14 | `J2_INTERIM` | 中期报告 | ≤ 5 分钟 |
| 15–17 | `TRAIN_GRPO_100`、`TRAIN_KR_100`、`EVAL_100` | 续训到第 100 步并评测 | 约 8–15 小时 |
| 18 | `J2` | G-H1-2 判定与总判定 | ≤ 5 分钟 |
| 19 | `TRAIN_RA` | Rufus-Air 式对照到 100 步并评测（不进判定、只并报；**必须跑完**，失败记 `FAILED`，不再写 `ra_skipped.json`） | 7–13.5 小时 |
| 20 | `G1_OPTIONAL` | A3、A4 的并报读数（不进判定、只并报；找到的必须跑完，找不到记 `MISSING_MODEL`） | 1.5–3 小时 |
| 21 | `BUNDLE` | 打包 ASCII 文本包（任何结局都执行） | ≤ 2 分钟 |

- **G-H1-2 是否开跑由 `J1` 自动决定：** `G1_LENS_FAIL` 或 `G1_INCOMPLETE` 时第 9–19 步记 `SKIPPED_PROTOCOL`（`G1_OPTIONAL` 不属 G-H1-2，任何情形都跑），直接打包；其余情形自动开跑，其结果只在学生侧通过时进入判定，否则只并报。
- 每个阶段在独立进程组里运行，输出直接写 `logs/<阶段>.log`（不经过管道）；阶段结束无论成败都杀掉整个进程组。
- 技术失败不是跳过：阶段出错先重试，仍失败则记 `FAILED` 并写 `FAILED_<阶段>.txt`；判定路径上的阶段失败即停止并打包（退出码 3），并报阶段失败则继续跑后面的阶段、最后照常打包。
- 重试与兜底：运行时错误同阶段续跑最多 2 次；显存不足按固定梯度下调（推理 `--gpu-memory` 0.72 → 0.65 → 0.60，检索查询块 2048 → 1024；训练与评测的 SGLang 显存比例依次下调 0.1，最多两次）；推理与评测 45 分钟、训练 60 分钟内日志与状态文件都没有增长视为卡死；自检失败不重试，关键阶段失败即停止并打包；损失出现 NaN / inf 不重试。
- 磁盘估计：检查点含优化器状态，3B 每个约 40–50 GB，每臂保留 2 个，三臂约 240–300 GB，加 HF 导出约 30 GB、词表与回合文件约 20 GB。

## 五、预期完成数

| 阶段 | 预期 |
| --- | --- |
| G-H1-1 | 3,000 题；A1：R / F / S 各 15,000 回合、C / CF / CS 各 9,000 回合（共 72,000），阅读探针约 3 × 2,500；A2：54,000 回合；教师侧约 30,000 条轨迹 × 2 个模型打分 |
| G-H1-2 | 三张训练表各 $N_{\text{train}} = 100 \times B + 2{,}000$ 行（$B$ 为模板的 `train_batch_size`；RA 表因闭卷过滤可能更少）；GRPO、KR、RA 各训到 100 步（RA 必须跑完）；开发集 3,125 题，每个检查点 12,500 个评测回合，判定路径共 4 个检查点（第 50、100 步 × 两臂） |
| 打包 | 文本包 1–3 片，每片 ≤ 90,000 字节 |

## 六、验收规则

- 退出码：`0` 全流程结束（含研究判定）；`1` 有效性不满足（`INCOMPLETE` 或 `PENDING`）；`2` 启动前拒绝（参数不合法、运行名不合规或目录已存在、工作区不干净；`run` 与进入 GPU 阶段前的 `resume` 另外检查：可见显卡不足 4 张、任一卡被占用、端口被占；`preflight` 与 `s0` 不检查显卡与端口）；`3` 关键阶段在重试后仍失败、已停止并打包（原因见 `FAILED_*.txt`）；`4` S0 清点不过（未占卡，`S0_FAILED.txt` 列出每一项）。
- 阶段完成标记在 `stages/<阶段>.json`（状态、起止时间、尝试次数、退出码、输出文件的 SHA-256）；`resume` 只跳过状态为 `DONE` 且输出散列一致的阶段，`RUNNING` 视为被中断、重做。
- 失败原因写在 `FAILED_<阶段>.txt`：第一行是原因代码（如 `GPU_BUSY`、`DISK_LOW`、`MISSING_<项>`、`ENV_<项>`、`UNITTEST_FAIL`、`LENS_BIJECTION_FAIL`、`LENS_RENDER_FAIL`、`LENS_ROUNDTRIP_FAIL`、`IDENTITY_PARITY_FAIL`、`TOOL_PARITY_FAIL`、`TEMPLATE_PARITY_FAIL`、`REWARD_PARITY_FAIL`、`CONFIG_DIFF_FAIL`、`SMOKE_FAIL`、`OOM_AFTER_FALLBACK`、`HANG_TIMEOUT`、`NAN_LOSS`、`CKPT_MISSING`、`CONVERT_FAIL`、`SGLANG_START_FAIL`、`RETRIEVER_START_FAIL`、`RA_TOOLCOUNT_UNAVAILABLE`、`RA_TABLE_FAIL`、`LENS_TEXTS_SOURCE`、`LENS_TEXTS_MISMATCH`、`FIC_SAMPLE_SHORT`、`FIC_SPACE_SHORT`、`RESUME_CODE_MISMATCH`；其中 `LENS_BIJECTION_FAIL`、`LENS_RENDER_FAIL`、`LENS_ROUNDTRIP_FAIL`、`IDENTITY_PARITY_FAIL` 按自检失败的类别给，同时有几类时按此顺序取第一个），随后是一句话说明、尝试次数、每次的退出码与对应日志最后 200 行。
- 研究判定以 `decision.json` 与 `STATUS.txt` 为准，判定规则只在冻结协议里，不在本指南里复述。

### 周一怎么看

- `cat $KR_ROOT/kr-h1-v22-run1/STATUS.txt`：最上面三行是总判定、G-H1-1 判定、G-H1-2 判定与关键数字；下面是每个阶段的状态、起止、耗时、进度（如 `step 73/100`、`chunks 41/48`）与最近一次日志时间；最后是失败清单与下一步。
- 有失败：`ls $KR_ROOT/kr-h1-v22-run1/FAILED_*.txt`。
- 运行目录里还有 `progress.json`（同内容的机器可读版）、`g1/verdict.json`、`g2/verdict.json`、`decision.json`。

## 七、回传清单（纯 ASCII，粘进 Word，单块 ≤ 90 KB）

0. `preflight` 结束后先回传：`git rev-parse HEAD`、入口最后一行、`STATUS.txt`、文本包（含 `vocab` 节）；
1. `git rev-parse HEAD`；
2. 两个环境的单元测试终端输出；
3. 入口终端的最后一行（JSON：运行名、提交号、指纹、三个判定、各阶段状态、文本包各片的字节数与 SHA-256）；
4. `STATUS.txt` 全文；
5. 文本包全文：`return_bundle.txt`，或 `return_bundle.part<i>of<n>.txt` 按序号逐个整体粘贴（分节为 `inputs`、`s0`、`vocab`、`lenscheck`、`g1_readouts`、`g1_verdict`、`g2_checks`、`g2_interim`、`g2_readouts`、`g2_verdict`、`decision`、`timings`、`failures`、`examples`）；
6. 若有失败：每个 `FAILED_*.txt` 全文（已含日志最后 200 行）。

**回执正文只写入口最后一行与是否通过，不摘录包内数字。**

## 八、留在厂内（不回传）

逐条轨迹与打分（`g1/`、`score/`、`g2/eval/`）、训练检查点与 HF 导出、三张训练表与开发集、词表、全部日志。

## 九、不要做

- 不改任何协议参数；不只跑其中一部分（正式运行不用 `--stop-after`，也没有任何按时间中途停下的办法）；已得到研究判定的运行不重跑。
- 不要在运行中拉起保活训练或检索服务；不要在同一 `DRZERO_DIR` 下并行跑 P0；不要在 `kr-h1-v21-run1`、`kr-h1-v2-run1` 或 v1 的运行目录上续跑。
