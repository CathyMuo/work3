# 厂内运行：补检索发证第二个实验在 HoVer 上的预审运行（`claim_cert_b1_v1`，备选测试台）

FEVER 的正式运行判定为「测不了（深读无余量）」，按协议判定表第 6 行启用备选测试台 HoVer。HoVer 的清点已经完成并冻结为入口的常量，见[冻结协议](../../research/protocols/claim_cert_b1.md)文末的修订 3 与修订 4。本指南是 HoVer 的**预审运行**；之后是家服的标签预审，再之后才是正式运行（另有指南）。

- **数据不用另带。** HoVer 的 train、dev 两个官方文件已在本仓库 `datasets/hover/`（来源、校验值与 CC BY-SA 4.0 署名见该目录的说明），拉取仓库即得。
- **只推理，不训练。** 预审运行对预审池的 4,000 条论断检索前 20 段，两个核验器各跑 8 个提示，做技术验收并导出 120 条盲审样本。**不输出任何保留率、阈值或增益。**
- **四卡满载，运行期间请暂停保活训练。** 预计 15–20 分钟，约 1 卡时（推算，首次实测后更新）。

## 一、冻结条件

- **四卡全开，暂停保活。** 运行结束再恢复。
- **不带入新资产，不联网。** 入口设了离线环境变量，不下载任何东西。
- **数据核对不符即停。** 入口启动时重读 `datasets/hover/` 的两个文件，重算 R1–R7 的三个集合与修订 4 冻结的全部常量（两个文件的行数与 SHA-256、R2、R3、R6 的计数、三个集合的条数、真假数与键校验值、4,272 个划分单位），任何一项不符就停下（判 INCOMPLETE），不加载模型。
- **不动已有目录。** FEVER 的 `claim-cert-b1-pilot1/`、`claim-cert-b1-run1/`、各清点与事后诊断目录都只读不写，请继续保留。HoVer 的运行名必须以 `claim-cert-b1-hover-` 开头，只在 `$WIKI_RSI_ROOT/<运行名>/` 下写文件；运行名已存在时拒绝启动。
- **协议参数不可调。** 门槛、网格、划分、提示词都写死在代码里；命令行只有路径与批量参数。
- **工作区干净。** 第一条命令之后用 `git status --short` 确认没有本地修改。HoVer 的正式运行要求与本次预审运行是同一份代码（代码指纹相同），中间只允许有只改文档的提交。

## 二、需要在厂内已有的东西

| 名称 | 位置（与 FEVER 的运行相同） |
| --- | --- |
| HoVer 两个官方文件 | 本仓库 `datasets/hover/`（入口缺省读这里） |
| 语料准备产物 | `$WIKI_RSI_ROOT/answer-prior-prepare/` |
| 已存语料向量 | `/root/develop/workspace/answer-prior-index`（其中 `e5/` 下的分片和清单，不会重新编码） |
| wiki-18 语料 | `$DRZERO_DIR/corpus/wiki-18.jsonl` |
| 主臂核验器 | Qwen3-4B |
| 副臂核验器兼判官 | `/root/develop/workspace/models/Qwen3-32B`（每个副本两卡，共两个副本） |
| 检索编码器 | e5-base-v2（与已存向量同一份） |

Python 环境与 FEVER 的运行相同（`AP_PYTHON`），需要 vLLM。`WIKI_RSI_ROOT` 要与以后的正式运行是同一个目录：入口要从那里读本次预审运行的汇总。

## 三、预审运行

在 Work3 仓库根目录依次执行：

```bash
git fetch origin refs/heads/main && git merge --ff-only FETCH_HEAD
git rev-parse HEAD
git status --short          # 应无输出

# 0. HoVer 文件的校验值：应与下面两行逐字相同
#    1f1cd57abd616fa00c70bdc575ce77c16fc6cf1a6cffd5ff87c208030a336bb6  datasets/hover/hover_train_release_v1.1.json
#    67c14858f2d7fcdb96b6fe3d538ffcd6f76e3ba594aa2c0cd4359f601101e89d  datasets/hover/hover_dev_release_v1.1.json
sha256sum datasets/hover/hover_train_release_v1.1.json datasets/hover/hover_dev_release_v1.1.json

export AP_PYTHON=/path/to/amp-env/bin/python
export WIKI_RSI_ROOT="$PWD/outputs/wiki_rsi"
COMMON=(--corpus "$DRZERO_DIR/corpus/wiki-18.jsonl"
        --verifier /path/to/models/Qwen3-4B --judge /root/develop/workspace/models/Qwen3-32B
        --e5 /path/to/models/e5-base-v2 --index-root /root/develop/workspace/answer-prior-index)

# 1. 单元测试（CPU，约一分钟）：四条都应全部 OK，依次是 41 项、30 项、18 项、10 项
$AP_PYTHON -m unittest discover -s tests -p "test_claim_cert_b1.py"
$AP_PYTHON -m unittest discover -s tests -p "test_claim_cert_b1_inventory.py"
$AP_PYTHON -m unittest discover -s tests -p "test_claim_cert.py"
$AP_PYTHON -m unittest discover -s tests -p "test_claim_cert_b1_posthoc.py"

# 2. 预审运行（四卡，15–20 分钟，暂停保活）：最后一行应含 "verdict": "PASS"
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/run_claim_cert_b1.sh pilot --testbed hover \
  --id claim-cert-b1-hover-pilot1 "${COMMON[@]}"
```

- 第 1 步第一组的 41 项里有一项会重算 `datasets/hover/` 两个文件与修订 4 的全部常量；它不过，说明文件在传输中被改过，请停下回报，不要往下跑。
- `--testbed hover` 缺省读本仓库的 `datasets/hover/`，不要加 `--data-root`。厂内若另有同样的两个文件，可以写 `--dataset-dir <目录>`，目录里文件名不改；校验值仍须与第 0 步的两行相同。

### 这一步做什么

1. **核对输入。** 数据与修订 4 的常量逐项核对；语料与准备产物一致；三个模型逐文件算散列；已存向量的清单与 e5 模型一致。
2. **检索。** 查询是论断原文，四卡在已存向量上精确取前 20 段。
3. **主臂核验。** Qwen3-4B 每卡一个副本，每条论断 8 个提示：闭卷是非 c0；带前 1、3、5、10、20 段的是非 c1–c20；带前 1、3 段的三选一 n1、n3。
4. **副臂核验。** Qwen3-32B 两个副本、每个两卡，同样 8 个提示。
5. **技术验收**（下表），并把正式运行的分析代码在预审池上用 3 次划分跑一遍（同一 `hpqa_id` 的论断同进同出），只看能否跑通，结果丢弃。
6. **导出盲审样本。** 按「数据集标签 × 判官结论」分四格，共 120 条；每条只有论断原文和检索排名前 5 段的标题与正文前 600 字符，不含标签、得分、格子。
7. **打包。** 三个文本包，各段只含 ASCII 字符。

**批量设置**按上限（四卡满载），默认值即可，不用另写：

| 参数 | 默认值 |
| --- | --- |
| `--gpu-memory`（vLLM `gpu_memory_utilization`） | 0.92 |
| `--max-num-seqs` | 1024 |
| `--max-batched-tokens` | 131072 |
| `--chunk`（每次调用的论断数，乘 8 个提示） | 1024 |
| `--judge-tp`（Qwen3-32B 每个副本的卡数） | 2 |

E5 检索每块 4,096 条查询 × 2,097,152 段。

### 预期与验收

- **预期完成数。** 预审池 4,000 条论断（真 2,000、假 2,000），两个臂各 4,000 × 8 个提示；导出 120 条盲审样本；三个文本包；终端最后一行是一条 JSON：`verdict`、`checks`（八项）、三个文本包的路径、字节数与 SHA-256、用时。
- 八项全部为真才是 `PASS`，退出码 0：

| 检查名 | 含义 |
| --- | --- |
| `data_matches_inventory` | 数据与修订 4 的常量逐项相符 |
| `search_filled` | 每条论断都检索满 20 段 |
| `primary_parsed` | 主臂 6 个是非提示的解析率都不低于 0.95 |
| `judge_parsed` | 副臂 6 个是非提示的解析率都不低于 0.95 |
| `primary_auc` | 主臂读前 20 段时能区分真假论断（协议写定的下限） |
| `analysis_dry_run` | 正式运行的分析代码在预审池上跑通 |
| `audit_exported` | 盲审样本导出完成（某格不足时全取，不算失败） |
| `bundles_within_limit` | 三个文本包各不超过 400,000 字节 |

其他结果：

- **`FAIL`（退出码 1）**：原样回报终端最后一行，并指出哪几项为假，附 `worker-*.log` 的最后 100 行。**这时只回传终端输出和日志，不回传三个文本包。**
- **`INCOMPLETE`（退出码 3）**：运行中途停下。回报最后一行、`incomplete.json` 全文和 `worker-*.log` 的最后 100 行。若最后一行写着 "data differ from the frozen inventory"，再附 `claim-cert-b1-hover-pilot1/data_check.json`。
- **启动即被拒绝（退出码 2）**：最后一行是参数错误的提示，原样回报。
- 排查后重跑请换新运行名（`claim-cert-b1-hover-pilot2`），不改任何参数。

### 回传（只在 `PASS` 时）

运行目录是 `$WIKI_RSI_ROOT/claim-cert-b1-hover-pilot1/`。

1. `git rev-parse HEAD` 的输出与第 1 步四条单测的输出。
2. 预审运行的终端输出（至少最后一行）。
3. 三个文本包全文，**分三次粘贴，按下面的顺序**，从第一行到最后一行，不删改、不截断：
   - `audit/audit_samples_1.txt`（条目 1–60，约 200–250 KB）；
   - `audit/audit_samples_2.txt`（条目 61–120，约 200–250 KB）；
   - `return_bundle.txt`（诊断包，几十 KB，最后贴）。

**回执正文只写技术验收是否通过，不要摘录诊断包里的任何数字，也不要概括盲审样本的内容。** 诊断包里的盲审对照表要等家服盲标冻结之后才打开。只回传以上文本包全文与终端输出，不回传其他文件。

**留在厂内：** `claims.jsonl`（逐条得分与组键，不含论断文字）、`search.npz`、`primary-*.jsonl`、`secondary-*.jsonl`、`queries.json`。

## 四、常见问题

| 现象 | 处理 |
| --- | --- |
| 核验阶段显存不足（OOM） | 依次试 `--max-batched-tokens 65536`，再试 `--gpu-memory 0.88`；换新运行名重跑 |
| 副臂阶段报张量并行或 NCCL 端口错误 | 回传 `worker-secondary-*.log` 最后 100 行；可临时改用 `--judge-tp 4`（单副本四卡），换新运行名重跑。正式运行时用同样的值 |
| 报 "does not match the stored-index manifest" | `--e5` 或 `--index-root` 与方案 A 用的不是同一份；改回原路径。程序不会重新编码 |
| 报 "--corpus differs from the prepared corpus" | `--corpus` 要用方案 A 准备语料时的同一个文件 |
| 报 "data differ from the frozen inventory" | `datasets/hover/` 下的文件有变动，或 `--dataset-dir` 指错了目录；回传 `data_check.json` |
| 报 "--id must be claim-cert-b1-hover-<name>" | HoVer 的运行名必须以 `claim-cert-b1-hover-` 开头 |
| 不要做的事 | 不要改门槛、划分次数和提示词；不要跳过预审运行；不要在 FEVER 的运行名下跑 HoVer |

## 五、之后

- 家服用本次的盲审样本做标签预审（盲标、冻结、20 条复核、揭盲），把判定写进 `research/protocols/claim_cert_b1_hover_preaudit.json` 并推送。
- 通过后才是 HoVer 的正式运行（正式集 8,000 条，四卡，约 25 分钟，运行期间同样暂停保活），届时另给指南与确切的提交号。正式运行要求代码指纹与本次预审运行相同；预审运行之后指纹覆盖的 12 个文件如有改动，预审运行须重跑、盲标须重做。
- 现在不用准备正式运行。
