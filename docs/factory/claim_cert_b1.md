# 厂内运行：补检索发证第二个实验（`claim_cert_b1_v1`）

> **已收束（2026-12-03，反馈 #73）：备选测试台 HoVer 的预审运行 `claim-cert-b1-hover-pilot1` 经标签预审判定为不通过（`FAIL` / `UNTESTABLE_LABELS`，标签噪声地板 0.1633 > 0.05），预审记录 `research/protocols/claim_cert_b1_hover_preaudit.json` 已入库。按冻结协议不做 HoVer 正式运行，厂内无需再跑 HoVer 正式运行；FEVER 与 HoVer 双测试台均读到「测不了」，方案 B 按协议第九节第 2 条正式收束（卖点记为「在标准测试台上测不了」）。请保留 `claim-cert-b1-pilot1/`、`claim-cert-b1-run1/` 与 `claim-cert-b1-hover-pilot1/` 全部文件，详见[冻结协议](../../research/protocols/claim_cert_b1.md)文末记录。**
>
> **此前状态（2026-12-02，反馈 #71）：FEVER 的正式运行 `claim-cert-b1-run1` 判定为「测不了（深读无余量）」，按协议启用备选测试台 HoVer。本指南的预审运行与正式运行都不要再跑：修订 3 改了升级规则的并列定序，代码指纹已变，正式运行入口会拒绝启动。下一步见 [HoVer 预审运行](claim_cert_b1_hover.md)（HoVer 清点已完成并冻结，见 [清点指南](claim_cert_b1_hover_inventory.md)）。请保留 `claim-cert-b1-pilot1/` 与 `claim-cert-b1-run1/` 全部文件，事后诊断要读后者的逐条得分。**
>
> **此前状态（2026-12-02 上午）：预审运行 `claim-cert-b1-pilot1`（反馈 #70）与标签预审均已通过，预审记录 `research/protocols/claim_cert_b1_preaudit.json` 已入库。请直接按第五节启动正式运行 `claim-cert-b1-run1`（四卡，运行期间暂停保活）。** 标签噪声地板 0.0333，门槛 0.05；详见[冻结协议](../../research/protocols/claim_cert_b1.md)文末的预审记录。第三节的预审运行不要再跑。

只读清点已完成（反馈 #69），FEVER 按协议规则 R1–R7 落定，数据与协议的假设一致，门槛与数字都不用改。清点结果已写进[冻结协议](../../research/protocols/claim_cert_b1.md)文末的修订 1。

本实验分两次 GPU 运行，中间隔一次家服的标签预审：

1. **预审运行（已完成，反馈 #70）。** 对预审池的 4,000 条论断检索前 20 段，两个核验器各跑 8 个提示，做技术验收，导出 120 条盲审样本，打成三个文本包。**不输出任何保留率、阈值或增益。**
2. 家服盲标、冻结、复核、揭盲，把预审判定写进公开仓库（`research/protocols/claim_cert_b1_preaudit.json`）。已完成，判定为通过。
3. **正式运行（本次要做的）。** 对正式集的 10,241 条论断跑同样的配置，50 次划分出判定。见第五节。

- **不需要带入新资产。** 数据、语料、已存向量和三个模型都是厂内已有的。
- **只推理，不训练。** 四卡全开，批量按上限设置；**运行期间请暂停保活训练。**
- **预计用时。** 预审运行 15–20 分钟，正式运行 30–45 分钟（四卡）。两次合计约 5 卡时。都是推算，首次实测后更新。

## 一、冻结条件

- **四卡全开，暂停保活。** 两次运行都占满四卡。
- **不带入新资产，不联网。** 入口设了离线环境变量，不下载任何东西。
- **数据核对不符即停。** 入口启动时重读 `fever/dev.jsonl` 与 `fever/train.jsonl`，按 R1–R7 重算三个集合，与清点回执的文件校验值、条数、键校验值逐项核对；任何一项不符就停下（判 INCOMPLETE），不加载模型。
- **不动已有目录。** `claim-cert-b1-inventory/`、`claim-cert-run-j1/`、`answer-prior-*` 都只读不写。每次运行只在 `$WIKI_RSI_ROOT/<运行名>/` 下写文件；运行名已存在时拒绝启动。
- **协议参数不可调。** 门槛、网格、划分、提示词都写死在代码里；命令行只有路径与批量参数。
- **工作区干净。** 第一条命令之后用 `git status --short` 确认没有本地修改。正式运行要求与预审运行是同一份代码（代码指纹相同），中间只允许有只改文档的提交。

## 二、需要在厂内已有的东西

| 名称 | 位置（按此前的回执） |
| --- | --- |
| FlashRAG 数据目录（含 `fever/`） | 清点时 `--root` 用的那个目录 |
| 语料准备产物 | `$WIKI_RSI_ROOT/answer-prior-prepare/` |
| 已存语料向量 | `/root/develop/workspace/answer-prior-index`（其中 `e5/` 下的分片和清单，不会重新编码） |
| wiki-18 语料 | `$DRZERO_DIR/corpus/wiki-18.jsonl` |
| 主臂核验器 | Qwen3-4B |
| 副臂核验器兼判官 | `/root/develop/workspace/models/Qwen3-32B`（每个副本两卡，共两个副本） |
| 检索编码器 | e5-base-v2（与已存向量同一份） |

Python 环境与首个实验相同（`AP_PYTHON`），需要 vLLM。

## 三、预审运行

在 Work3 仓库根目录：

```bash
git fetch origin refs/heads/main && git merge --ff-only FETCH_HEAD
git rev-parse HEAD
git status --short          # 应无输出

export AP_PYTHON=/path/to/amp-env/bin/python
export WIKI_RSI_ROOT="$PWD/outputs/wiki_rsi"
FR=/path/to/FlashRAG_datasets        # 清点时 --root 用的目录
COMMON=(--data-root "$FR" --corpus "$DRZERO_DIR/corpus/wiki-18.jsonl"
        --verifier /path/to/models/Qwen3-4B --judge /root/develop/workspace/models/Qwen3-32B
        --e5 /path/to/models/e5-base-v2 --index-root /root/develop/workspace/answer-prior-index)

# 0. 单元测试（CPU，约半分钟）：三条都应全部 OK，依次是 26 项、24 项、18 项
$AP_PYTHON -m unittest discover -s tests -p "test_claim_cert_b1.py"
$AP_PYTHON -m unittest discover -s tests -p "test_claim_cert_b1_inventory.py"
$AP_PYTHON -m unittest discover -s tests -p "test_claim_cert.py"

# 1. 预审运行（四卡，15–20 分钟，暂停保活）：最后一行应含 "verdict": "PASS"
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/run_claim_cert_b1.sh pilot --id claim-cert-b1-pilot1 "${COMMON[@]}"
```

### 这一步做什么

1. **核对输入。** 数据与清点回执逐项核对；语料与准备产物一致；三个模型逐文件算散列；已存向量的清单与 e5 模型一致。
2. **检索。** 查询是论断原文，四卡在已存向量上精确取前 20 段。
3. **主臂核验。** Qwen3-4B 每卡一个副本，每条论断 8 个提示：闭卷是非 c0；带前 1、3、5、10、20 段的是非 c1–c20；带前 1、3 段的三选一 n1、n3。
4. **副臂核验。** Qwen3-32B 两个副本、每个两卡，同样 8 个提示。
5. **技术验收**（下表），并把正式运行的分析代码在预审池上用 3 次划分跑一遍，只看能否跑通，结果丢弃。
6. **导出盲审样本。** 按「数据集标签 × 判官结论」分四格，共 120 条；每条只有论断原文和检索排名前 5 段的标题与正文前 600 字符，不含标签、得分、格子。
7. **打包。** 三个文本包，各段只含 ASCII 字符。

**看板**「最近一次实验」显示七个阶段的进度、已用时间和预计剩余时间；预审运行期间不显示任何读数。

**批量设置**按上限：

| 参数 | 默认值 |
| --- | --- |
| `--gpu-memory` | 0.92 |
| `--max-num-seqs` | 1024 |
| `--max-batched-tokens` | 131072 |
| `--chunk`（每次调用的论断数，乘 8 个提示） | 1024 |
| `--judge-tp`（Qwen3-32B 每个副本的卡数） | 2 |

E5 检索每块 4,096 条查询 × 2,097,152 段。

### 验收

最后一行是一条 JSON：`verdict`、`checks`（八项）、三个文本包的路径、字节数与 SHA-256、用时。八项全部为真才是 `PASS`，退出码 0：

| 检查名 | 含义 |
| --- | --- |
| `data_matches_inventory` | 数据与清点回执逐项相符 |
| `search_filled` | 每条论断都检索满 20 段 |
| `primary_parsed` | 主臂 6 个是非提示的解析率都不低于 0.95 |
| `judge_parsed` | 副臂 6 个是非提示的解析率都不低于 0.95 |
| `primary_auc` | 主臂读前 20 段时能区分真假论断（协议写定的下限） |
| `analysis_dry_run` | 正式运行的分析代码在预审池上跑通 |
| `audit_exported` | 盲审样本导出完成（某格不足时全取，不算失败） |
| `bundles_within_limit` | 三个文本包各不超过 400,000 字节 |

其他结果：

- **`FAIL`（退出码 1）**：原样回报最后一行，并指出哪几项为假，附 `worker-*.log` 的最后 100 行。**这时不要回传三个文本包。**
- **`INCOMPLETE`（退出码 3）**：运行中途停下。回报最后一行、`incomplete.json` 全文和 `worker-*.log` 的最后 100 行。若最后一行写着 "data differ from the frozen inventory"，再附 `claim-cert-b1-pilot1/data_check.json`。
- 排查后重跑请换新运行名（`claim-cert-b1-pilot2`），不改任何参数。

### 回传

运行目录是 `$WIKI_RSI_ROOT/claim-cert-b1-pilot1/`。

1. `git rev-parse HEAD` 的输出与第 0 步三条单测的输出。
2. 预审运行的终端输出（至少最后一行）。
3. 三个文本包全文，**分三次粘贴，按下面的顺序**：
   - `audit/audit_samples_1.txt`（条目 1–60，约 200–250 KB）；
   - `audit/audit_samples_2.txt`（条目 61–120，约 200–250 KB）；
   - `return_bundle.txt`（诊断包，几十 KB，最后贴）。

**回执正文只写技术验收是否通过，不要摘录诊断包里的任何数字，也不要概括盲审样本的内容。** 诊断包里的盲审对照表要等家服盲标冻结之后才打开。

**留在厂内：** `claims.jsonl`（逐条得分，不含论断文字）、`search.npz`、`primary-*.jsonl`、`secondary-*.jsonl`、`queries.json`。

## 四、常见问题

| 现象 | 处理 |
| --- | --- |
| 核验阶段显存不足（OOM） | 依次试 `--max-batched-tokens 65536`，再试 `--gpu-memory 0.88`；换新运行名重跑 |
| 副臂阶段报张量并行或 NCCL 端口错误 | 回传 `worker-secondary-*.log` 最后 100 行；可临时改用 `--judge-tp 4`（单副本四卡），换新运行名重跑。正式运行时用同样的值 |
| 报 "does not match the stored-index manifest" | `--e5` 或 `--index-root` 与方案 A 用的不是同一份；改回原路径。程序不会重新编码 |
| 报 "--corpus differs from the prepared corpus" | `--corpus` 要用方案 A 准备语料时的同一个文件 |
| 报 "data differ from the frozen inventory" | `--data-root` 指错了目录，或 `fever/` 下的文件有变动；回传 `data_check.json` |
| 不要做的事 | 不要改门槛、划分次数和提示词；不要跳过预审运行直接跑正式运行 |

## 五、正式运行（本次要做的）

**预审记录 `research/protocols/claim_cert_b1_preaudit.json` 已入库（2026-12-02，判定为通过），可以执行。** 拉取之后只多了文档与这份记录，代码与预审运行时相同（代码指纹不变）。

在 Work3 仓库根目录：

```bash
git fetch origin refs/heads/main && git merge --ff-only FETCH_HEAD
git rev-parse HEAD          # 应为家服交付的提交号
git status --short          # 应无输出
sha256sum research/protocols/claim_cert_b1_preaudit.json
# 应为 f7c43d85a478b9690ca69754a6634504818fad60ccc46341d1b49986edef6e3a

# 环境变量与 COMMON 与第三节相同，路径填预审运行时用的那几个。
# WIKI_RSI_ROOT 必须与预审运行时是同一个目录：入口要从那里读 claim-cert-b1-pilot1 的汇总。
export AP_PYTHON=/path/to/amp-env/bin/python
export WIKI_RSI_ROOT="$PWD/outputs/wiki_rsi"
FR=/path/to/FlashRAG_datasets        # 清点时 --root 用的目录
COMMON=(--data-root "$FR" --corpus "$DRZERO_DIR/corpus/wiki-18.jsonl"
        --verifier /path/to/models/Qwen3-4B --judge /root/develop/workspace/models/Qwen3-32B
        --e5 /path/to/models/e5-base-v2 --index-root /root/develop/workspace/answer-prior-index)
ls "$WIKI_RSI_ROOT/claim-cert-b1-pilot1/pilot_summary.json"   # 应存在

# 0. 单元测试（CPU，约半分钟）：三条都应全部 OK，依次是 26 项、24 项、18 项
$AP_PYTHON -m unittest discover -s tests -p "test_claim_cert_b1.py"
$AP_PYTHON -m unittest discover -s tests -p "test_claim_cert_b1_inventory.py"
$AP_PYTHON -m unittest discover -s tests -p "test_claim_cert.py"

# 1. 正式运行（四卡，30–45 分钟，暂停保活）：最后一行是一条含 "verdict" 的 JSON
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/run_claim_cert_b1.sh run --id claim-cert-b1-run1 \
  --pilot-run claim-cert-b1-pilot1 "${COMMON[@]}"
```

预审运行若当时用过 `--judge-tp 4` 或调小过批量，正式运行用同样的值；否则用默认值。

- **启动前的核对。** 预审运行须为 `PASS`；代码指纹须与预审运行相同；预审记录须为「通过」，并指向 `claim-cert-b1-pilot1` 与同一份代码。任何一项不满足，入口打印一行 `"verdict": "REFUSED"` 并以退出码 2 退出，不建运行目录、不占显卡。启动后还会核对三个模型的散列与语料指纹是否与预审运行相同，不同即判 INCOMPLETE。
- **预期输出。** 最后一行是一条 JSON：`verdict`（`GO`、`NO-GO`、`NO-GO_NEAR`、`UNTESTABLE_NO_HEADROOM`、`UNTESTABLE_UNCERTIFIABLE`、`UNTESTABLE_LABELS` 或 `INCOMPLETE` 之一）、`validity`（七项）、文本包的路径、字节数与 SHA-256、用时。前六种都是研究判定，退出码 0；`INCOMPLETE` 表示有效性不满足，退出码 1。
- **启动即被拒绝时**（最后一行为 `"verdict": "REFUSED"`）：原样回报这一行。最常见的原因是 `WIKI_RSI_ROOT` 与预审运行时不同（找不到 `claim-cert-b1-pilot1` 的汇总），或 HEAD 不是家服交付的提交。
- **回传：** `git rev-parse HEAD`；三条单测的输出；终端输出；`claim-cert-b1-run1/return_bundle.txt` 全文（约 40 KB，含汇总 JSON 与 `inputs.json`）。粘贴通道单块的实测上限约 95 KB（预审运行时实测），这个文本包一块就能贴完；万一超过，按行边界切块、按顺序粘贴。判定的解读以家服按协议出具的为准，回执正文照实写最后一行即可，不必概括包里的数字。
- **留在厂内：** `claims.jsonl` 等逐条文件，供协议第十二节的次要读数补算。
- **中断时：** 回报最后一行、`incomplete.json` 与 `worker-*.log` 最后 100 行，换新运行名（`claim-cert-b1-run2`）按同样参数重跑。协议规定每个测试台只算一次正式运行，技术原因的重跑不受此限。
