# 厂内运行：HoVer 只读清点与 FEVER 事后诊断（只用 CPU）

> **清点已完成，常量已冻结（修订 4）。下一步是 HoVer 的预审运行，见 [HoVer 预审运行指南](claim_cert_b1_hover.md)；其中的单测项数是新提交上的数，以它为准。**

FEVER 的正式运行 `claim-cert-b1-run1`（反馈 #71）判定为「测不了（深读无余量）」：前提二的理想升级增益主臂 0.0971，门槛 0.10，门槛不放宽。按判定表第 6 行，启用备选测试台 HoVer。规则见[冻结协议](../../research/protocols/claim_cert_b1.md)文末的「正式运行记录」与「修订 3」。

本轮两件事，都只用 CPU：

1. **HoVer 只读清点。** HoVer 的 train、dev 两个文件已收入本仓库 `datasets/hover/`（来源、校验值与 CC BY-SA 4.0 署名见该目录的说明），**拉取公开仓库即得，不用另行下载**。清点入口读这两个文件，报告字段、规模、标签、组（`hpqa_id`）与跳数的计数，并按协议 R1–R7 算出正式集、预审池、储备集的大小与键校验值。这些数回来核对后才冻结成常量；下一轮才是四卡的预审运行。
2. **FEVER 事后诊断。** 读 `claim-cert-b1-run1` 留在厂内的逐条得分，先核对它们确实是那次运行的，再补算并列计数、协议第十二节的 S8 与新写法下的升级开销。**它不出判定，不改 FEVER 的判定，也不是修订复测。**

- 一共两条命令，几分钟，回传两个文本包（约 12 KB 与约 30–50 KB）。
- 不加载模型，不检索，不占显卡。

## 冻结条件

- **只用 CPU。** 不占显卡，保活训练照常，不用停。事后诊断默认用至多 16 个进程。
- **输入只读。** 清点只读 `datasets/hover/`；事后诊断只读 `$WIKI_RSI_ROOT/claim-cert-b1-run1/` 下的 `claims.jsonl`、`run_summary.json`、`inputs.json`。都不改动。
- **写出范围。** 只写两个新目录：`$WIKI_RSI_ROOT/claim-cert-b1-inventory-hover/`（`inventory.json`、`inventory.md`、`return_bundle.txt`）与 `$WIKI_RSI_ROOT/claim-cert-b1-posthoc/`（`posthoc.json`、`return_bundle.txt`）。重跑时覆盖这几个文件。FEVER 那次的 `claim-cert-b1-inventory/`、`claim-cert-b1-pilot1/`、`claim-cert-b1-run1/` 都不碰，请继续保留。
- **FEVER 不重跑。** 本提交改了升级规则的并列定序，代码指纹已变；FEVER 的预审运行与正式运行都不要在新代码上再跑（正式运行入口会拒绝启动）。
- **规则不可调。** 入口没有可调的协议参数。

## 执行

在 Work3 仓库根目录：

```bash
git fetch origin refs/heads/main && git merge --ff-only FETCH_HEAD
git rev-parse HEAD

export AP_PYTHON=/path/to/amp-env/bin/python
export WIKI_RSI_ROOT="$PWD/outputs/wiki_rsi"    # 与 FEVER 正式运行时相同，claim-cert-b1-run1 要在它下面

# 0. HoVer 文件的校验值：应与下面两行逐字相同
#    1f1cd57abd616fa00c70bdc575ce77c16fc6cf1a6cffd5ff87c208030a336bb6  datasets/hover/hover_train_release_v1.1.json
#    67c14858f2d7fcdb96b6fe3d538ffcd6f76e3ba594aa2c0cd4359f601101e89d  datasets/hover/hover_dev_release_v1.1.json
sha256sum datasets/hover/hover_train_release_v1.1.json datasets/hover/hover_dev_release_v1.1.json

# 1. 单元测试（CPU，约一分钟）：依次应为 30、33、18、10 项全部 OK
$AP_PYTHON -m unittest discover -s tests -p "test_claim_cert_b1_inventory.py"
$AP_PYTHON -m unittest discover -s tests -p "test_claim_cert_b1.py"
$AP_PYTHON -m unittest discover -s tests -p "test_claim_cert.py"
$AP_PYTHON -m unittest discover -s tests -p "test_claim_cert_b1_posthoc.py"

# 2. HoVer 清点（CPU，几秒）：最后一行应含 "verdict": "PASS" 与 "resolution": "resolved"
bash scripts/run_claim_cert_b1_inventory.sh --dataset-dir --backup-labels

# 3. FEVER 事后诊断（CPU，几分钟）：最后一行应含 "verdict": "PASS"
bash scripts/run_claim_cert_b1_posthoc.sh --run claim-cert-b1-run1
```

- 第 2 步的 `--dataset-dir` 后面不写路径，就读本仓库的 `datasets/hover/`。厂内若另有同样的两个文件，也可以写 `--dataset-dir <目录>`，目录里只放这两个文件、文件名不改；回传的校验值仍须与第 0 步的两行相同。
- 第 1 步第一组里有一项会核对 `datasets/hover/` 两个文件的校验值与该目录说明里写的相同。

### 第 2 步做什么

- 只列 `datasets/hover/` 里的条目，逐文件报告行数、解析失败数、SHA-256、字段、标签取值计数、`hpqa_id` 组的个数与大小分布、`num_hops` 与标签的交叉计数、每个文件前 3 条样例。
- 按协议 R1–R7（`NOT_SUPPORTED` 记假）算出三个集合的条数与键校验值，并报告划分单位（同一 `hpqa_id` 的论断算一个单位）与各集合之间共有的组数。
- 另查备选测试台的两条：带标签的 train、dev 文件各恰好一个；论断、键、标签字段依次是 `claim`、`uid`、`label`。不满足时 `resolution` 记 `mismatch`，不算验收失败，照样回传。
- 验收四项与 FEVER 那次相同：`root_listed`、`resolve_dataset_found`、`files_parsed`、`bundle_within_limit`。
- **文本包纯 ASCII**：只含 `inventory.json`（非 ASCII 字符一律转义）。给人读的 `inventory.md` 只留在厂内目录，不进包，家服用同一提交的代码从 JSON 生成。

### 第 3 步做什么

1. **先核对，不符即停。** 三个文件都在；`claims.jsonl` 为 10,241 条，真 5,094、假 5,147，键校验值等于修订 1 的正式集键校验值；`inputs.json` 与 `run_summary.json` 指向同一次运行；再用改动前的升级写法重算两臂的汇总，须与 `run_summary.json` 逐项相同。
   - 文件缺失或格式不对：退出码 2，最后一行 `"verdict": "UNUSABLE"` 并写明缺什么，不写任何文件。
   - 条数、键或重算对不上：`verdict` 为 `FAIL`，文本包只含核对结果（与前 20 处差异），不含任何读数。
2. **核对通过后才补算**：并列计数（得分恰为 0、恰为 1、被截断的条数与最大的并列块）；改动前后两种写法下名义与实际的升级比例和开销；S8。新写法下**只报开销与升级比例**，不报保留率与增益。
3. 验收三项：`inputs_ok`、`reproduced`、`bundle_within_limit`，全真为 `PASS`（退出码 0），否则 `FAIL`（退出码 1，文本包照写）。

### 预期输出

```text
{"verdict": "PASS", "checks": {"root_listed": true, "resolve_dataset_found": true, "files_parsed": true, "bundle_within_limit": true}, "resolution": "resolved", "bundle": "<WIKI_RSI_ROOT>/claim-cert-b1-inventory-hover/return_bundle.txt", "bundle_bytes": <约 12000>, "bundle_sha256": "<64 位十六进制>", "seconds": <几秒>}
{"verdict": "PASS", "checks": {"inputs_ok": true, "reproduced": true, "bundle_within_limit": true}, "bundle": "<WIKI_RSI_ROOT>/claim-cert-b1-posthoc/return_bundle.txt", "bundle_bytes": <约 30000 到 50000>, "bundle_sha256": "<64 位十六进制>", "seconds": <一到几分钟>}
```

两个文本包的第一行都是 `# work3 claim-cert diag return bundle v1`，包头的 `verdict` 与终端最后一行一致。

## 验收

| 情况 | 处理 |
| --- | --- |
| 第 0 步校验值与上面两行不同 | 停下，回报 `sha256sum` 的输出与 `git rev-parse HEAD`，不往下跑 |
| 单测有失败 | 停下，回报完整输出 |
| 第 2 步 `PASS` | 按下节回传；`resolution` 是 `mismatch` 也一样回传 |
| 第 2 步 `FAIL`（退出码 1） | 把最后一行和 `checks` 里为 `false` 的项原样回报，文本包照样附上 |
| 第 3 步 `PASS` | 按下节回传 |
| 第 3 步 `FAIL`（退出码 1） | 照样回传文本包与最后一行 |
| 第 3 步退出码 2（`UNUSABLE`） | 回报最后一行原文，以及 `ls -la "$WIKI_RSI_ROOT/claim-cert-b1-run1"` 的输出；这表示逐条得分已不在，事后诊断做不了 |
| 其他报错 | 回报完整报错与 `git rev-parse HEAD` |

## 回传

- `outputs/wiki_rsi/claim-cert-b1-inventory-hover/return_bundle.txt` 与 `outputs/wiki_rsi/claim-cert-b1-posthoc/return_bundle.txt` 的全文，各自整份一块，从第一行到最后一行，不删改、不截断。粘贴造成的换行与首尾空白变化不要紧，家服按规范化校验值核对。
- 第 0 至 3 步的终端输出，以及 `git rev-parse HEAD`。
- 回执正文不摘录、不解读两个包里的数字；事后诊断的数由家服按协议读。

## 之后

- 家服核对清点（与仓库里的文件、与推送前的计数逐项比对），以修订条目把 HoVer 的集合常量冻结，再发布 HoVer 的实验入口与指南。
- 下一轮才是 HoVer 的预审运行（预审池 4,000 条，四卡，运行期间暂停保活，约 15 分钟），之后是标签预审与正式运行（正式集 8,000 条，四卡，约 25 分钟）。现在不用准备。
