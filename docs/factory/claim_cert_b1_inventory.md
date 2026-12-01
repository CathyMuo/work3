# 厂内运行：补检索发证第二个实验的只读数据清点

> **已完成（2026-12-01，反馈 #69）。** 验收四项全过，FEVER 按 R1–R7 落定，结果见[冻结协议](../../research/protocols/claim_cert_b1.md)文末的修订 1。下一步是四卡预审运行，见 [claim_cert_b1.md](claim_cert_b1.md)。请保留 `claim-cert-b1-inventory/` 全部文件。

反馈 #68 的文本包已收到并逐字节还原，揭盲完成：正式 L = 54/59 = 0.915，按事先写定的规则撤回 PIVOT（见[决策日志](../../research/DECISION_LOG.md)）。卖点改在标签可靠的测试台上重测，协议 `claim_cert_b1_v1` 已冻结，见[冻结协议](../../research/protocols/claim_cert_b1.md)。

主测试台是 FEVER，厂内的 FlashRAG 数据目录里已有 `fever`。协议里凡是取决于数据的参数（哪个划分作正式集、预审池从哪里取、要不要下采样）都写成了规则 R1–R7。本步只做一件事：把厂内已有的数据文件读一遍，报告字段、规模、标签分布和几条样例，并按 R1–R7 算出各个集合的大小。

- 只用 CPU，不联网，几秒到一分钟。
- 不需要带入任何新数据。
- 一条命令完成清点、自动验收和打包，只需回传一个几十 KB 的文本包和终端输出。

## 冻结条件

- **只用 CPU。** 不占显卡，保活训练照常，不用停。
- **输入只读。** 读 `--root` 下的数据文件；`claim-cert-run-j1/audit/audit.md` 若还在，也只读。都不改动。
- **写出范围。** 只在 `$WIKI_RSI_ROOT/claim-cert-b1-inventory/` 下写至多四个文件：`inventory.json`、`inventory.md`、`return_bundle.txt`，以及 `audit.md` 还在时的 `audit_items.jsonl`。重跑时覆盖这几个文件，不碰别的文件。
- **规则不可调。** R1–R7 的数字已随本提交冻结，入口没有可调的协议参数。`--datasets`、`--resolve` 只在目录名与预想不同时用。
- **不加载模型，不算任何得分。**

## 执行

在 Work3 仓库根目录：

```bash
git fetch origin refs/heads/main && git merge --ff-only FETCH_HEAD
git rev-parse HEAD

export AP_PYTHON=/path/to/amp-env/bin/python
export WIKI_RSI_ROOT="$PWD/outputs/wiki_rsi"
FR=/path/to/FlashRAG_datasets        # popqa/test.jsonl 所在目录的上一级，路径不同请改

# 0. 单元测试（CPU，十几秒）：两条都应全部 OK，分别是 24 项和 18 项
$AP_PYTHON -m unittest discover -s tests -p "test_claim_cert_b1_inventory.py"
$AP_PYTHON -m unittest discover -s tests -p "test_claim_cert.py"

# 1. 清点、验收并打包（CPU）：最后一行应含 "verdict": "PASS"
bash scripts/run_claim_cert_b1_inventory.sh --root "$FR"
```

### 这一步做什么

1. **列目录。** `$FR` 下每一项的名称、体积、文件数和数据文件名。上一轮的清点写着共 37 个目录，但只列出了 36 个名字。
2. **逐文件清点。** 默认看八个目录：`fever`、`boolq`、`strategyqa`、`triviaqa`、`nq`、`web_questions`、`ambig_qa`、`asqa`。对其中每个 `.jsonl` 或 `.json` 文件报告：
   - 行数、解析失败的行数、文件的 SHA-256；
   - 字段名与各字段的类型；
   - 哪个字段是论断或问题、有多少以问号结尾；
   - 哪个字段是标签、每行几个标签、标签取值的计数；
   - 前 3 行样例，每行最多 400 字符。

   目录不存在只记一笔，不算失败。
3. **按协议取值。** 对 `fever` 应用 R1–R7，报告正式集、预审池、储备集各自的条数、真假条数和键的校验值。只算数，不抽取、不另存任何论断。
4. **逐条校验值。** `claim-cert-run-j1/audit/audit.md` 若还在，给它的 120 个条目各算一个校验值。上一轮从文档还原的副本与厂内原件的规范化校验值没有对上，差 20 字节；有了逐条校验值，就能定位到是哪几条。
5. **自动验收。** 四项全部为真才判 `PASS`：

   | 检查名 | 含义 |
   | --- | --- |
   | `root_listed` | `--root` 下至少有一项 |
   | `resolve_dataset_found` | `fever` 目录存在，且里面有数据文件 |
   | `files_parsed` | 被清点的文件每一行都能解析成 JSON 对象 |
   | `bundle_within_limit` | 文本包不超过 400,000 字节 |

6. **打包。** 把 `inventory.md`、`inventory.json` 和 `audit_items.jsonl`（有的话）打成一个文本包 `return_bundle.txt`。格式与上一轮相同：每段带体积、原文校验值和规范化校验值，原文照写。包里只有目录名与文件名，没有绝对路径。

### 预期输出

终端只有一行 JSON，格式如下（数值以实际为准）：

```text
{"verdict": "PASS", "checks": {"root_listed": true, "resolve_dataset_found": true, "files_parsed": true, "bundle_within_limit": true}, "resolution": "resolved", "bundle": "<WIKI_RSI_ROOT>/claim-cert-b1-inventory/return_bundle.txt", "bundle_bytes": <约 30000 到 80000>, "bundle_sha256": "<64 位十六进制>", "seconds": <几秒>}
```

- 文本包第一行是 `# work3 claim-cert diag return bundle v1`，包头的 `verdict` 与终端这一行一致。
- **`resolution` 不参与验收。** `resolved` 表示 R1–R7 都落到了数上；`mismatch` 表示数据与协议预想的不一样，比如出现了没有登记的标签取值，或者预审池取不满。`mismatch` 不是失败，照样回传，家服据此处理。

## 验收

| 情况 | 处理 |
| --- | --- |
| `verdict` 为 `PASS`，退出码 0 | 按下节回传。`resolution` 是 `mismatch` 也一样回传 |
| `verdict` 为 `FAIL`，退出码 1 | 把最后一行和 `checks` 里为 `false` 的项原样回报。文本包照样写出，包头标为 `FAIL`，请一并附上 |
| 退出码 2 | `--root` 不是一个目录。请核对路径 |
| 其他报错 | 回报完整报错与 `git rev-parse HEAD` |

## 回传

- `outputs/wiki_rsi/claim-cert-b1-inventory/return_bundle.txt` 的全文，一块即可。请从第一行到最后一行整份粘贴，不删改、不截断。粘贴造成的换行、首尾空白变化不要紧，家服按规范化校验值核对。
- 第 0、1 步的终端输出，以及 `git rev-parse HEAD`。

数字都在包里，回执正文不必再摘录。数据文件本身不用回传。

## 目录名与预想不同时

| 情况 | 命令 |
| --- | --- |
| `fever` 的目录叫别的名字 | `bash scripts/run_claim_cert_b1_inventory.sh --root "$FR" --resolve <目录名> --datasets <目录名>,boolq,strategyqa,triviaqa,nq,web_questions,ambig_qa,asqa` |
| 只想清点 `fever` | 加 `--datasets fever` |
| `claim-cert-run-j1` 已经不在 | 不用处理，入口会记一笔并跳过；也可以加 `--audit-run none` |

## 之后

- 清点结果回来后，家服按 R1–R7 落定参数，再发布实验入口与指南。那两步（预审运行、正式运行）才需要四卡并暂停保活，现在不用准备。
- 备选测试台 HoVer 厂内没有，需要带入。来源与校验值核对后随后续指南给出，现在不用下载。
