# 厂内运行：补检索发证首个实验的关系分组诊断与小文件回传

> **已完成（2026-12-01，反馈 #68）。** 文本包已收到并逐字节还原，六段校验全部通过；揭盲后正式 L = 54/59 = 0.915，PIVOT 已撤回。下一步是第二个实验的只读数据清点，见 [claim_cert_b1_inventory.md](claim_cert_b1_inventory.md)。请保留 `claim-cert-run-j1/` 全部文件。

反馈 #67 的盲审样本已收到，家服已完成 120 条盲标，并在看到盲审对照表之前冻结。盲标的 SHA-256、标注口径和揭盲时的档位规则都已写进[冻结协议](../../research/protocols/claim_cert_b0.md)末尾的「揭盲前记录（2026-11-30）」。

判定还差两样：

- 按关系分组的诊断（D1）；
- 盲审对照表 `audit/audit_key.jsonl`。

`claims.jsonl` 有 5.69 MB，回传通道传不了，所以 D1 改在厂内直接算，只回传小结果。一条命令完成诊断、自动验收和打包，厂内只需回传一个约 100 KB 的文本包和终端输出。

## 冻结条件

- **只用 CPU。** 不占显卡，保活训练照常，不用停。
- **算法不变。** D1 的单值、多值关系分组和全部计算与 `458eacd` 相同（2026-11-29 读数前写定），本次只新增运行入口、验收和打包。
- **输入只读。** 读 `claim-cert-run-j1/` 与 `answer-prior-run-v1/` 下已有的文件，不改动它们。
- **写出范围。** 只在 `claim-cert-run-j1/audit/` 下新写三个文件：`diag.json`、`diag.md`、`return_bundle.txt`。重跑时覆盖这三个文件，不碰别的文件。
- **参数。** `--splits 50`，即默认值，不用写。

## 执行

在 Work3 仓库根目录：

```bash
git fetch origin refs/heads/main && git merge --ff-only FETCH_HEAD
git rev-parse HEAD

export AP_PYTHON=/path/to/amp-env/bin/python
export WIKI_RSI_ROOT="$PWD/outputs/wiki_rsi"

# 0. 单元测试（CPU，十几秒）：应全部 OK（18 项）
$AP_PYTHON -m unittest discover -s tests -p "test_claim_cert.py"

# 1. 诊断、验收并打包（CPU，32 核约半分钟，核少按比例变长）：最后一行应含 "verdict": "PASS"
bash scripts/run_claim_cert_diag.sh --run claim-cert-run-j1
```

### 这一步做什么

1. **算 D1。** 读 `claim-cert-run-j1/claims.jsonl`，按事先写定的单值、多值关系分组，重算判官误判率和探索性的认证结果。结果写进 `audit/diag.json` 和 `audit/diag.md`，汇总表同时打印在终端。
2. **自动验收。** 五项全部为真才判 `PASS`：

   | 检查名 | 含义 |
   | --- | --- |
   | `claims_match_summary` | 论断数和正确论断数与这次运行的汇总 JSON 一致 |
   | `judge_errors_match_summary` | 在全体论断上重算的两个判官误判读数，与汇总 JSON 逐项完全相等 |
   | `relations_all_grouped` | 每条论断的关系都在单值组或多值组里，两组条数之和等于全体 |
   | `audit_export_intact` | 盲审导出未变：恰 120 条，编号 1–120，格子 60/20/20/20，判官键与运行一致；`audit.md` 有 120 个条目标题 |
   | `bundle_within_limit` | 文本包不超过 400,000 字节 |

3. **打包。** 把下面这些小文件打成一个文本包 `audit/return_bundle.txt`。每个文件带体积、原文校验值和规范化校验值，原文照写，不压缩、不转码。盲审对照表放在最后一段：
   - `audit/diag.md`、`audit/diag.json`
   - `wiki_rsi_claim_cert_summary.json`、`inputs.json`
   - 方案 A 的 `answer-prior-run-v1/wiki_rsi_answer_prior_summary.json`
   - `audit/audit_key.jsonl`（盲审对照表）
4. **不进包的文件。** `claims.jsonl` 和 `audit/audit.md` 不进包，只在包头记下体积、行数和两种校验值，供家服核对。`claims.jsonl` 另报 gzip 后的体积，只报数，不写文件。

### 预期输出

终端先打印 D1 汇总表，再打印单值组、多值组的探索性认证结果。汇总表分 all、single、multi 三组，每组 `self_judge` 与 `judge` 各一行。

最后一行是一条 JSON，格式如下（数值以实际为准）：

```text
{"verdict": "PASS", "checks": {"claims_match_summary": true, "judge_errors_match_summary": true, "relations_all_grouped": true, "audit_export_intact": true, "bundle_within_limit": true}, "bundle": "<WIKI_RSI_ROOT>/claim-cert-run-j1/audit/return_bundle.txt", "bundle_bytes": <约 100000>, "bundle_sha256": "<64 位十六进制>", "seconds": <约 30>}
```

文本包第一行是 `# work3 claim-cert diag return bundle v1`，包头的 `verdict` 与终端最后一行一致。

## 验收

| 情况 | 处理 |
| --- | --- |
| `verdict` 为 `PASS`，退出码 0 | 按下节回传 |
| `verdict` 为 `FAIL`，退出码 1 | 把最后一行和 `checks` 里为 `false` 的项原样回报，不必继续。文本包照样写出，包头标为 `FAIL`，可以一并附上 |
| 退出码 2 | 缺输入文件。终端会列出缺的是哪个文件，原样回报 |
| 其他报错 | 回报完整报错与 `git rev-parse HEAD` |

## 回传

- `outputs/wiki_rsi/claim-cert-run-j1/audit/return_bundle.txt` 的全文。约 100 KB，一块即可。请从第一行到最后一行整份粘贴，不删改、不截断。粘贴造成的换行、首尾空白变化不要紧，家服按规范化校验值核对。
- 第 0、1 步的终端输出，以及 `git rev-parse HEAD`。
- （可选）下节只读清点的输出。

`claims.jsonl` 请留在厂内，不用回传。`audit.md` 上一轮已回传，不用再传。两者的体积和校验值已写在文本包包头。

## 可选：只读清点

判定结果可能要求换一个标签更可靠的测试台。为了少走一轮，请顺手列一下厂内已有的 FlashRAG 数据集（只读，几秒），把输出一并回传：

```bash
# FR 是 popqa/test.jsonl 所在目录的上一级，路径不同请改
FR=/path/to/FlashRAG_datasets
ls "$FR" && du -sh "$FR"/* 2>/dev/null
```
