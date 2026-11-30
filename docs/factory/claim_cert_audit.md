# 厂内运行：补检索发证首个实验的标签盲审导出

> **已完成（2026-11-30，反馈 #67）。** 盲审样本已收到，家服已完成 120 条盲标并冻结。下一步是在 CPU 上算按关系分组的诊断并回传小文件，见 [claim_cert_diag.md](claim_cert_diag.md)。下文要求回传的实体文件不用再单独传，`claims.jsonl` 留在厂内；请保留 `claim-cert-run-j1/` 全部文件。

反馈 #66 的形式判定是 PIVOT。两项读数都取决于一批约 740 条论断：PopQA 标签说它们错，两个判官都说对。要分清是判官误判还是标签漏了正确答案（PopQA 每题只存一个 Wikidata 值），需要看具体论断。

本步只用 CPU，约 1 分钟，不占显卡，保活训练不用停。

## 执行

在 Work3 仓库根目录：

```bash
git fetch origin refs/heads/main && git merge --ff-only FETCH_HEAD
git rev-parse HEAD

export AP_PYTHON=/path/to/amp-env/bin/python
export WIKI_RSI_ROOT="$PWD/outputs/wiki_rsi"

# 0. 单元测试（CPU，十几秒）：应全部 OK（13 项）
$AP_PYTHON -m unittest discover -s tests -p "test_claim_cert.py"

# 1. 导出盲审样本（CPU，约 1 分钟）：应打印 items 120、cells {A:60, B:20, C:20, D:20}、judge_key "judge"
bash scripts/run_claim_cert.sh audit --run claim-cert-run-j1 --corpus "$DRZERO_DIR/corpus/wiki-18.jsonl"
```

**导出内容。** 按事先写定的四个格子，用固定的散列顺序抽样，再打乱顺序。`audit.md` 里只有关系、问题、金标答案、模型答案和前 2 段检索段落，不显示格子、判官结论和标签对错。对应关系存在 `audit_key.jsonl` 里。

## 回传

- `outputs/wiki_rsi/claim-cert-run-j1/audit/audit.md`
- `outputs/wiki_rsi/claim-cert-run-j1/audit/audit_key.jsonl`
- 上一轮运行的实体文件（docx 里只有摘录）：
  - `claim-cert-run-j1/wiki_rsi_claim_cert_summary.json`
  - `claim-cert-run-j1/claims.jsonl`
  - `claim-cert-run-j1/inputs.json`
- 方案 A 的 `answer-prior-run-v1/wiki_rsi_answer_prior_summary.json`
- 第 0、1 步的终端输出与 `git rev-parse HEAD`

`audit.md` 只含 PopQA 问题和 Wikipedia 段落，约 150 KB，可以直接附在回执里。
