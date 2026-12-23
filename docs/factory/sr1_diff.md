# 厂内运行：Search-R1 本地差异只读导出（`sr1_diff`）

DGR 第一批（协议 [`DGR-P1-v1.2`](../../research/protocols/dgr_p1_v1_2.md)）的训练与评测都在 Search-R1 自带的 verl 0.1 里进程内挂钩。家服参照的是上游提交 `598e61bd`；厂内仓库 `/root/develop/workspace/Search-R1-main` 的提交号不同（`da4ad7cb`），有 1 个已改动的受控文件，保活训练则从 `/root/sr1_overlay` 运行。协议第十一节要求实现前取回这两处差异，确认它们不改动协议引用的官方默认值。本步只做这件事。

- **只用 CPU，不联网，不占显卡。保活训练照常，不用停。**
- **只读。** 不启动、不停止任何进程，不改动两处目录里的任何文件。
- **一条命令完成导出、自动验收和打包。** 预计几分钟。只需回传文本包和终端输出。
- **代码指纹** `2dbc605eb5371ae60823edaf438bd2361cf1cee8d8cc245433f1b39c66592411`（入口脚本、`sr1_diff.py`、`sr1_reference.json`、`dgr_train.py`、`asset_formats.py`、`asset_inventory.py`、`rspo_bundle.py`、`wiki_rsi_progress.py` 逐个算 SHA-256 后合成），回传包包头的 `fingerprint` 应与它相同。2026-12-22 已回传的那次用的是上一版 `dgr_train.py`，指纹为 `e7fa9b3e74b4bf7dfde7e632fed10ec1a98d252327d1a8f4237599e0fbf235ca`；导出逻辑没有变，不用重跑。

## 冻结条件

- **只用 CPU。** 入口以 `nice -n 10` 运行，设 `CUDA_VISIBLE_DEVICES=""`，不导入 torch。
- **git 只读。** 所有 git 命令都带 `--no-optional-locks`（不写索引），只用 `rev-parse`、`log`、`status`、`diff`、`ls-tree`、`show`、`cat-file`。
- **敏感文件只列名字、不读内容。** 文件名像 `.env`、`*token*`（独立词）、`*secret*`、`*credential*`、`*passw*`、`*.pem`、`*.key`、`id_rsa*`、`.netrc` 等的一律记为 `skipped_sensitive`。
- **脱敏。** 写出的所有文本先脱敏再写：键名像 api_key、access_key、secret、password、token、credential 的赋值右侧整行替换为 `<redacted>`；形如 `sk-…`、`hf_…`、`ghp_…`、`github_pat_…`、`AKIA…`、JWT 的值与 URL 里的用户名密码同样替换。非 ASCII 字符以反斜杠转义写出。
- **不跟随目录链接**，只记链接目标。跳过 `.git`、`__pycache__`、`data`、`outputs`、`checkpoints`、`verl_checkpoints`、`wandb`、`models` 等大目录，只记名字。
- **体量上限。** 单个文本文件超过 256 KiB 不收内容；差异合计 600 KiB、新增文件内容合计 400 KiB，超出的列入 `truncated`；超过 64 MiB 的文件只比大小。
- **写出范围。** 只在 `$WIKI_RSI_ROOT/sr1-diff/` 下写下表的文件与 `return_bundle*.txt`；重跑覆盖。目录里若有本工具不会写的文件，入口拒绝运行（退出码 2）。

## 执行

在 Work3 仓库根目录：

```bash
git fetch origin refs/heads/main && git merge --ff-only FETCH_HEAD
git rev-parse HEAD                       # 应等于交付的提交号

export SR1_DIFF_PYTHON=python3            # 只用标准库，3.9 及以上即可
export WIKI_RSI_ROOT="$PWD/outputs/wiki_rsi"

# 0. 单元测试（CPU，几秒）：应为 OK，共 10 项
"$SR1_DIFF_PYTHON" -m unittest discover -s tests -p 'test_sr1_diff.py'

# 1. 自测（CPU，几秒）：最后一行应含 "selftest": "PASS"
bash scripts/run_sr1_diff.sh selftest

# 2. 导出、验收并打包（CPU）：最后一行应含 "verdict": "PASS"
bash scripts/run_sr1_diff.sh run
```

默认路径是 `--repo /root/develop/workspace/Search-R1-main` 与 `--overlay /root/sr1_overlay`；不同时在第 2 步后面加这两个参数。

### 导出的内容

| 文件 | 内容 |
| --- | --- |
| `sr1_diff.json` | 摘要：仓库提交号、最近 20 条提交、`git status`、受控改动文件清单与差异统计、上游参照提交是否在历史里；HEAD 树与工作区相对上游参照提交的改动、缺失、新增文件；overlay 各状态的计数、被跳过的目录、overlay 里缺少的关键文件、检索服务端口（`retrieval_server.py` 里的 `port=`）与各启动脚本的 `max_turns`、`retriever.url`、`retriever.topk`、`data.val_batch_size`；代码指纹 |
| `repo_tracked.diff` | 仓库受控文件相对其 HEAD 的完整差异（脱敏） |
| `repo_vs_upstream.json` | HEAD 树相对上游参照提交的分类，以及与上游不同的关键文件（`main_ppo.py`、`ray_trainer.py`、`core_algos.py`、`ppo_trainer.yaml`、`fsdp_workers.py`、`dp_actor.py`、`vllm_rollout.py`、`rl_dataset.py`、`qa_em.py`、`generation.py`、`retrieval_server.py` 与官方训练评测脚本等 22 个）在 HEAD 的全文（脱敏） |
| `overlay_listing.json` | overlay 每个条目：路径、类型、大小、git blob 号、链接目标、与仓库同名文件相比的状态（`same`、`differs`、`overlay_only`、`skipped_sensitive` 等） |
| `overlay.diff` | overlay 里与仓库不同的文本文件的统一差异（仓库在前，overlay 在后，脱敏） |
| `overlay_added.json` | 只在 overlay 里有的文本文件全文（脱敏） |

### 自动验收

| 检查名 | 含义 |
| --- | --- |
| `no_errors` | 仓库与 overlay 两部分都没有抛出异常 |
| `bundle_parts_within_limit` | 文本包每一块都不超过 90,000 字节 |

差异多少不参与验收：有差异不是失败，照样回传。

### 预期输出

第 2 步终端只有一行 JSON，数值以实际为准：

```text
{"verdict": "PASS", "checks": {"no_errors": true, "bundle_parts_within_limit": true}, "repo_head": "<提交号>", "tracked_changed": ["<受控改动文件>"], "upstream_head_modified": <个数>, "overlay_counts": {"same": <个数>, "differs": <个数>, "overlay_only": <个数>}, "bundle": ["<WIKI_RSI_ROOT>/sr1-diff/return_bundle.txt"], "seconds": <秒数>}
```

## 验收

| 情况 | 处理 |
| --- | --- |
| `verdict` 为 `PASS`，退出码 0 | 按下节回传 |
| `verdict` 为 `FAIL`，退出码 1 | 文本包照样写出，包头标为 `FAIL`；`sr1_diff.json` 的 `errors` 里有出错部分与调用栈。原样回传 |
| 退出码 2 | `--out` 指向文件或装着别的东西的目录，换一个空目录 |
| 单测或自测不是 OK、PASS | 停下，回传完整输出与 `git rev-parse HEAD` |

## 回传

- `outputs/wiki_rsi/sr1-diff/` 下全部 `return_bundle*.txt` 的全文，分块时每块都要，从第一行到最后一行整份粘贴。
- 第 0、1、2 步的终端输出，以及 `git rev-parse HEAD`。

## 用途与之后

家服据此确认三件事，再放行 DGR 的占卡运行（[dgr_g0.md](dgr_g0.md)）：受控改动与 overlay 是否改了协议引用的官方默认值（学习率调度、GRPO 优势、判分、交互合同、检查点格式）；进程内启动器挂钩的接口在厂内版本里是否原样存在；DGR 用仓库还是 overlay 运行、检索服务的地址。若差异影响协议引用的默认值，协议须换版本号重新冻结后再跑。

## 未验证

- 本工具在家服只在合成的仓库与 overlay 上自测过，未在厂内目录上运行过。
- 上游参照指纹表 `work3/sr1_reference.json` 取自公开的上游提交 `598e61bd`；厂内仓库的历史里是否包含它未知，导出里的 `reference_commit_in_history` 会给出。
