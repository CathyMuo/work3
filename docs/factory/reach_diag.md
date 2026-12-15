# 厂内运行指南：`reach_diag_v1`（所及范围学习：HQR 与 EGR 的诊断与探针）

协议：[research/protocols/reach_diag_v1.md](../../research/protocols/reach_diag_v1.md)。入口：`scripts/run_reach_diag.sh`。

> **本次交付**
> - 代码提交 `4f5e3b95111507fd2ecce1ebdc3c1448e5d64954`；本指南所在的提交只在它之上加了这份指南。
> - 代码指纹 `56460b30bd8e3b6572aea660cf48bb44bc3e6d79f951abd8ec1cc0da728b42a7`，即 preflight 与每次运行最后一行里的 `code_fingerprint`，必须与此相同。
> - 运行名：诊断 `reach-diag-run2`，探针 `reach-probe-run2`（`chain` 按诊断名自动取）。都是第一次使用，已授权，preflight 通过后直接执行。
> - **已知问题（已修复）**：代码 `2f08d7b`（指纹 `02a88c7e…986ba`）的有效性检查 V4，把以分解形式（NFD）存放重音的标题判成提示不完整，`reach-diag-run1` 因此判 `INVALID`，没有写出任何门槛读数。修复版本就是上面的代码提交与指纹：比较前两侧都做 NFC（协议第六节 F1），模型输入不变。`reach-diag-run1` 的目录原样保留，不续跑、不删除；用新名 `reach-diag-run2` 重跑。
> - 不需要新装任何包（LoRA 用 torch 自行实现，不用 `peft`），不联网。

退出码：
- 0：研究判定（`REACH_GO`、`HQR_GO`、`EGR_GO`、`REACH_STOP`），或诊断的结论 `REACH_STAGE1_PASS`，或描述性运行跑完；
- 1：`INVALID`、`INVALID_PROBE`（实现有问题，不是读数）；
- 2：启动前拒绝（什么都不写）；
- 3：阶段中途停止（`INCOMPLETE`，有部分回传包，可 `resume`）；
- 4：`INFEASIBLE`、`INFEASIBLE_PROBE`（输入、软件或资源不满足）；`chain` 里诊断的冒烟失败时也是 4。

运行崩溃（退出码 ≥ 70）时，入口会自动续跑，最多 3 次（`chain` 是重跑同一条 `chain` 命令，它会接着已有的运行往下跑）。

## 一、冻结条件

- 协议随代码推送公开 `main` 时冻结。厂内只拉公开仓库，不在厂内改代码。发现缺陷就停下回报，由我们修好、推送后再拉。
- 每个运行名只能用一次。研究判定（`REACH_STOP`、`HQR_GO`、`EGR_GO`、`REACH_GO`）一旦写出，`reach_diag_v1` 不再以任何运行名重跑；诊断写出 `REACH_STAGE1_PASS` 之后也不再重跑诊断。程序会拒绝这些启动。
- 技术中断用 `resume --id <运行名>` 续跑。`INFEASIBLE*`、`INVALID*` 不是读数：修好之后换运行名重跑（例如 `reach-diag-run2`、`reach-probe-run2`；探针可以在同一个诊断运行上重跑）。

## 二、需要在厂内已有的东西

- 与 `sel-diag-run4` 相同的模型、检索与数据路径：`--searchr1-ckpt`、`--e5`、`--data-root`、`--corpus`、`--index-root`。
- `--data-root` 下五个 FlashRAG 文件：`nq/train.jsonl`、`nq/test.jsonl`、`hotpotqa/train.jsonl`、`hotpotqa/dev.jsonl`、`2wikimultihopqa/dev.jsonl`。前四个的散列须等于冻结值，第五个只记录。
- 运行根目录（`WIKI_RSI_ROOT`）所在磁盘可用空间 ≥ 60 GB（探针最多同时存四个合并后的模型，各约 6 GB，评测完即删）。
- 可选（只作描述性运行，见第六节）：`<data-root>/musique/train.jsonl`；未训练的 Qwen2.5-3B-Instruct 与 Qwen3-4B 检查点。没有就跳过，不要为它们下载。

## 三、第一条命令（只用 CPU，保活运行时也可执行）

```
git fetch origin refs/heads/main && git merge --ff-only FETCH_HEAD
git rev-parse HEAD                 # 应等于本指南所在的提交（代码提交 4f5e3b9 加本指南）
export MV_PYTHON=<推理环境的 python>
export WIKI_RSI_ROOT="$PWD/outputs/wiki_rsi"
"$MV_PYTHON" -m unittest discover -s tests -p 'test_reach_*.py'
bash scripts/run_reach_diag.sh selftest --out /tmp/reach-selftest
bash scripts/run_reach_diag.sh preflight --searchr1-ckpt <与 sel-diag-run4 相同> --e5 <同上> \
  --data-root <同上> --corpus <同上> --index-root <同上> \
  --out /tmp/reach-preflight.json
```

可选：preflight 另收 `--desc-policy base3b=<Qwen2.5-3B-Instruct 检查点>`、`--desc-policy q4b=<Qwen3-4B 检查点>`（可重复）与 `--alt-train <MuSiQue 训练文件>`，只报告这些可选项在不在，不影响 `ok`。

**验收**
- 单测全部 `OK`（89 条）。
- selftest 最后一行 `"selftest": "PASS"`，58 个场景。
- preflight 最后一行 `"ok": true`，`code_fingerprint` 等于文首的代码指纹。其中：
  - `settings`：`gpu_memory` 0.92、`max_num_seqs` 1024、`max_batched_tokens` 131072、`search_doc_block` 131072、`search_query_block` 1024、`search_only_doc_block` 2097152、`search_only_query_block` 4096（协议第五节 O1、O2）；
  - `sets.files`：五个数据文件的散列与行数；
  - `sets.old_sets`：六组旧题集的重建散列，`same` 全为 `true`；
  - `sets.sets`：四个新题集的题数为 `d1` 2,000、`d3` 4,000、`d2` 20,000、`p` 4,000；每个题集另有 `golden_not_nfc`（金标别名不是 NFC 形式的题数，只报告，协议第五节 O9）；
  - `inputs`：检查点目录大小与存储精度（`checkpoint_dtype`）；
  - `software`：torch、transformers、vllm、safetensors、numpy 的版本；
  - `disk.ok` 为 `true`；`gpus` 只报告不判定。
- 把 preflight 的 `--out` 文件一并回传。`"ok": false` 时不要往下跑，只回传 preflight 文件。

## 四、正式运行（先暂停保活训练与常驻检索服务）

1. 暂停保活训练，停掉常驻检索服务。确认四张卡每张已用显存 ≤ 1,024 MiB、没有计算进程（`nvidia-smi`）。
2. 一条命令跑完诊断与探针：

```
bash scripts/run_reach_diag.sh chain --id reach-diag-run2 <与 preflight 相同的路径参数>
```

`chain` 的行为：
- 先跑诊断 `reach-diag-run2`。结论为 `REACH_STOP` 时到此为止。
- 结论为 `REACH_STAGE1_PASS`、且诊断里的冒烟（`smoke.json` 的 `ok`）成功时，接着跑探针 `reach-probe-run2`，只为存活的方向取数据、训练与评测。
- 诊断里的冒烟失败时，诊断的结论照常写出，`chain` 不启动探针，退出码 4。回传后等我们修好再单独跑探针。
- 同一条 `chain` 命令再执行一次，会续跑没跑完的运行，已写出判定的不再重跑。

也可以分两步跑：

```
bash scripts/run_reach_diag.sh diag --id reach-diag-run2 <路径参数>
bash scripts/run_reach_diag.sh probe --id reach-probe-run2 --diag-run reach-diag-run2 <路径参数>
```

3. 跑完看最后一行的 `verdict`（`chain` 的最后一行列出每个运行的判定），回传（第七节），再恢复检索服务与保活训练。

**资源参数**（协议第五节 O1、O2；缺省即满载，不用另加）：
- 生成引擎 `--gpu-memory 0.92`、`--max-num-seqs 1024`、`--max-batched-tokens 131072`；
- 与生成同卡的检索 `--search-query-block 1024`、`--search-doc-block 131072`；
- 不载生成引擎的检索（`R_VERIFY`、`P_VERIFY` 与 V1）`--search-only-query-block 4096`、`--search-only-doc-block 2097152`。

续跑时只有这七个可以改，例如 `resume --id <运行名> --gpu-memory 0.88`，每次覆盖记在运行目录的 `resume_overrides.jsonl`。代码一变 `resume` 就拒绝（`CODE_CHANGED`）。

以前 0.72 显存不足，是因为检索进程把用过的显存留在缓存里不还，生成引擎要扩激活时没有空间。现在每次检索后都会交还；检索自己遇到显存不足时会自动减半分块重做，记在 `throughput.json` 的 `oom_fallbacks`，不会因此停下。

**核实满载**（协议第五节 O7、O9）：
- 运行时另开一个终端看（只读，不影响运行）：
  ```
  nvidia-smi --query-gpu=index,utilization.gpu,power.draw,power.limit,memory.used,memory.total --format=csv -l 5
  ```
- 程序自己也在每个显卡阶段每秒采样一次，原始数据在运行目录的 `logs/gpu-*.csv`，汇总在回传包的 `gpu_usage.json`：每个阶段每张卡的平均与中位利用率、利用率 ≥ 90% 的时间占比、平均与最大功率、功率上限、最大显存。`throughput.json` 记每个阶段花在生成与检索上的时间、每秒生成的 token 数、检索所占比例，以及工作进程从启动到就绪的用时（`startup_s_mean`、`startup_s_max`）、检索里编码查询、主机拷贝、上传显卡各自的用时（`search_encode_s`、`search_stage_s`、`search_upload_s`），以及每次生成调用的记录（`gen_log`）与填充率（`gen_fill`）。
- 怎么读（估计，以实测为准）：生成为主的阶段（`R_SAMPLE`、`R_CONT`、`P_SAMPLE`、`P_CONT`、`P_EVAL`）每张卡的已用显存约 75,000–79,000 MiB，四张卡都有活；`P_TRAIN` 四张卡各训一个臂（两个方向都存活时第二波只用两张卡，约 5–10 分钟）；检索为主的阶段（`R_VERIFY`、`P_VERIFY`）利用率与功率偏低是预期的，时间主要花在把索引从内存搬上显卡。
- 若生成阶段某张卡长时间闲着、或四张卡里只有一两张有活，把那一段的 `nvidia-smi` 输出截下来随回传一起发回。
- 第一次诊断的实测：生成阶段每张卡的平均利用率 11–23%，平均功率 150–220 W。诊断每个阶段只有几分钟的活，工作进程启动约占一半，检索与生成又是交替进行的，所以平均值低是已知的，不用处理。照常回传 `gpu_usage.json` 与 `throughput.json`，我们据此决定探针前要不要再改。

## 五、预期完成数与用时（估计；没有墙钟上限，超出估计不要停）

**诊断 `reach-diag-run2`**（合计约 15–20 分钟；第一次运行实测 12.5 分钟）

| 阶段 | 内容 | 预期完成数 | 用时（估计） |
| --- | --- | --- | --- |
| `R_INPUTS` | 核对输入；重建旧题集；抽 D1、D3、D2、P | 5 个数据文件、6 组旧题集散列、4 个新题集 | 约 1 分钟，只用 CPU |
| `R_SMOKE` | 训练一侧的冒烟：LoRA 2 步、合并、存盘、加载、贪心 8 条 | 1 个冒烟模型（用完即删） | 约 4 分钟，一张卡 |
| `R_SAMPLE` | D1 采样 | 10,000 条轨迹（定数） | 约 4 分钟 |
| `R_VERIFY` | V1 的 200 条查询各搜两次；D1 缺证据样本建候选并核验 | 缺证据样本约 2,000–3,500 条；查询约 4–10 万条 | 约 2 分钟 |
| `R_CONT` | 重标与安慰剂续写各 2 条；带提示的一轮 2 条 | 约 3,000–8,000 次生成 | 约 3 分钟 |
| `R_READ` | 有效性、门槛、状态、样例 | — | 约 1 分钟 |

**探针 `reach-probe-run2`**（两个方向都存活时合计约 3.5–5.5 小时）

| 阶段 | 内容 | 预期完成数 | 用时（估计） |
| --- | --- | --- | --- |
| `P_INPUTS` | 核对诊断运行的产物散列、文本规则文件、软件与磁盘 | — | 约 1 分钟 |
| `P_SMOKE` | 同 `R_SMOKE`；失败即 `INFEASIBLE_PROBE` | 1 个冒烟模型 | 约 5 分钟 |
| `P_SAMPLE` | D2、D3 采样 | 100,000 + 20,000 = 120,000 条轨迹（定数） | 约 75–100 分钟 |
| `P_VERIFY` | D2、D3 缺证据样本建候选并核验 | 缺证据样本约 3–4 万条；查询约 50–120 万条 | 约 15–60 分钟 |
| `P_CONT` | D2 上的重标续写、带提示与不门控提示的一轮 | 约 6–15 万次生成 | 约 20–35 分钟 |
| `P_BUILD` | 组装各臂训练集 | 每臂至多 4,000 条目标样例；保持样例 4,000 条 | 约 2 分钟，只用 CPU |
| `P_TRAIN` | 各臂 LoRA 600 步、合并、自检，四卡并行 | 6 个臂：`RET`、`HQR`、`PLA`、`HQR1G`、`EGR`、`EGRU` | 约 25–40 分钟 |
| `P_EVAL` | 各模型端到端贪心；D3 状态级续写 | 7 个模型 × 8,000 = 56,000 条贪心轨迹（定数）；状态级约 2–4 万条 | 约 50–75 分钟 |
| `P_READ` | 门槛、状态、判定 | — | 约 2 分钟 |

- 只有一个方向存活时：HQR 一侧训 4 个臂、评 5 个模型；EGR 一侧训 3 个臂、评 4 个模型。某方向的样例不足下限（2.12 节）时该方向不训练、不评测。
- 进度：`bash scripts/run_reach_diag.sh status --id <运行名>`（已完成的阶段、各卡进度、挂起警告）；每个阶段的开始与结束也打在终端（标准错误）上。
- 某阶段 12 小时没有新产出时只写 STALL 警告（终端、`logs/stall.log`、`stall.json`），任务照常运行。只有确认真的卡死（日志不动、显卡空转）才手动停，停下记 `INCOMPLETE`，再 `resume`。

## 六、可选的描述性运行（主链之后、恢复服务之前；从不进门槛与判定）

文件或模型不在就跳过（运行会记 `NA` 并以退出码 4 结束，这是预期的）。

```
bash scripts/run_reach_diag.sh describe --id reach-desc-base3b-run1 --label base3b --policy <Qwen2.5-3B-Instruct 检查点> <路径参数>
bash scripts/run_reach_diag.sh describe --id reach-desc-q4b-run1 --label q4b --policy <Qwen3-4B 检查点> <路径参数>
bash scripts/run_reach_diag.sh describe --id reach-desc-musique-run1 --label musique <路径参数>
```

- `q4b` 的对话模板缺省关思考（`{"enable_thinking": false}`），可用 `--chat-kwargs '<JSON>'` 改。
- `musique` 读 `<data-root>/musique/train.jsonl`（或 `--alt-train <文件>`），写出 `alt_testbed_eligible`。
- 每个约 15–25 分钟。

## 七、判定与下一步（协议 2.13 节）

| 判定 | 性质 | 下一步 |
| --- | --- | --- |
| `REACH_STAGE1_PASS` | 诊断的结论（不是最终判定） | `chain` 自动接着跑探针 |
| `REACH_GO` | 研究判定 | 结束，回传 |
| `HQR_GO` | 研究判定 | 结束，回传 |
| `EGR_GO` | 研究判定 | 结束，回传 |
| `REACH_STOP` | 研究判定 | 结束，回传 |
| `INFEASIBLE`、`INFEASIBLE_PROBE` | 技术问题 | 回传 `failures.txt`（在回传包里）与终端最后 50 行；不要换名重跑，等我们回复 |
| `INVALID`、`INVALID_PROBE` | 技术问题（有效性 V1–V6 不过） | 同上 |
| `INCOMPLETE` | 中途停止 | 先 `resume --id <运行名>`；再停就回传 |

判定文件 `verdict.json` 总是同时写出两个方向各自的状态（如 `H_PASS`、`E_FAIL_P3`），供复盘。

## 八、回传

**每个运行都回传**
- 运行目录 `$WIKI_RSI_ROOT/<运行名>/` 里的 `return_bundle*.txt`：纯 ASCII，每片 ≤ 90 KB，每节带 SHA-256。
- 该运行的判定文件 `verdict.json`（也在回传包里）。
- 每一段终端输出的最后 50 行（`chain` 一段、单独跑的每条命令各一段）。
- preflight 的 `--out` 文件。

**拆包核验**

```
bash scripts/run_reach_diag.sh unpack --bundle <运行目录>/return_bundle*.txt --out /tmp/unpacked
```

逐节检查 `sha256_ok`。

**回传包的内容**

| 运行 | 节 |
| --- | --- |
| 诊断 | `inputs.json`（提交号、代码指纹、参数）、`data_inputs.json`（数据文件与检查点的散列、旧题集核对、新题集题数与散列、软件版本）、`smoke.json`、`v1.json`、`validity.json`、`stage1.json`、`examples.jsonl`、`verdict.json`、`timings.json`、`gpu_usage.json`、`throughput.json`，以及（如有）`failures.txt`、`incomplete.json`、`stall.json` |
| 探针 | `inputs.json`、`probe_inputs.json`、`smoke.json`、`sft_counts.json`、`train.json`、`eval.json`、`stage2.json`、`verdict.json`、`timings.json`、`gpu_usage.json`、`throughput.json`，以及（如有）`failures.txt`、`incomplete.json`、`stall.json` |
| 描述性 | 同诊断（没有 `smoke.json`），`stage1.json` 带 `descriptive: true` |

分块文件、轨迹全文、训练集与模型留在厂内，不回传。

**跑完之后**：恢复常驻检索服务，拉起保活训练。

## 九、出问题时与不要做的事

- 退出码 2（拒绝）不会写任何东西。查看 `reason`：
  - `CONCLUDED`：已有研究判定（或诊断已写出结论），本协议不再重跑；
  - `NOT_PASSED`：探针所依据的诊断不是 `REACH_STAGE1_PASS`；
  - `TEXT_RULES_CHANGED`：`work3/reach_text.py` 与诊断运行时的不同，探针不启动；
  - `GPU_BUSY`：显卡没空出来；`DISK_LOW`：磁盘不足 60 GB；
  - `CODE_CHANGED`：代码变了，不能续跑。
- 技术停止的原因码（都不是读数）：
  - `UNIT_MISMATCH`、`ROWS_MISMATCH`、`UNIT_MISSING`、`WORKER_CRASH`：结果缺行或进程退出，运行记 `INCOMPLETE`。出错的分块已被挪开（`*.rejected`），先 `resume`；仍然出现就回传。评测阶段缺行判 `INVALID_PROBE`（V6）。
  - `INPUTS_CHANGED`、`SET_MISMATCH`、`SET_SHORT`、`UPSTREAM_CHANGED`、`MISSING_INPUTS`、`SOFTWARE`、`SMOKE_FAILED`：判 `INFEASIBLE*`，不要续跑，回传。
  - 生成引擎自己显存不足（日志里 `CUDA out of memory` 出在生成时，运行记 `INCOMPLETE`）：`resume --id <运行名> --gpu-memory 0.88` 续跑；再不行用 0.85，并把日志末尾回传。
- 不要做的事：不改代码，不换门槛，不换题集，不改运行名的含义；研究判定写出之后不换名重跑；不为可选项联网下载。
