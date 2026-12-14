# 厂内运行指南：`sel_diag_v1`（选择差三方向：诊断、主表、训练）

协议：[research/protocols/sel_diag_v1.md](../../research/protocols/sel_diag_v1.md) 加增量 [sel_diag_v1.1](../../research/protocols/sel_diag_v1.1.md) 与 [sel_diag_v1.2](../../research/protocols/sel_diag_v1.2.md)（都只改实现）。入口：`scripts/run_sel_diag.sh`。

> **本次交付（v1.2）**
> - 代码提交 `6f2b476b4ab526d79b36fc2063e85451336c34a3`；本指南所在的提交只在它之上改了这份指南。
> - 代码指纹 `4b19c01dd7a5bbbe1ed98c41c86ad48437dff4bb8c5d698209a832e5679b092c`，即 preflight 输出里的 `code_fingerprint`，必须与此相同。
>
> **v1.2 改了什么**：外部复审找出一批实现与协议原文不一致的缺陷，v1.2 把它们修好，门槛、题集、种子与决策表一字不改。逐条见 [v1.2 第二节](../../research/protocols/sel_diag_v1.2.md)。要点如下：
> - 结果缺行即停，只出 `INCOMPLETE`；
> - J4 与 RGV 只读智能体实际看到的文本；
> - 未触发的题上，RGV、CONF 等于 MAJ@8；
> - 主表与训练核对数据文件和上游运行的散列；
> - SA 训练版在完整 MT 上评测；
> - 强制轮只在 `</answer>` 停；
> - 诊断判 `CHS_GO_NOMECH` 之后，训练也要 `--approve-nomech`；
> - 训练日志补写奖励与长度。
>
> **诊断运行名 `sel-diag-run4`：已授权，直接执行，不需要再核实或等待。**
> - 研究负责人已决定：按 v1.2 重跑 `sel-diag-run4`。`sel-diag-run1`、`run2`、`run3` 的任何判定（包括 run3 的 `SEL_STOP`）**都不沿用、不作为依据**。
> - `run1`–`run3` 目录原样保留，不要续跑，也不要删除。
> - 直接按第三、四节执行：预检（preflight）已通过，接着跑 `diag --id sel-diag-run4`。不得以 run3 的判定为由停止或改为等待。
> - 完成后：回传 `sel-diag-run4` 的判定文件与终端最后 50 行，然后拉起保活训练。

> **v1.1（仍然有效）**：
> - 检索全部改为成批，打分改用 transformers；
> - `resume` 可以覆盖资源参数；
> - **不设任何墙钟上限**：阶段跑多久都不会被截断。12 小时没有新产出时只写 STALL 警告，见第七节。

退出码：
- 0：研究判定；
- 1：有效性或可行性不满足（仍是读数）；
- 2：启动前拒绝；
- 3：阶段中途停止（有部分回传包）；
- 4：输入缺失或校验不符。

运行崩溃（退出码 ≥ 70）时，入口会自动 `resume`，最多 3 次。

## 一、冻结条件

- 本协议随代码推送公开 `main` 时冻结。厂内只拉公开仓库，不在厂内改代码。发现缺陷就停下回报，由我们修好、推送后再拉。
- 每个运行名只能用一次：判定写盘后不得换名重跑；技术中断用 `resume`。
- 运行名固定如下：
  - 诊断：`sel-diag-run4`（v1.2；`run1`–`run3` 保留不动，先核实 `run2`、`run3`，见文首）；
  - 主表：`sel-chs-main-run1`、`sel-sa-main-run1`、`sel-egs-main-run1`，只跑被选中的那一个；
  - 训练：`sel-chs-train-run1` 或 `sel-sa-train-run1`。

## 二、需要在厂内已有的东西

1. 甲的两个 G0 运行目录 `jia-g0-run1b` 与 `jia-g0-v2-run1`，原样保留，含 `g0/e0.jsonl`、`g0/t0.jsonl`、`g0/g0a/chunk-*.jsonl`、`g0/summary.json`。缺省在运行根目录下找；不在那里就用 `--jia-runs <目录>` 指过去。
2. 与 `jia-g0-run1b` 相同的模型、检索与数据路径：
   - `--searchr1-ckpt`、`--e5`、`--data-root`、`--corpus`、`--index-root`。
   - `--data-root` 下除了 `nq`、`hotpotqa`，主表还要五个 FlashRAG 评测文件：`triviaqa/test.jsonl`、`popqa/test.jsonl`、`2wikimultihopqa/dev.jsonl`、`musique/dev.jsonl`、`bamboogle/test.jsonl`。
3. 训练阶段（只在判定选中 CHS 或 SA、且主表通过后才需要）：与甲 G1 相同的 `--searchr1-repo`、`--searchr1-python`、`--searchr1-train`、`--retriever-index`、`--retriever-corpus`，以及可选的 `--retriever-python`。
4. 可选的描述性读数，从不进门槛：
   - `--backbone2 <检查点>`：第二骨干，例如 Search-R1 7B；
   - `--ext-judge <模型>`：外部大模型裁决参照，只在主表里用。

## 三、第一条命令（只用 CPU，保活运行时也可执行）

```
git fetch origin refs/heads/main && git merge --ff-only FETCH_HEAD
git rev-parse HEAD                 # 应等于本指南所在的提交（代码提交 6f2b476b4ab526d79b36fc2063e85451336c34a3 加本指南）
export MV_PYTHON=<推理环境的 python>
export WIKI_RSI_ROOT="$PWD/outputs/wiki_rsi"
"$MV_PYTHON" -m unittest discover -s tests -p 'test_sel_*.py'
bash scripts/run_sel_diag.sh selftest --out /tmp/sel-selftest
bash scripts/run_sel_diag.sh preflight --searchr1-ckpt <与 jia-g0-run1b 相同> --e5 <同上> \
  --data-root <同上> --corpus <同上> --index-root <同上> \
  --searchr1-repo <与甲 G1 相同> --searchr1-python <同上> --searchr1-train <同上> \
  --retriever-index <同上> --retriever-corpus <同上> \
  --out /tmp/sel-preflight.json
```

**验收**
- 单测全部 `OK`。
- selftest 最后一行 `"selftest": "PASS"`，34 个场景。
- preflight 最后一行 `"ok": true`，`code_fingerprint` 等于文首的代码指纹。其中：
  - `jia_runs` 为两次运行的重算核对，v1、v2 的 `pass@64`、`maj@64` 应与各自的 `summary.json` 一致；
  - `evaluation_files` 列出七个评测文件的散列与行数；
  - `trainer` 给出训练器清点（`chs_ready` 为真表示 CHS 训练所需的键都在）；
  - `gpus` 只报告不判定。
- 把 preflight 的 `--out` 文件一并回传。`"ok": false` 时先不要跑下面的命令，回传 preflight 文件即可。

## 四、正式运行：诊断 `diag`（先暂停保活训练与常驻检索服务）

1. 暂停保活训练，停掉常驻检索服务（它每卡约占 10 GB）。确认四张卡每张已用显存 ≤ 1,024 MiB、没有计算进程。
2. 执行：

```
bash scripts/run_sel_diag.sh diag --id sel-diag-run4 <与 preflight 相同的路径参数>
```

3. 跑完（估计 1.5–2.5 小时四卡；没有上限，超出估计也不要停）看最后一行的 `verdict`，再恢复检索服务与保活训练。

**决策表**（协议 2.10 节）

| 判定 | 下一步 |
| --- | --- |
| `CHS_GO` | 跑方向二主表 |
| `SA_GO` | 跑方向三主表 |
| `EGS_GO` | 跑方向一主表 |
| `CHS_GO_NOMECH` | 先停，回传，等研究负责人确认后才带 `--approve-nomech` 跑方向二主表（v1.2 起训练也要带） |
| `SEL_STOP`、`UNTESTABLE_NO_HEADROOM` | 结束，回传 |
| `INFEASIBLE_DIAG` | 技术问题；回传 `failures.txt` 与终端最后 50 行 |
| `UNTESTABLE_DIAG` | 技术问题；回传 `failures.txt` 与终端最后 50 行 |

也可以用一条命令无人值守地按判定往下走：

```
bash scripts/run_sel_diag.sh chain --id-prefix sel <路径参数>
```

`chain` 的行为：
- 依次跑诊断、被选中方向的主表，再在主表通过时跑训练版。
- 任何一个门槛不过就停，只写判定。
- 遇 `CHS_GO_NOMECH` 在诊断后停。
- `--stop-after diag` 或 `--stop-after main` 可提前停。
- 诊断的运行名缺省为 `<前缀>-diag-run4`，可用 `--diag-id` 指定。
- 跑训练要连续数天，`chain` 期间保活训练须一直暂停。

## 五、按判定推进

**主表**（以 CHS 为例；SA、EGS 把 `chs` 换成 `sa`、`egs`）：

```
bash scripts/run_sel_diag.sh main --id sel-chs-main-run1 --diag-run sel-diag-run4 <路径参数>
```

- 估计 2–3 小时四卡；EGS 再加 1–2 小时。
- 判定 `<方向>_MAIN_PASS` 才能开训练；`_MAIN_FAIL` 或 `UNTESTABLE_MAIN` 就结束，回传。

**训练版**（只对 CHS 与 SA）：

```
bash scripts/run_sel_diag.sh train --id sel-chs-train-run1 --main-run sel-chs-main-run1 <路径参数，含训练路径>
```

- CHS：6 次训练（2 臂 × 3 种子 × 150 步）加评测，估计 30–50 小时四卡。
- SA：7 次训练加评测，估计 30–55 小时。
- 训练前有清点与两步冒烟，不过即 `INFEASIBLE_TRAIN`，不会开长训练。冒烟还要求每步日志带有限的平均奖励与回复长度（v1.2）。
- 诊断判 `CHS_GO_NOMECH`、经研究负责人确认后跑的方向二，训练也要带 `--approve-nomech`（v1.2，协议 2.10 第 5 行），否则启动前拒绝。
- 训练开始时会重读九个数据文件，核对主表与诊断的产物散列；任何一个对不上即 `INFEASIBLE_TRAIN`（v1.2）。
- 中断后用 `resume --id <运行名>`，会从最近的检查点接着训。

**续跑时可以改的只有资源参数**（v1.1）：`resume --id <运行名> --gpu-memory 0.55`（以及 `--max-num-seqs`、`--max-batched-tokens`、`--search-doc-block`、`--search-query-block`）。每次覆盖记在运行目录的 `resume_overrides.jsonl`。路径、协议值都不能改：`resume` 只接受 `--id` 与这五个资源参数，其他参数一律报参数错误退出（退出码 2）。代码一变 `resume` 就会拒绝（`CODE_CHANGED`）。

## 六、预期完成数（估计，实数写在各阶段的回传里）

**`diag`**
- T0″ 1,000 题 × 8 条 = 8,000 条轨迹；判定集贪心 4,000 条；闭卷贪心 4,000 条。
- 重放约 9 万次检索（`run1` 实测 90,008 行；重放核对 100 条查询）。
- 实测：D_SAMPLE 约 13 分钟，D_REPLAY 约 9 分钟。
- 判定集上每个裁决臂约 2,000–2,600 道触发题；EGS 约 4 万次打分。

**主表**
- MT 约 16,700 题 × 16 条，约 27 万条轨迹。
- 重放约 17 万次检索；各臂约 5–6 万次生成。

**CHS 训练**
- TQ 48,000 题 × 8 条，38.4 万条轨迹。
- 需要至少 19,456 个片段，不够即 `INFEASIBLE_TRAIN`。

## 七、验收与回传

**每次运行都回传**
- 运行目录里的 `return_bundle*.txt`：纯 ASCII，每片 ≤ 90 KB，每节带 SHA-256。
- 终端最后 50 行。

**拆包核验**

```
bash scripts/run_sel_diag.sh unpack --bundle <运行目录>/return_bundle*.txt --out /tmp/unpacked
```

逐节检查 `sha256_ok`。

**回传包的内容**

| 运行 | 内容 |
| --- | --- |
| 诊断 | `diag_summary.json`（J1–J5、有效性、G1–G3 与判定；v1.2 加 `decomposition`、`forced_turns`）、`diag_inputs.json`、`lambda.json`、`replay_check.json`、`diag_examples.jsonl` |
| 主表 | `main_summary.json`（全部臂 × 七集与门槛 M；v1.2 加每集每臂成本 `costs`、增益分解 `decomposition`、强制轮统计 `forced_turns`）、`main_inputs.json` |
| 训练 | `train_inputs.json`（含 parquet 散列）、`trainer_inventory.json`、`labels_counts.json`（SA）、`smoke.json`、每次训练的记录（含覆盖项）与曲线、`train_log_tail.txt`（各训练日志末 200 行）、`eval_summary.json`（门槛 T 与判定） |

块文件、`pools.jsonl` 与检查点留在厂内，不回传。

**没有墙钟上限，挂起只报告**（v1.1）
- 任何阶段都不会因为跑得久而被截断、判失败或跳过。估计的时长只供排期参考，超出估计也不要停。
- 某阶段 12 小时没有新产出时，会写 STALL 警告，任务照常运行，结果不变。
  - 新产出指分块、状态文件、训练日志或检查点有变化。
  - 警告写在三处：终端（标准错误）、运行目录的 `logs/stall.log`、`stall.json`。之后每再过 12 小时写一次；有了新产出，记一次 `RESUMED`。
  - `status --id <运行名>` 也会显示 `stall`。回传包里带 `stall.json`（如果有）。
- 看到 STALL 时：
  1. 先看 `logs/worker-*.log`（训练看 `logs/<标签>.log`）与 `nvidia-smi`。
  2. 只有确认真的卡死（日志不动、显卡空转）才手动停（Ctrl-C 或 `kill` 主进程）。手动停下的运行记 `INCOMPLETE`。
  3. 再用 `resume --id <运行名>` 从已完成的分块续跑。
- 判定之前所有分块都必须齐全且校验通过；缺块只会出 `INCOMPLETE`，不会出判定。

## 八、出问题时

- 退出码 2（拒绝）不会写任何东西。查看 `reason`：
  - `NOT_SELECTED`：诊断没有选中该方向；
  - `MAIN_NOT_PASSED`：主表没过；
  - `GPU_BUSY`：显卡没空出来；
  - `CODE_CHANGED`：代码变了，换运行名；
  - `NOMECH_NOT_APPROVED`：诊断判 `CHS_GO_NOMECH`，未带 `--approve-nomech`（v1.2 起训练也需要）。
- v1.2 新增的技术停止原因（都不是读数）：
  - `UNIT_MISMATCH`、`ROWS_MISMATCH`、`SCORES_MISSING`：结果缺行或不完整，运行记 `INCOMPLETE`。出错的分块已被挪开（`*.rejected`），先 `resume`；仍然出现就回传。
  - `INPUTS_CHANGED`、`MT_INPUTS_CHANGED`、`UPSTREAM_CHANGED`：数据文件或上游运行的产物被改过，判 `INFEASIBLE_*`。不要续跑，回传。
- 退出码 3 或 4：回传 `failures.txt`（在回传包里）与终端最后 50 行。不要改代码，不要换门槛，不要换题。
