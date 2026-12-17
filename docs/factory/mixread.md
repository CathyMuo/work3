# 厂内运行指南：`mixread_v2`（隔离目标的混合证据读者训练）

协议：[research/protocols/mixread_v2.md](../../research/protocols/mixread_v2.md)（在 [mixread_v1.md](../../research/protocols/mixread_v1.md) 的基础上只改资源读数的用法）。入口：`scripts/run_mixread.sh`（模块 `work3.mix_run`）。

> - 代码提交 `8772482`，代码指纹 `07416aea16c387ae4efb988918a7f288ec843f54730312181bfd5872c34eb859`（49 个文件，`preflight` 与每次运行都会写出）。
> - 协议随本指南所在的提交推送公开 `main` 时冻结。以公开 `main` 上的版本为准。
> - **显卡利用率、已用显存、功率与吞吐都只报告，不是停止条件。** 它们写进 `gpu_usage.json`、`throughput.json` 与回传，不阻止进入下一阶段，也不产生任何判定。停不停只看研究判定（第七节）。
> - 与 v1 的差别：F2、F3 只报告；`FULL_LOAD_FAIL` 只剩「F1 找不到任何能运行的配置」一种情形（每个 k 下每个候选都显存不足）；选 k 的规则、试点的进程数、题集、各臂、损失、门槛与判定表都不变。
> - `mixread-run1` 是 v1 的运行（`FULL_LOAD_FAIL`，在 `cap` 停下）。它的结果保留，**运行目录不要清理**：v2 从 `mixread-run2` 起，沿用它的 `prep`。
> - 单测与 selftest 只在没有 GPU 的机器上跑过（见第三节的条数）。厂内实际跑过的只有 v1 的 `prep` 与 `cap`；`score`、`pilot`、`main` 用到 GPU 的部分都还没有在厂内运行过。
> - 不需要新装任何包：LoRA 用 torch 自行实现，不用 `peft`；全程不起外部推理引擎；不联网。

**退出码**
- 0：研究判定（`MIX_MAIN`、`MIX_MINOR`、`MIX_NARROW`、`MIX_STOP`、`MIX_PILOT_STOP`）或前提判定 `MIX_UNTESTABLE`；单阶段子命令按要求停在该阶段之后时也是 0。
- 1：`INVALID`（实现有问题，不是读数）。
- 2：启动前拒绝，什么都不写（看得到的显卡不足四张、磁盘可用空间不足 40 GB、运行名不合规、代码改过之后续跑等）。显卡被保活训练占着不会拒绝，见第四节第 1 步。
- 3：阶段中途停止（`INCOMPLETE`）。失败和没跑完的作业会从头重跑，已完成的作业不重跑。
- 4：`INFEASIBLE`（输入、软件或资源不满足）。
- 5：`FULL_LOAD_FAIL`（v2 中只表示 `cap` 的 F1 找不到任何能运行的配置；利用率、显存、功率的读数不会导致它）。
- 6：等待答复（主试预计超过 96 小时，见第四节第 3 步）。

退出码为 3 或运行崩溃（≥ 70）时，入口会把同一条命令再执行一次，最多 3 次。对已存在的运行，再执行就是用记录下来的参数续跑。

## 一、冻结条件

- 协议随代码推送公开 `main` 时冻结。厂内只拉公开仓库，不在厂内改代码。发现缺陷就停下回报，由我们修好、推送后再拉。
- 运行名只能是 `mixread-run1`、`mixread-run2`、`mixread-run3`，按顺序用。`mixread-run1` 已由 v1 用过；v2 先用 `mixread-run2`。只有前一个运行以技术判定（`INFEASIBLE`、`INVALID`、`FULL_LOAD_FAIL`）结束，才能开下一个。
- 研究判定或 `MIX_UNTESTABLE` 一旦写出，`mixread_v2` 不再以任何运行名重跑，程序会拒绝启动。
- 续跑时程序会核对代码指纹。代码改过之后不能续跑旧运行，只能换下一个运行名。
- 评测集只开一次：主试的 27 个训练作业全部完成并通过 V6 之后，才对 TH、TW、TT、NQR、PFALL 作答。

## 二、需要在厂内已有的东西

- `--model`：Qwen2.5-3B-Instruct 检查点（未训练的原版）。
- `--e5`、`--corpus`、`--index-root`：与 `reach-diag-run2` 相同的检索资源（wiki-18，e5-base-v2，已存的分片索引）。
- `--data-root` 下六个 FlashRAG 文件：`nq/train.jsonl`、`nq/test.jsonl`、`hotpotqa/train.jsonl`、`hotpotqa/dev.jsonl`、`2wikimultihopqa/dev.jsonl`、`triviaqa/test.jsonl`。前五个的散列须等于冻结值，第六个只记录。
- 推理环境里 `torch`、`transformers`、`safetensors`、`numpy` 可导入。
- 四张显卡。运行根目录（`WIKI_RSI_ROOT`）所在磁盘可用空间 ≥ 40 GB。36 个 LoRA 文件各约 0.24 GB，合计约 9 GB；另有检索缓存、提示缓存与日志。
- `$WIKI_RSI_ROOT/mixread-run1/` 保持 v1 跑完时的样子（`prep` 的产物要被沿用，程序会逐个核对它们的散列）。

缺任何一项都不要自行下载，回报缺的是什么，由我们带入。

## 三、第一条命令（只用 CPU，保活运行时也可执行）

```
git fetch origin refs/heads/main && git merge --ff-only FETCH_HEAD
git rev-parse HEAD                 # 应等于本指南所在的提交（代码提交 8772482 加本指南）
export MV_PYTHON=<推理环境的 python>
export WIKI_RSI_ROOT="$PWD/outputs/wiki_rsi"
"$MV_PYTHON" -m unittest discover -s tests -p 'test_mix_*.py'
bash scripts/run_mixread.sh selftest --out /tmp/mixread-selftest.json
bash scripts/run_mixread.sh preflight --model <Qwen2.5-3B-Instruct 检查点> --e5 <与 reach-diag-run2 相同> \
  --data-root <同上> --corpus <同上> --index-root <同上> \
  --out /tmp/mixread-preflight.json
```

**验收**
- 单测全部 `OK`，共 71 条。
- selftest 最后一行 `"pass": true`，`"passed": 53, "total": 53`。它用假的数据、模型与显卡把整条链跑 10 组场景：主判定、`MIX_STOP` 与 `MIX_NARROW`、三条前提、`INVALID`、试点停止线、资源读数只报告（预演与试点利用率 50% 照常跑完；F1 无可用配置判 `FULL_LOAD_FAIL` 后新运行沿用 `prep`；主试 V6 不过判 `INVALID` 后新运行沿用 `prep`、`score`、`pilot`）、失败续跑、各种拒绝、超过 96 小时的等待、显卡被占时的等待与试点自己的进程数。另有一项比对近邻搜索的 numpy 版与纯 Python 版（没有 numpy 时跳过）。
- preflight 最后一行 `"ok": true`，`protocol` 为 `mixread_v2`，`code_fingerprint` 等于文首的代码指纹。其中：
  - `inputs`：检查点文件的散列与存储精度；`tokenizer.special_tokens` 里 `<|im_start|>`、`<|im_end|>` 各编码为单个 token；`tokenizer.chat_template.same` 只记录；
  - `sets.files`：六个数据文件的散列与行数；
  - `sets.old_sets`：八组旧题集（E0、T0、E0′、T0′、T0″、S1、D1、P）的重建散列，`same` 全为 `true`；MT 只记录；
  - `sets.premises`：P1（每集候选题 ≥ 8,000）与 P3（TH ≥ 1,200，TW、TT 各 3,000）的读数；
  - `software`：torch、transformers、safetensors、numpy 的版本；
  - `disk.ok` 为 `true`；`gpus` 只报告（`refusals` 为看得到的显卡不足四张，`busy` 为被占用的卡），不判定。
- 回传 selftest 与 preflight 的 `--out` 文件。`"ok": false` 时不要往下跑。

## 四、正式运行（保活训练按厂内惯例暂停，跑完再恢复）

1. 按厂内惯例暂停保活训练与常驻检索服务。没停也可以先执行下面的命令：每个用显卡的阶段开始前，程序都会检查四张卡。有卡被占用（已用显存 > 1,024 MiB 或有计算进程）就等待，每 30 秒复查一次，并在输出和运行目录的 `gpu_wait.json` 里提示「停掉保活训练」。停掉之后程序自动继续，不用重新执行命令。等待的时长记在 `timings.json`，不计入资源读数。
2. 一条命令跑完全部阶段（沿用 `mixread-run1` 的 `prep`）：

```
bash scripts/run_mixread.sh chain --id mixread-run2 <与 preflight 相同的路径参数> \
  --reuse-run mixread-run1 --reuse prep
```

`chain` 依次做（协议第三节）：
- 输入核对：重建题集，与 `mixread-run1` 的逐项比对；不一致则拒绝沿用，停下回报。
- `prep`：沿用 `mixread-run1` 的产物（核对散列与 V1a、V1b、V3、V4），不重新检索。
- `cap`：容量测定与满载预演（第五节），每次运行都重测。读数只报告；只有 F1 在每个 k 下连一个能运行的候选都没有时才判 `FULL_LOAD_FAIL`。
- `score`：初始模型打分（单独包、混合包各 24,000 条）、DEVN 解码 4,000 条、V5。
- `pilot`：试点，9 个训练作业，然后在 DEVN 与 PDIAG 上评测，读三条停止线。触发即判 `MIX_PILOT_STOP`，到此为止；不触发就自动接着跑主试，不用等答复。试点的资源读数只报告。
- `main`：主试，27 个训练作业，全部通过 V6 后，27 个模型与初始模型在七个集上评测。
- `read`：自助法、门槛、归因检验，写出判定（只用 CPU）。

3. `cap` 跑完后，程序按实测吞吐写出试点与主试的预计墙钟（`capacity.json` 的 `estimate_hours`）。**主试预计超过 96 小时时，程序停下，退出码 6，写出 `wait.json`。** 请回传 `capacity.json`（回传包里有）并等答复。答复可以继续时执行：

```
bash scripts/run_mixread.sh resume --id mixread-run2 --accept-long-main
```

4. 跑完看最后一行的 `verdict`，回传（第八节），再按厂内惯例恢复检索服务与保活训练。

- 同一条 `chain` 命令再执行一次，就会续跑：已完成的阶段与作业不重跑，中断或失败的作业从头重跑。
- 也可以单独执行 `prep`、`cap`、`score`、`pilot`、`main`、`read`，含义是跑到该阶段为止（前面没跑的阶段会先跑）。
- 运行中看进度（只读）：`bash scripts/run_mixread.sh status --id mixread-run2`。各训练作业每 10 次更新写一次 `pilot/jobs/<作业>/progress.json` 或 `main/jobs/<作业>/progress.json`。

## 五、满载方案（协议 2.9、2.13 节）

目标是让四张卡始终满负荷工作：用有效吞吐（每秒非补齐 token 数）衡量，不靠空占显存或无关负载做出好看的读数。**资源读数只报告，不是停止条件。**

**每卡多个独立进程**
- 每张卡开 k 个作业槽，一个槽同一时刻运行一个独立的操作系统进程。训练的 k 与评测、打分的 k 分别由 `cap` 实测取定（1、2、3、4 都测）。所以 `nvidia-smi` 里每张卡可能有不止一个本程序的进程，这是正常的。实测单进程吞吐最高时，每张卡就只有一个进程，显存占用也就不高，这同样是正常的。
- 试点只有 9 个训练作业，它的训练 k 不超过 2（⌊9 / 4⌋），这样开头没有空槽；主试 27 个作业，用 `cap` 取定的训练 k。
- 各进程互相隔离：
  - 每个进程只看得到分给它的那张卡（`CUDA_VISIBLE_DEVICES`）；
  - 显存上限按进程设定，为总量的 0.92 / k（`torch.cuda.set_per_process_memory_fraction`），同卡合计 0.92；
  - 每个进程各自加载底座，各自持有 LoRA 参数与 AdamW 状态，不共享参数、优化器状态与随机数发生器；
  - 初值、数据顺序与评测输入只由臂、种子与协议的键决定，与卡号、槽号、同卡还有哪些作业、启动先后都无关；
  - 一个进程失败不影响同卡其他进程。阶段结束后整段停在 `INCOMPLETE`，续跑时只重跑失败与没跑完的作业。
- 同一张卡同一时刻只跑同一类作业：都是训练，或都是评测与打分。

**排队与分卡**
- 作业按预计 token 数从大到小排队，空出的槽取队首。槽按卡交错排列，先占满每张卡的第一个槽，再占第二个。
- 评测作业按 token 量切块，每槽约 3 块。这样队尾都是小作业，各卡收尾的时刻接近。切块只影响排队，读数时各块按原顺序拼回。

**容量测定（F1）与满载预演**
- 训练：每个进程每次前向的 token 上限（补齐后）候选为 8K、12K、16K、20K、24K、28K、32K、40K、48K、56K、64K、80K、96K（K = 1,024），从小到大测，溢出（进程报显存不足）后在相邻两档之间按 2K 细测。评测与打分：每批 token 上限候选为 128K、256K、512K、768K、1M、1.5M、2M。四张卡、全部 k 个进程同时测，每个候选测完各进程汇合一次再测下一个。
- 取法只看吞吐：训练先取 k，在最高吞吐不低于各 k 最高值 98% 的 k 里取最小的；再在该 k 下、不低于它最高吞吐 95% 的候选里取上限最大的。候选只因显存不足而排除，不设显存占用线。试点的 k 与之不同时，试点的上限按同样的办法在试点的 k 下取。评测与打分取每卡吞吐最高的（k，上限）。
- 满载预演：用取定的配置，四张卡同时连续训练 600 秒，再连续解码 360 秒。试点的 k 与主试不同时，另以试点的配置连续训练 600 秒。去掉前 60 秒后的读数，是对应阶段 F2 的参照。
- 全部候选的读数都写进 `capacity.json`，包括没有取用的 k。MPS 是否在运行只记录，本协议不要求启用。

**读数（F2、F3，只报告）**
- F2 稳态，每段每卡报告：利用率均值（参考线 90%）；训练段已用显存中位数占总量的比例（参考线 0.85）；平均功率与预演稳态功率之比（参考线 90%）；吞吐与四卡均值之比（参考线 85%）、与容量测定吞吐之比（参考线 90%）。每条是否达到参考线记在 `checks` 与 `lines_met` 里。窗口从首个忙碌采样后 60 秒起，至少 180 秒；超过 30 分钟时取中间 80%。
- 欠槽：某张卡的某个槽空出时队列已空，从那一刻起这张卡的采样不进它的 F2 窗口，仍计入 F3，占比按卡写出。每卡一个进程时，这一刻就是这张卡做完最后一个作业的时刻，此后这张卡空闲，只计入 F3。窗口因此不足 180 秒时，改用这一段的全部采样。
- F3 全段：利用率低于 10% 的采样占比，四卡合计（参考线 15%）与各卡（参考线 25%）。持续不足 300 秒的显卡阶段只做 F3。
- `cap` 的 F2、F3 在预演上读（含试点的预演）；试点与主试的读数写进 `pilot.json` 与 `verdict.json` 的 `full_load`。所有阶段的读数都带 `"report_only": true`，**不阻止进入下一阶段，不触发停止，不改变判定。**
- 一个阶段中断后续跑，会分成几次运行，每次分别读 F2、F3。开始时待跑作业数不少于槽数的那几次汇总为该阶段的 `lines_met`；续跑时只剩少量作业、填不满槽的那几次单列。容量测定与预演中断后整轮重做。
- 功率不设线。各卡的平均功率和它占功率上限的比例如实回传，高低都不影响往下跑。
- 运行时可以另开一个终端看（只读，不影响运行）：

```
nvidia-smi --query-gpu=index,utilization.gpu,power.draw,power.limit,memory.used,memory.total --format=csv -l 5
```

- 不要为了让读数好看而空占显存或另跑别的负载，也不要手工增减进程。运行期间不要重新拉起保活训练。读数不理想也不要中止运行，照常回传即可。

## 六、预期完成数与用时（估计；没有墙钟上限，超出估计不要停）

| 阶段 | 预期完成数 | 用时（估计） |
| --- | --- | --- |
| 输入核对与 `prep` | 沿用 `mixread-run1`：每集 DEVN 2,000、U 6,000；题对 ≥ 4,000 对；TH 1,200–1,500、TW 3,000、TT 3,000（v1 实测 TH 1,500、TW 3,000、TT 3,000） | 数分钟（只核对，不重新检索） |
| `cap` | k = 1–4 各一次测定：训练 13 个候选加细测、评测 7 个候选（溢出后不再测更大的）；预演训练 600 秒、解码 360 秒（试点的 k 不同时再加训练 600 秒） | 约 2 小时（v1 实测 2 小时 05 分） |
| `score` | 打分 48,000 条，解码 4,000 条，V5 200 题 | 5–10 分钟 |
| `pilot` | 9 个作业，共 1,313 次更新、152,032 条训练序列；评测输出 90,000 条 | 四卡 1–4 小时（按 v1 的容量测定估约 1.2 小时） |
| `main` | 27 个作业，共 23,625 次更新、2,736,000 条训练序列；评测输出每个模型约 27,110 条，共 28 个模型 | 四卡 12–60 小时（按 v1 的容量测定估约 16.5 小时） |
| `read` | 1 份判定（自助法 22 组比较，每组 10,000 次） | 数分钟，只用 CPU |

U 中没有训练目标串的题不进训练（计数写进 `prep/data-*.json`），所以实际训练序列数可能略少于表中数字。`cap` 每次重测，试点与主试的实际估计以本次 `capacity.json` 的 `estimate_hours` 为准。

## 七、判定与下一步（协议 2.16 节；只有这些判定会让运行停下）

| 判定 | 含义 | 厂内要做的 |
| --- | --- | --- |
| `MIX_MAIN`、`MIX_MINOR`、`MIX_NARROW`、`MIX_STOP` | 主试跑完的研究判定 | 回传，恢复服务 |
| `MIX_PILOT_STOP` | 试点触发停止线，不开主试 | 回传，恢复服务 |
| `MIX_UNTESTABLE` | 题数或题对数不够（写出逐项淘汰计数） | 回传，恢复服务 |
| `FULL_LOAD_FAIL` | F1 找不到任何能运行的配置（每个候选都显存不足） | 回传，等我们改工程、推送后再拉 |
| `INVALID`、`INFEASIBLE` | 实现或环境问题 | 回传，等我们修 |
| 等待（退出码 6） | 主试预计超过 96 小时 | 回传，等答复 |

利用率、显存、功率与吞吐的读数不在这张表里：不论高低，运行都照常往下走。

技术判定之后，下一个运行名要沿用哪些已完成且有效的阶段，由我们在答复里写明。命令形态如下（`--reuse` 取 `prep`、`score`、`pilot`、`train` 的子集）：

```
bash scripts/run_mixread.sh chain --id mixread-run3 <路径参数> --reuse-run mixread-run2 --reuse prep,score,pilot
```

- `cap` 总是重测，评测输出从不沿用。
- `pilot` 只沿用读出 `PILOT_CONTINUE` 的试点。
- `train` 只沿用通过 V6 的主试训练作业。

## 八、回传（协议第四节）

- 运行目录 `$WIKI_RSI_ROOT/mixread-run2/` 里的 `return_bundle*.txt`：纯 ASCII，每片 ≤ 90,000 字节，每节带 SHA-256。其中有 `inputs.json`、`sets.json`、`pairs_summary.json`、`capacity.json`、`gpu_usage.json`、`throughput.json`、`targets_summary.json`、`validity.json`、`pilot.json`、`main.json`、`attribution.json`、`main_bits.json`、`train_summary.json`、`verdict.json`、`timings.json`、`examples.jsonl`。出了哪个文件就带哪个；`INVALID` 时不带任何门槛读数。
- `gpu_usage.json` 里有各阶段的 `nvidia-smi` 汇总，以及各段各卡的利用率、已用显存中位数、功率及其占上限的比例、吞吐与参照之比和各条是否达到参考线（`"report_only": true`）。`throughput.json` 是同一份读数按阶段的展开。
- `audit_bundle*.txt`（2 × 100 个题对的抽样清单）单独成包，我们要时再传。
- 逐题的预测留在厂内，回传包只带汇总与对错位图。
- 中途停止时同样回传 `return_bundle*.txt`，里面另有 `incomplete.json`、`failures.txt`、`stall.json`、`gpu_wait.json`（有就带）。
- 同时回传第三节的 selftest 与 preflight 的 `--out` 文件。
- 解包核对（可选）：`bash scripts/run_mixread.sh unpack --bundle <运行目录>/return_bundle*.txt --out /tmp/unpacked`。

**跑完之后**：按厂内惯例恢复常驻检索服务与保活训练。**主试的 LoRA 文件与运行目录（含 `mixread-run1`）先不清理。**

## 九、出问题时与不要做的事

- 不要在厂内改代码、改门槛、换题集、加种子或删训练臂。
- 不要因为超出估计用时或资源读数不理想而中止。
- 不要对同一个运行名重新开始；中断了用 `resume` 或再执行一次 `chain`。
- 主试的 LoRA 文件与运行目录先不清理，等我们复核完再说。
- 显存不足时程序会把那一次前向或那一批的 token 上限减半重试并记录（`train_summary.json` 的 `fallbacks`），不用人工干预。反复出现就回传。
- 某段时间没有新输出时，程序只在 `logs/stall.log` 与 `stall.json` 里报告，不会自行停止任何进程。
- 任何没有列在这里的情况：停下，回传 `return_bundle*.txt`，以及运行目录里 `logs/` 下最近的日志末尾 200 行。
