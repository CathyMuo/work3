# DGR 第一批甲 · F2 查询塔适配与朴素迁移

**待厂内执行。只跑本页的 QTA-0 与 QTA-naive。** 已有 G0-R、G0-C 和冻结的贪心 sampler。G0-B 降档技术停止，保留全部现场。本轮冻结 INIT，只训练 E5 查询塔，无需 B*、S_scr，不启动 G0-B、F1、QTA-1，也不重跑 G0 或 F3。

## 1. 先拉取

在原仓库根目录、干净的 `main`、同一终端下操作。**首次拉取前有一个兼容例外**。若上次为修复测试导入留下未跟踪的 `tests/__init__.py`，先按下方例外说明核实并移到仓库外备份，再快进。干净工作树的第一条拉取命令为

```bash
git pull --ff-only origin main
```

仅适用于上述例外，以下检查要求唯一改动为该未跟踪普通空文件。确认备份目录在仓库外，看到备份路径、复查工作树干净后才执行上面的拉取命令。已跟踪文件、符号链接、非空文件或其他变化均不得用这段命令处理。检查不符停报。

```bash
(
  set -eu
  test "$(git status --porcelain --untracked-files=all)" = '?? tests/__init__.py'
  test -f tests/__init__.py
  test ! -L tests/__init__.py
  test ! -s tests/__init__.py
  backup="$(mktemp -d "$HOME/work3-tests-backup.XXXXXXXX")"
  case "$backup/" in "$(git rev-parse --show-toplevel)/"*) exit 1 ;; esac
  mv -- tests/__init__.py "$backup/__init__.py"
  printf '%s\n' "$backup/__init__.py"
  git status --short
)
```

拉取后核对版本

```bash
git rev-parse HEAD
git log -1 --format=%H -- scripts/dgr/run_qta.sh work3/dgr_qta.py work3/dgr_qta_gpu.py work3/dgr_qta_run.py tests/test_dgr_qta.py
git status --short
```

HEAD 核对本次交付的发布提交。代码提交应为 `1463b4065878d6c94515da54e056aaa9c9fc305d`，后续指南、看板提交不改变代码。遇到拉取失败、本地改动或版本不符，保留现场并停报。禁止清理或重置工作树。以下沿用[原指南](dgr_g0b_fallback.md)的本地环境，若使用已有环境变量，确认指向原解释器、原输出根和同一套资产。

```bash
export DGR_PYTHON="${DGR_PYTHON:-$HOME/develop/persistent-miniconda3/envs/searchr1/bin/python3}"
export WIKI_RSI_ROOT="${WIKI_RSI_ROOT:-$HOME/develop/workspace/work3/outputs/wiki_rsi}"
BASE="$WIKI_RSI_ROOT/dgr-g0"
OUT="$WIKI_RSI_ROOT/dgr-qta"
df -h "$BASE"
"$DGR_PYTHON" -B -m unittest discover -s tests -p 'test_dgr_*.py' -q
bash scripts/dgr/run_qta.sh --selftest
```

- 预期 346 项 DGR 单测，记录实际跳过数。单测须 OK，离线逻辑自测须 PASS。这两项不启动 GPU。离线验证不能替代厂内的真实塔、真实索引和真实采样检查。
- [DGR-P1-v1.2](../../research/protocols/dgr_p1_v1_2.md) 的 SHA-256 固定为 `2caa2583fadca09b5b4482d05d33a44cbe4da9f47a4b3dc96e014e2a81342b9b`。本入口 27 文件指纹为 `ad3816966a38a98b9438d427b86696ec96c4c78d14922d1f70f78ba34e9c3cee`。原 G0 的 22 文件指纹仍为 `4ce878a475ace504e7dcff8df673fda47cc5aea72882adad26102fc47d2dcf0a`，两者分别核对。
- `$BASE` 只读，保留旧的包、摘要、检查点、日志和题集。独立输出为 `$OUT`。每阶段开工前至少留 40 GB，另保证原检索器、FAISS 索引副本和语料加载的主机内存与本地缓存空间。不要下载、重建索引或借用其他任务目录。
- 复用已审 Search-R1、原 INIT、训练与测试 parquet、原服务的 E5-base-v2、wiki-18 和内积 Flat 索引。原服务应为本机 8000 端口的 `/retrieve`，原参数含 `--faiss_gpu` 和 `--topk 3`。解释器须已有 PyTorch、Transformers、PyArrow、NumPy、vLLM、GPU FAISS 和原检索模块依赖。缺项停报，勿现场安装或改代码。

## 2. 四卡准备与部署核验

先确认四张 H800 由本任务独占。暂停保活训练及自动拉起，**保持原检索服务运行**。若有其他进程占卡，协调排期，不要终止其他任务。原服务只在第 6 节明确的例外中由操作者手动短暂停止。

```bash
bash "$HOME/sr1_overlay/keepalive_up.sh" down
bash "$HOME/sr1_overlay/keepalive_up.sh" status
nvidia-smi
```

仅在检索服务正常、保活已停、四卡除原检索外空闲时运行。每一节均等命令结束，查看终端末行及对应回传包后再继续。**遇 STOP、非零退出、缺包、超时、非有限或前提不成立即停报**，共存显存不足的唯一例外见第 6 节。前提不成立是有效结论，进程可正常退出，不能仅凭退出码串联命令。

```bash
bash scripts/dgr/run_qta.sh --check
```

1. 检查原自检、G0-R 与已选工具、`eval-init-sampler` 的设置和输入文件散列、G0-C 的 U_QTA ≥ 1.0。原上界约 10.64 点，只用于准入。检查 INIT、索引 21,015,324 × 768、语料行数、训练面板和服务合同。计算索引、语料与 E5 散列。原服务的资产路径取自实际进程参数。
2. 用 TRAIN-P 按冻结散列顺序的前 1,000 题原题作查询。前 100 题各取原服务第一篇，另用冻结 E5 从文本复算查询和段落内积，每对绝对误差 ≤ 1e−3。前缀分别为 `query: `、`passage: `，截断 256，按有效词元均值池化再做 L2 归一化。
3. 真正导出未训练查询塔，走与入选塔相同的装载路径。直接实例化已审的 DenseRetriever，不开监听端口。沿用原命令行的 fp16 查询编码、检索批量上限 512、GPU Flat 半精度四卡分片。比较 1,000 条前三名的编号、正文及顺序，直接取 3 与实际取 50 展示 3 两条路径分别核对原服务。任一不符即技术停止，禁止训练、评测或用 TEST-S 调试。
4. 验收 `check.json` 的 `data.deployment`，应有 100 对、1,000 条、`different=0`、`direct_top3=true`，并保存前三名摘要及未训练塔散列。该阶段只有原服务与独立检索端点，无 vLLM 双索引共存要求。

## 3. 生成与构对

```bash
bash scripts/dgr/run_qta.sh --mine
```

- 保持原检索，四卡各一个 INIT 引擎，复用 G0-C 的多轮生成及判分合同。按训练题键去重留首条，散列升序第 2,001 至 32,000 题组成 MINE，摘要前 8 位十六进制整数模 10 为 0 进开发，其余进训练。预期 30,000 题 × 5 条，共 150,000 条轨迹，每块 512 条，共 293 块，末块 496 条。温度 1，top-p 0.95。每次实际查询留冻结 E5 前 50 名的编号和分数，展示前 3。
- 朴素对照剥离原模板、原样保留题面，30,000 条原题查询，走同一原服务。每臂同题同文查询只取首次。按判分归一化做金答案子串匹配。训练时排除纯 yes/no 题、无有效金串或无正例查询，前 50 中所有命中段落为正例池，其余按排名取最前 8 篇作难负例。按 wiki-18 实际行号定位冻结段落向量，不把文档编号当作行号。
- 开发部分绝不进入训练。两臂评估用同一份开发面板，H3 用开发题中去重后的全部实际智能体查询，H3q 用每道开发原题一次。训练时的正例和答案过滤不缩小开发分母。验收 `mine.json` 两臂轨迹、去重、排除、训练对与开发计数，训练对数待实测。构对或核对语料时可出现较长 CPU 和磁盘阶段。

## 4. 只训练查询塔

```bash
bash scripts/dgr/run_qta.sh --train
```

四卡各负责同一网格下标，依次完成两臂，共 8 次。查询塔均从 E5-base-v2 开始，全参数可训练。段落塔、原内积索引与 INIT 冻结。每臂一轮，种子 1 打乱、每查询均匀抽一正例，批量 256，尾批保留。InfoNCE 温度 0.01，分母含本条正例、难负例和同批其余查询的全部抽样正负例。加 μ 倍相对冻结查询塔的平均平方距离。训练 fp32，禁用 TF32，AdamW 默认动量和 ε、权重衰减 0.01，前 ⌈5% × 总更新数⌉ 步线性预热到目标学习率，随后恒定。

两臂网格下标 0–3 均依次是 `(5e-6,0)`、`(5e-6,1)`、`(2e-5,0)`、`(2e-5,1)`，括号内为学习率与 μ。验收 `train.json`，每点步数为该臂训练对数除以 256 向上取整。保留全部 8 个导出塔、损失、步数与散列。任一训练数值异常停报，不改参数、跳点或丢种。

## 5. 开发集独立选配

```bash
bash scripts/dgr/run_qta.sh --select
```

保持原服务，独立端点在同一全索引上计算未训练塔及 8 个导出塔的 H3 与 H3q，均为前三篇命中任一金答案的比例。每臂在 H3q 相对未训练塔下降不超过 1 点的配置中取 H3 最高者，同值按上述网格下标最小者。使用整数命中数比较边界，入选者 H3 须提升至少 3 点。

- `select.json` 的 `data.gates` 逐臂给出分子、分母、变化百分点和选择。无合格点记 `NO_GUARD`，提升不足记 `LOW_H3`。主臂未通过时终态 `PREMISE_FAILED`，本轮收束，不进入测试。
- 主臂通过后看 `data.chosen`。两臂都通过才跑两评。仅朴素臂未过时如实报告原因，只做主臂一评，不拿未过门槛的配置补对照。开发门控通过不代表通过 TEST-S 筛选。

## 6. 冻结 INIT 的评测

先保持原服务，只有第 5 节允许才运行

```bash
bash scripts/dgr/run_qta.sh --evaluate
```

先重验留存的 1,000 条前三名摘要，再用 TRAIN-P 256 题试驻留。四卡贪心生成复用 R0 的题序、输入散列、每卡 512 条、`gpu_memory_utilization=0.78`、`max_num_seqs=512`、`max_num_batched_tokens=32768`。仅本轮生成进程通过管道使用独立端点。每个获准臂 51,713 行、102 块，原 R0 不重跑。

**只有实测双索引共存显存不足时才用下列分支。** 原服务和独立端点各占一份 GPU 索引，共存能力待实测。必须先有本次评测 STOP、终端 `coexist_oom=true` 和 `$OUT/coexist_failed.json`。核对本地异常确为显存不足，先保存失败包，等本轮进程全部退出。其他错误一律停报。

1. 操作者确认四卡独占、没有其他检索使用者，保活及自动拉起仍停，知道原服务的原启动方式。**由操作者手动暂停原检索服务**，保留配置，确认四卡空闲。脚本不会停原服务。不能确认时不执行。
2. 仅本评测阶段可显式运行

```bash
nvidia-smi
bash scripts/dgr/run_qta.sh --evaluate --original-paused
```

3. 入口核验原服务已停、此前的通过证据、原资产及语料与索引散列，独立端点复核 1,000 条前三名后再试驻留。保留相同 vLLM 参数。失败即停，勿减批、改检索、改端口或重做上游。无论成功或失败，待本轮进程退出后，**操作者按原启动流程立即恢复原服务并确认健康**，再处理保活。

评测逐题按位置、来源、索引对齐，统计只读 TEST-S。按 §1.6 取六源等权题目标准误，§1.7、6.7 的主判定使用 QTA-0 相对 R0 的 M6 变化 D。D ≥ max(0.5, 1.96 × SE_题) 为 `SCREEN_PASS`。D ≤ −0.5 且 D + 1.645 × SE_题 < 0 为 `HARMFUL`。其余为 `NO_PASS`。可评朴素臂时，同时报告其相对 R0 及 QTA-0 相对朴素臂的差和逐题误差，后者只解释机制。**到此停止，任何结果均不启动续训。**

## 7. 工期、恢复与回传

- 时间为排期估计。既有相同规模的 3B 评测约 0.46–0.52 小时一次。若保持相近轨迹吞吐，15 万条生成约 1.3–1.5 小时，1–2 次评测约 0.46–1.04 小时。采样长度、全索引检索、语料遍历、8 次训练、9 套开发评分、启动和显存切换会影响实际时间，整轮及各阶段耗时待四卡实测。先以各包记录的秒数更新排期。
- 只有普通外部中断且进程已退出时，核实版本、资产、卡与服务状态后重发同一阶段命令。目录锁防并发。已完成阶段按来源和前置摘要复用，生成分块带校验，训练按完整网格点复用，开发评测按点缓存。保留中断、异常与 STOP 现场。指纹或输入变化、校验失败、非有限时禁止手工改标记或删除重跑，先停报。
- 每阶段保留终端末行指向的 `$OUT/returns/<阶段>-<编号>/return_bundle*.txt` 全部分块，按原序回传，包含失败包。附发布与代码提交、两项散列、单测和跳过数、自测各阶段末行、耗时、服务与保活最终状态。失败无包时回传脱敏错误类型、发生阶段和必要诊断，勿回传全日志、问答、私有路径或环境变量。
- `sealed/` 全量评测记录、原始题目和轨迹、开发数据、训练产物、`assets.local.json` 及诊断日志仅留原机。回传只含白名单摘要和按 S 位置压紧的 EM 位图。TEST-C 始终封存，禁止复制全量目录回传。
- 本轮结束或暂停后，确认实验进程已退出、原检索已恢复。若无其他任务接手，按原排期恢复保活并检查状态。

```bash
bash "$HOME/sr1_overlay/keepalive_up.sh"
bash "$HOME/sr1_overlay/keepalive_up.sh" status
nvidia-smi
```
