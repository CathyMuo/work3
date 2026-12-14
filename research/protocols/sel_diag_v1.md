# 选择差三方向诊断 `sel_diag_v1` 冻结协议

> **已由 [`sel_diag_v1.1`](sel_diag_v1.1.md) 增量修订（只改实现：成批检索、打分后端、运行上限、续跑资源覆盖）；定义、门槛与种子一字不改。**
> **再由 [`sel_diag_v1.2`](sel_diag_v1.2.md) 增量修订（让实现与本文原文一致：结果完整性、可见文本、触发规则、输入核对、SA 评测分母、强制轮停止串、训练启动与日志）；定义、门槛与种子一字不改。**

协议号 `sel_diag_v1`。**随代码一起推送公开 `main` 时冻结**；冻结前不读任何新数据，冻结后的任何改动都换协议号。厂内运行指南见 [docs/factory/sel_diag.md](../../docs/factory/sel_diag.md)，入口 `scripts/run_sel_diag.sh`。

口径：「核实」指已对源码或运行记录核过；「推断」由核实事实推理而来；「估计」「判断」没有实测。门槛一律按本文给出的整数式或分数式判。

---

## 〇、要点

**来由**：[`jia_test_v1`](jia_test_v1.md) 与 [`jia_test_v2`](jia_test_v2.md) 的 G0 在两套互不相交的题上都测到很大的选择差，即同一智能体 64 条样本里出现过正确答案、多数票却没选中；但两次都卡在基座答题率这条有效性线上。本协议不再训练多数票目标，而是检验三种不靠投票的修法：
- 方向一 EGS：证据增益选答，针对利用缺口；
- 方向二 CHS：对立假设检索裁决，针对信息缺口；
- 方向三 SA：自我裁决与裁决伪标签自训练，针对生成—判别缺口。

**做法**：
1. 一次只推理的诊断 `diag` 同时读出 J1–J5 与三个方向的门槛 G1–G3，按决策表（2.10 节）至多选出一个方向。
2. 选中的方向依次跑主表（门槛 M），CHS、SA 再跑训练版（门槛 T）。门槛不过只写判定，不进下一阶段。
3. 有效性只看方法自己的作答率（≥ 99.5%）。基座 ⊥ 一律不投票，不设基座答题率门槛。第二骨干与外部大模型只作描述性读数，从不进门槛。

---

## 二、冻结协议

### 2.1 协议号、散列、种子与运行名

- 协议号 `sel_diag_v1`。
- `sel_key(*parts)` = SHA-256(`"sel_diag_v1|" + "|".join(parts)`) 的十六进制；`sel_seed(*parts)` = `int(sel_key(*parts)[:8], 16)`。
- 自助法：`random.Random(20261211)`，10,000 次，下界取升序第 250 个（下标从 0 计）；比较的是均值差。
- vLLM 引擎种子：20261211 + 卡号。
- 运行名：
  - `diag` 为 `sel-diag-run1`；
  - 主表为 `sel-<dir>-main-run1`，`<dir>` ∈ {`chs`, `sa`, `egs`}；
  - 训练为 `sel-<dir>-train-run1`，`<dir>` ∈ {`chs`, `sa`}。
  - 名字须匹配 `[a-z0-9-]+`；目录已存在即拒绝。判定后不得换名重跑；技术中断用 `resume`。
- 代码指纹：`sel_diag.CODE_FILES`（新增文件加被导入的已有文件）的组合 SHA-256，算法同甲（`mv_core.code_fingerprint`），写进每个运行的 `inputs.json`。`resume` 只在指纹不变时续跑。

### 2.2 输入与核对（不符即 `INFEASIBLE_*`，技术问题，不算读数）

| 输入 | 核对 | 原因码 |
| --- | --- | --- |
| v1 运行 `jia-g0-run1b`（E0，G0a 每题 64 条） | 块文件齐全；E0 集合散列 = `63d1120b65f5baee41c915fc01a8456eb268c11987ce90f7716bfede812cc931`；按 2.4 节规则重算的 Pass@64、Maj@64，与该运行 `g0_summary.json` 记录的值（按其记录精度）一致 | `V1_RUN_MISMATCH` |
| v2 运行 `jia-g0-v2-run1`（E0′） | 同上；E0′ 集合散列 = `87768c7a45cf6fe38e14a927341b98e7bc1500cd224243894f444df864bb7af7`（v2 运行记录的集合散列） | `V2_RUN_MISMATCH` |
| 四个 FlashRAG 数据文件（`nq/test`、`nq/train`、`hotpotqa/dev`、`hotpotqa/train`） | SHA-256 同 `jia_g0.V1_DATA_SHA256` | `INPUTS_CHANGED` |
| 另外五个评测文件（`triviaqa/test`、`popqa/test`、`2wikimultihopqa/dev`、`musique/dev`、`bamboogle/test`；只用于主表） | 主表阶段的 preflight 记录它们的散列与行数，写进 `main_inputs.json`；此后各阶段必须一致 | `MT_INPUTS_CHANGED` |
| Search-R1 检查点、E5、语料、索引 | 同甲 G0 的 `R2`、`R5`、`R7`、`R3` 清点 | `MISSING_INPUTS` |
| 精确检索的可重放性 | 从块文件按固定种子抽 100 条查询，各检索两次，前 3 的文档号与顺序必须逐条相同 | `REPLAY_NONDETERMINISTIC` |

- **重算核对的说明（推断）**：重算时要把 v2 收尾轮的答案也当票，才能对上它记录的主读数。但本协议的样本池按 2.4 节把收尾答案记为 ⊥，所以核对与分析各用一次，代码里分开写。
- **v1 的记录精度**：未核实。实现按 `g0_summary.json` 实际存的字段比对：存分数就精确比，存浮点就按存储位数比。

### 2.3 题集

| 集合 | 来源 | 规则 | 用途 |
| --- | --- | --- | --- |
| E0 | v1 运行 | 原样（1,000 NQ + 1,000 HotpotQA） | 判定集 |
| E0′ | v2 运行 | 原样（同上） | 判定集 |
| T0″ | `nq/train`、`hotpotqa/train` | 剔除 v1 T0（`5972d836…c55d`）与 v2 T0′（`d90ba572…fcb4f`）的 qkey 后，每集按 `sel_key("t0pp", 数据集, qkey)` 升序取前 500 | 开发集：选 λ、G3 (c) |
| MT | 七个评测文件 | 每集先剔除 E0、E0′ 的 qkey 与 Q_train（同甲 v2，两份训练文件去重前的 qkey 并集），去重后按 `sel_key("mt", 数据集, qkey)` 升序，取前 min(3,000, 可选数) | 主表；SA 的无标签训练池 |
| TQ | `nq/train`、`hotpotqa/train` | 剔除 v1 T0、T0′、T0″ 与 E0、E0′、MT 中出现过的 qkey 后，每集按 `sel_key("tq", 数据集, qkey)` 升序取前 24,000 | CHS 裁决器的训练题 |

- 可选池不足即 `INFEASIBLE_*`（`SET_SHORT`），不放宽。
- 预期题数（推断）：MT 中 NQ 约 1,610、HotpotQA 3,000、Bamboogle 125，其余四集各 3,000，合计约 16,700。各集实际题数由 preflight 报出，可能因去重与剔除而少于此数。

### 2.4 样本池、⊥ 与候选

- **样本池**：每题取样本序号 r = 0..7 的 8 条，称 P8；r = 0..15 为 P16，r = 0..63 为 P64。
  - 判定集用已有块文件；T0″ 与 TQ 新采 8 条，MT 新采 16 条，种子 `sel_seed("sample", 集合, item, r, turn)`。
  - 新采样用甲 v1 的契约：5 轮、无收尾轮。
- **⊥**：以下三种都不投票。
  - 没有非空 `<answer>`；
  - 答案归一化后为空；
  - 答案来自收尾轮（v2 记录的 `closing_answer` 为真）。

  这样 v1、v2 与新采样的契约一致（v1 没有收尾轮）。
- **MAJ@k**：在 Pk 的有效票上算并列均分的多数票信用（`mv_votes.credit`）。有效票为 0 时信用为 0。
- **Pass@k**：Pk 中至少有一条 `em = 1`。
- **触发**：P8 中票数最多的键不到 7 票（按绝对票数，⊥ 不计）时触发。
  - 不触发的题上，所有方法都输出该键，与 MAJ@8 完全相同。
  - 有效票为 0 的题必定触发，此时候选集为空（见下面各臂的「无候选」分支）。
- **候选集 H**：P8 中票数前 m 个键，m = 3。同票时按在 P8 中首次出现的序号排。
  - 每个候选的表面串，取该键下出现最多的原始答案串；同数时取首次出现者。
- **候选在提示中的顺序**：用 `random.Random(sel_seed("order", 集合, item, 臂名))` 打乱。

### 2.5 段落重放

- 对需要段落的轨迹（判定集与 T0″、MT、TQ 的 P8；J4 另用判定集里选择差题的 P64），按记录里每轮的 `query`，用同一个精确检索后端取前 3，还原每轮展示过的段落。
  - 前提：v1、v2 记录了每轮查询，核实见 `jia_g0.record_of` 的 `turns[i].query`。
  - 若 v2 的块文件缺查询字段，判 `INFEASIBLE_DIAG`（`NO_QUERIES`）。
- **POOL 证据**：候选 h 的 POOL 证据，取「投票键 = h」的轨迹展示过的段落。
  - 排序：先按轨迹在 P8 中的序号，再按轮次，再按检索名次。
  - 按文档号去重后，取前 3 段。
- **HYP 证据**：用固定模板查询 `prompt_question(问题) + " " + h_表面串` 检索，取前 3 段。

### 2.6 各臂（逐字冻结）

**通用的生成规则（裁决类各臂：POOL、HYP、BOTH、VERIFY、USC，以及训练版的评测）**
- 提示用 `encode_prompt`：聊天模板，用户消息为下面的模板。
- **自由轮**：贪心，≤ 500 token，停止串同契约。
  - 输出里有非空 `<answer>`，就取最后一个作为答案。
  - 否则进入强制轮：在上下文末尾追加文本 `"\n<answer>"`，作为模型自己的续写而非观测；再贪心生成 ≤ 64 token，停止串 `</answer>`；取生成内容去首尾空白作为答案。
  - 自由轮里的 `<search>` 一律不执行（训练版评测除外，见 2.12 节）。
- 答案归一化后为空，记 ⊥，计入作答率分母。
- **证据块**：候选 i 的文档按顺序写成 `f"Doc {j}(Title: {title}) {text}\n"`，即 `information_block` 去掉外层标签；没有文档时写 `"(none)\n"`。
- **长度规则**：每个候选的证据块 ≤ 500 token，超出就从末尾删整段；单段超长则截到前 500 token。整个提示 ≤ 6,144 token，超出就按票数从少到多删候选，直到放得下。

**裁决模板 ADJ**：用于 POOL、HYP、BOTH、VERIFY。ASCII，`{blocks}` 为各候选块依次拼接。

```
Answer the given question. Different attempts proposed the candidate answers below, each with documents retrieved for it. You must conduct reasoning inside <think> and </think> first. Then decide which candidate, if any, the documents support, and provide the final answer inside <answer> and </answer>, without detailed illustrations. The final answer may be one of the candidates or a different answer. For example, <answer> Beijing </answer>. Question: {question}
{blocks}
```

候选块：`f"\nCandidate {i}: {surface}\nDocuments for candidate {i}:\n{docs}"`。

**无候选模板 NOCAND**：H 为空时，POOL、HYP、BOTH、VERIFY、EGS 都改用它。`{docs}` 为 P8 全部展示过的段落按 2.5 节顺序去重后的前 6 段；没有段落时写 `(none)`。

```
Answer the given question using the documents below. You must conduct reasoning inside <think> and </think> first, and then provide the final answer inside <answer> and </answer>, without detailed illustrations. For example, <answer> Beijing </answer>. Question: {question}
Documents:
{docs}
```

**USC 模板**：`{answers}` 为 P8 有效票的原始答案串，按样本序号、保留重复，写成 `f"{n}. {a}\n"`。

```
Answer the given question. Different attempts gave the answers below. You must conduct reasoning inside <think> and </think> first. Then select the answer that is most consistent with the others and provide it inside <answer> and </answer>, without detailed illustrations. For example, <answer> Beijing </answer>. Question: {question}
Answers:
{answers}
```

`{question}` 一律为 `prompt_question(原题面)`。

| 臂 | 触发题上的做法 | 用在 |
| --- | --- | --- |
| MAJ@8 / MAJ@16 / MAJ@64 | 2.4 节 | 全部 |
| RGV@8 | 轨迹 i 的权重 w_i = max_d \|T(a_i) ∩ T(d)\| / \|T(a_i)\|，其中 T(x) = `set(normalize_answer(x).split())`，d 取轨迹 i 展示过的全部段落（标题加正文）。按键加权投票，并列均分；全部权重为 0 时退回 MAJ@8 | 诊断、主表 |
| POOL | ADJ，每个候选给 POOL 证据 | 诊断、主表、SA 伪标签 |
| HYP | ADJ，每个候选给 HYP 证据 | 诊断、主表 |
| BOTH（即 CHS） | ADJ，每个候选先给 HYP、再给 POOL 证据，按文档号去重，≤ 6 段 | 诊断、主表 |
| VERIFY（CRITIC 式验证多数） | ADJ，H 只放票数第一的候选，给它的 HYP 加 POOL 证据 | 诊断（描述）、主表 |
| USC@8 | USC 模板 | 主表 |
| CONF@8（DeepConf 式简版） | 每条有效轨迹的权重 = exp(全部生成 token 的平均对数概率)，加权投票，并列均分 | 主表（需采样时记录对数概率） |
| EGS | 见下 | 诊断、方向一主表 |
| EXT（可选参照） | 同 BOTH，换成外部大模型 | 主表，只作描述 |

**EGS 的打分**（教师强制，用 vLLM 的 `prompt_logprobs`）
- 用户消息为 `TEMPLATE.format(question=…)`。
- 轨迹 t 的助手前缀：对它每次执行过的检索依次写 `"<search> {query} </search>" + information_block(重放的前 3 段)`，最后接 `"<answer>"`。
- 闭卷前缀只有 `"<answer>"`。
- 续写串为 `" " + h + " </answer>"`。用 HF 快速分词器的字符偏移，把「起点不早于续写起点」的 token 的对数概率求和，得到 lp(h | ·)。
- 打分：Δ_t(h) = lp(h | 轨迹 t) − lp(h | 闭卷)；S(h) = ln v(h) + λ · mean_t Δ_t(h)。
  - t 取 P8 中至少执行过一次检索的轨迹；没有这样的轨迹时 S(h) = ln v(h)。
  - 取 S 最大的候选；同分时取票多者，再同则取首次出现者。
- λ ∈ {0.5, 1, 2}，在 T0″ 上按 EGS 平均 em 最大选定，同分取小者，写进 `lambda.json`。这一步先于判定集的任何 EGS 计算。

### 2.7 有效性（先于门槛计算；不过时不计算、不写任何门槛读数）

- 判定集上 POOL、HYP、BOTH 各自的作答率 ≥ 99.5%，即 `1000 × 非 ⊥ 数 ≥ 995 × N`。不过即 `UNTESTABLE_DIAG`，原因码 `METHOD_ANSWER_RATE`：属技术缺陷，修复后换运行名、按本协议重跑。
- 主表与训练版评测阶段，被比较的方法臂也须满足同一条（原因码相同，判定为 `UNTESTABLE_MAIN` 或 `UNTESTABLE_TRAIN`）。
- 不设基座智能体答题率门槛。基座 ⊥ 的比例照实报告。

### 2.8 诊断读数 J1–J5（只报告；J5 即 G3 (b)）

估计量同甲：Pass@k 用 `pass_at_k(n, c, k)`；MAJ@k 在 k < 64 时用 4,000 个蒙特卡洛子集，种子 `int(sel_key("maj", 集合, item, k)[:16], 16)`。

| 编号 | 读法（判定集 P64） | 「被推翻」的条件 |
| --- | --- | --- |
| J1 | 报告 SG16 = Pass@16 − MAJ@16（⊥ 不投票）；另算上界 SG16_ub：把每个 ⊥ 样本换成一张正确票（键取排序后的第一个金键）后重算 | SG16_ub < 0.08 |
| J2 | 可翻转题（同甲：`10c ≥ n` 且 `c < m`，n = 64，c 为正确票，m 为最多的错键票数）上，分别取 r = 0..31 与 r = 32..63 两半中票数最多的错键（同票取首次出现者），两半都存在且相同的题占多少 | 占比 < 0.60 |
| J3 | 每题一条贪心轨迹（v1 契约，⊥ 记错），各数据集的贪心 EM 对比该数据集的 MAJ@64 | 任一数据集上贪心 − MAJ@64 > 0.02 |
| J4 | 选择差题 S_gap = {P64 中出现过正确答案，且 MAJ@64 信用 < 1}，只取 `classify_answers` 判为 eligible 的题。对其中有效且错误的样本：若重放的段落中有任一段含金答案的 matchable 别名（`doc_hit`），记 U，否则记 I。U 占比 = U / (U + I) | U 占比 ≥ 0.50（只推翻「I 多于 U」，不影响决策表） |
| J5 | 即 G3 (b) | 见 2.9 节 |

### 2.9 门槛（判定集 D = E0 ∪ E0′，N = 4,000）

记号：
- d_X(q) = em_X(q) − 信用_MAJ@8(q)；mean 取 D 上的均值；
- LB 为 2.1 节自助法在 D 上按题重抽的下界；
- 四格指 {v1, v2} × {NQ, HotpotQA}。

**可行性前提**：H8 = mean(P8 的 Pass@8 指示) − mean(信用_MAJ@8) ≥ 0.08，否则判 `UNTESTABLE_NO_HEADROOM`。

| 门槛 | 条款 |
| --- | --- |
| G2（方向二） | (a) mean d_BOTH ≥ 0.030 且 LB ≥ 0.015；(b) mean(em_BOTH − em_POOL) ≥ 0.010 且 LB > 0；(c) 四格上 Σ d_BOTH 都 > 0 |
| G3（方向三） | (a) mean d_POOL ≥ 0.020 且 LB ≥ 0.010；(b) 在 S2 上 mean d_POOL ≥ 0.10，S2 = {触发，且 H 含金键}；(c) 在 T0″ 上 mean(em_POOL) − mean(信用_MAJ@8) ≥ 0.03 |
| G1（方向一） | (a) mean d_EGS ≥ 0.020 且 LB ≥ 0.010；(b) 在 C = {闭卷贪心答对} 上 mean d_EGS ≥ −0.010；(c) 四格上 Σ d_EGS 都 > 0 |

- 闭卷贪心：用户消息为 `TEMPLATE`，助手前缀直接为 `"<answer>"`，贪心 ≤ 64 token。
- 实现时比较一律用分数或整数：均值写成和 × 1000 与 N × 阈值 × 1000 比较；自助下界同样换算。

### 2.10 决策表（与门槛一同冻结）

| 行 | 条件 | 判定 | 下一步 |
| --- | --- | --- | --- |
| 0 | 2.2 节任一核对不过 | `INFEASIBLE_DIAG` | 修好后换名重跑 |
| 1 | 有效性不过 | `UNTESTABLE_DIAG` | 修复后换名重跑；门槛未计算 |
| 2 | H8 < 0.08 | `UNTESTABLE_NO_HEADROOM` | 「选择差」一族收束 |
| 3 | G2 (a)(b)(c) 全过 | `CHS_GO` | 方向二：主表（2.11 节） |
| 4 | G2 (a)(c) 过、(b) 不过，且 G3 全过 | `SA_GO` | 方向三：主表 |
| 5 | G2 (a)(c) 过、(b) 不过，G3 不全过 | `CHS_GO_NOMECH` | 须由研究负责人确认；方向二各阶段须带 `--approve-nomech` 才启动 |
| 6 | G2 (a) 或 (c) 不过，G3 全过 | `SA_GO` | 方向三：主表 |
| 7 | G2、G3 都不全过，G1 全过 | `EGS_GO` | 方向一：主表 |
| 8 | 其余 | `SEL_STOP` | 「选择差」一族收束 |

- J1–J4 照实报告，不改变判定。
- 可选的第二骨干读数（2.14 节）在判定写盘之后才算，从不读入判定。

### 2.11 主表阶段与门槛 M（三个方向共用；方法臂 X：CHS 为 BOTH，SA 为 POOL，EGS 为 EGS）

**启动条件**
- `diag` 的判定为该方向的 GO：CHS 为 `CHS_GO`，或带 `--approve-nomech` 的 `CHS_GO_NOMECH`；SA 为 `SA_GO`；EGS 为 `EGS_GO`。
- 否则拒绝启动，判 `REFUSED`，原因码 `NOT_SELECTED`。

**数据与采样**
- MT 每题新采 16 条，v1 契约，记录对数概率。
- 重放 P8 的段落，计算全部基线臂与方法臂。
- CHS、SA 两个方向的主表还要把每题的 P8 记录、H 与 POOL 证据存成 `pools/`，供训练与评测复用；生成器冻结，这些不再重采。
- EGS 臂只在方向一的主表里算（教师强制打分代价高）；其他方向的主表里 EGS 列记「—」。

**记号**
- 每个数据集上 Δ_j(X, Y) = mean_j(em_X) − mean_j(信用_Y)。
- macro 为七个数据集的等权平均。
- 分层自助法：在每个数据集内各自按题重抽，再算 macro；种子与次数同 2.1 节。

**门槛**（先查有效性 M0：X 在 MT 上作答率 ≥ 99.5%）
- M1：macro Δ(X, MAJ@8) ≥ 0.020。
- M2：七个数据集中至少 5 个 Δ_j(X, MAJ@8) > 0。
- M3：macro Δ(X, MAJ@8) 的分层下界 > 0，且 macro Δ(X, RGV@8) 的分层下界 > 0。

**判定**
- 全过 `<DIR>_MAIN_PASS`；有效性不过 `UNTESTABLE_MAIN`；否则 `<DIR>_MAIN_FAIL`。
- 只有 `PASS` 才允许启动该方向的训练阶段。EGS 没有训练阶段：`EGS_MAIN_PASS` 之后由研究负责人决定是否成文。
- 主表另报 MAJ@16、CONF@8、USC@8、VERIFY、HYP、POOL 与 BOTH 的全部格子，以及每格的额外 token 数、额外检索次数与触发率。这些都只作描述。

### 2.12 方向二训练版 CHS-RL（运行 `sel-chs-train-run1`；启动条件：`CHS_MAIN_PASS`）

**原则**：生成器冻结（采样始终用原检查点），只训练从同一检查点初始化的全参数裁决器副本。所以生成器的 pass@k 不变。

**C_POOLS**
- TQ（48,000 题）每题采 P8，重放段落，算 H。
- 片段 = |H| ≥ 2 的题，按 `sel_key("ep", item)` 排序。
- 需要至少 150 × 128 + 256 = 19,456 个片段，否则判 `INFEASIBLE_TRAIN`（`EPISODES_SHORT`）。

**片段提示（CHS-RL 模板，ASCII）**：在 ADJ 模板的第二句之后插入下面这句；每个候选只给 POOL 证据（≤ 2 段），其余同 ADJ。

```
You may call a search engine by <search> query </search> at most 2 times to check the candidates, and it will return the top searched results between <information> and </information>.
```

**两臂**（同数据、同顺序）
- `chsrl`：检索照常执行。
- `nosearch`：训练与评测的检索都返回空结果。
  - 训练时，`retriever.url` 指向本仓库的标准库桩服务，每条查询返回空列表。
  - 若两步冒烟在空列表下失败，改为每条查询返回 3 段 `"(no result)\n(no result)"`。两级规则在此一并冻结，采用了哪一级写进 `train_inputs.json`。

**训练器**
- 厂内 Search-R1 的 veRL GRPO 脚本，超参数由清点从脚本读出、照用，只覆盖下列各项：
  - 数据文件；`train_batch_size = 128`；组大小 8；`total_training_steps = 150`；`save_freq = 50`；`test_freq = -1`；
  - 模型路径为原检查点；
  - 检索最多 2 次（回合键名由清点给出，缺键即 `INFEASIBLE_TRAIN`，原因码 `TRAINER_KEYS`）；
  - 若脚本的初始提示长度上限 < 4,096，覆盖为 4,096。
- 训练 parquet：以厂内训练 parquet 的一行为样板，只替换用户消息正文与 `reward_model.ground_truth.target`（金答案列表），其余列原样保留。
- 奖励即 Search-R1 原有的 EM，优势照 verl 的 GRPO 原样计算。
- 接入方式：沿用 `jia_train` 的入口，目标设为 `grpo`：它的包装原样返回 verl 算出的优势，只多记每步日志与重算核对，供冒烟检查用。

**种子**：s ∈ {1, 2, 3}，两臂共 6 次训练。
- 数据顺序：`random.Random(sel_seed("order", "chs", s))`，同一 s 的两臂相同。
- 训练器种子：`sel_seed("trainer", "chs", 臂, s) & 0x7FFFFFFF`。

**C_SMOKE**：两臂各跑 2 步。必须正常结束、产出奖励日志，否则 `INFEASIBLE_TRAIN`（`SMOKE`）。

**C_TRAIN**：6 次训练依次跑，只用第 150 步的检查点，不挑检查点，合并成 HF 格式。

**C_EVAL**
- 在 MT 上复用主表的 `pools/`：触发题用训练好的裁决器、按片段模板生成。
  - `chsrl` 的检索由进程内精确检索执行，最多 2 次，前 3 段；
  - `nosearch` 的检索返回空。
  - 之后按 2.6 节进入强制轮。
- 不触发的题输出多数键。
- 触发题里 |H| = 1 的，照片段模板只列一个候选；|H| = 0 的，用 NOCAND 模板，同一个训练后的模型。

**门槛 T**（先查有效性：6 个模型在 MT 上的作答率各 ≥ 99.5%）
- T1：三个种子平均的 macro Δ(chsrl, BOTH) ≥ 0.015，且每个种子各自的 macro Δ(chsrl_s, BOTH) > 0。BOTH 取主表阶段的结果。
- T2：三个种子平均的 macro Δ(chsrl, nosearch) ≥ 0.010。

**判定**
- T1、T2 都过：`CHS_TRAIN_GO`。
- 只过 T1：`CHS_TRAIN_NOSEARCH`，说明学到的是聚合，检索不必要。
- 其余：`CHS_TRAIN_FAIL`，论文只能用推理时版本。
- 有效性不过：`UNTESTABLE_TRAIN`。

### 2.13 方向三训练版 SA（运行 `sel-sa-train-run1`；启动条件：`SA_MAIN_PASS`）

**S_LABELS**：在 MT 上复用主表的 `pools/`。
- SA 伪标签：触发题取 POOL 的答案串；不触发的题取多数键的表面串。
- TTRL 伪标签：多数键的表面串，并列取首次出现者。
- 有效票为 0 的题，两臂都剔除。

**三臂**（同题、同顺序）
- `sa`：用 SA 伪标签。
- `ttrl`：用 TTRL 伪标签（静态版：标签由初始模型的 P8 一次算定，与在线版不同，照实写进论文）。
- `gold`：用真实金答案，只跑 s = 1，作描述性的上限参照。

**训练器**
- 同 2.12 节，但用 Search-R1 的标准提示与标准回合数。
- 起点为原检查点；`train_batch_size = 128`；组大小 8；150 步。
- 训练 parquet 的 target 为 `[伪标签]`。训练题按 `random.Random(sel_seed("order", "sa", s))` 排列，不够 150 × 128 时按同一排列循环。

**种子**：`sa`、`ttrl` 各 s ∈ {1, 2, 3}；训练器种子同 2.12 节的公式（方向写 `"sa"`）。

**S_SMOKE**：三臂各 2 步。

**S_TRAIN**：7 次训练依次跑，只用第 150 步。

**S_EVAL**：7 个训练后的模型加初始模型，各在 MT 上每题跑一条贪心轨迹（v1 契约，⊥ 记错），按金答案判 em。

**门槛 T**
- T1：三个种子平均的 macro(em_sa − em_ttrl) ≥ 0.015，且每个 s 的 macro(em_sa_s − em_ttrl_s) > 0。
- T2：三个种子平均的 macro(em_sa − em_init) ≥ 0.010。

**判定**
- T1、T2 都过：`SA_TRAIN_GO`。
- 只过 T2：`SA_TRAIN_NOADV`，能自我提升但不优于 TTRL。
- 其余：`SA_TRAIN_FAIL`。
- 这里不设基座作答率门槛，因为三臂与初始模型同契约，⊥ 一律记错。

### 2.14 可选的描述性读数（从不进门槛与判定）

- **第二骨干**：`--backbone2 <检查点>`。
  - `diag` 在判定写盘之后，对 E0′ 每题采 8 条，算 MAJ@8、POOL、HYP、BOTH，写入 `backbone2.json`。
  - 若在主表阶段前就位，主表对它采 P16、算全部臂，列在主表下方。
- **外部裁决参照**：`--ext-judge <模型路径>`，只在主表里加 EXT 臂。
- 两者缺省时不跑；预检只报告是否存在。

### 2.15 种子汇总

| 用途 | 种子 |
| --- | --- |
| T0″、MT、TQ 排序 | `sel_key("t0pp" / "mt" / "tq", 数据集, qkey)` |
| 新采样 | `sel_seed("sample", 集合, item, r, turn)` |
| 候选顺序 | `sel_seed("order", 集合, item, 臂名)` |
| 重放核对抽样 | `random.Random(sel_seed("replaycheck"))` |
| 片段排序 | `sel_key("ep", item)` |
| 训练数据顺序 | `sel_seed("order", 方向, s)` |
| 训练器 | `sel_seed("trainer", 方向, 臂, s) & 0x7FFFFFFF` |
| 蒙特卡洛 | `int(sel_key("maj", 集合, item, k)[:16], 16)` |
| 自助法 | `random.Random(20261211)` |
| vLLM 引擎 | 20261211 + 卡号 |

---

## 三、运行顺序、预期完成数与卡时（卡时均为估计）

**总顺序**：`preflight`（只用 CPU）→ `diag` → 按判定进入一个方向的 `main` → 若 `MAIN_PASS` 且方向为 CHS 或 SA，再跑 `train`。
- `chain` 自动沿这条路走：每个门槛判定写盘后，过了才进下一阶段，不过即停。
- `CHS_GO_NOMECH` 时，`chain` 停在 `diag` 之后。
- 可用 `--stop-after diag` 或 `--stop-after main` 提前停下。

**`diag` 各阶段**

| 阶段 | 内容 | 预期完成数 | 卡时 |
| --- | --- | --- | --- |
| D_INPUTS | 2.2 节核对、题集、λ 之前的一切 CPU 工作 | 判定集 4,000 题；T0″ 1,000 题 | 数分钟（CPU） |
| D_SAMPLE | T0″ 的 P8；判定集的贪心（J3）与闭卷贪心 | 8,000 + 4,000 + 4,000 条 | 约 10 分钟 |
| D_REPLAY | 重放核对 100 条；判定集与 T0″ 的 P8；S_gap 的 P64 | 约 11–13 万次检索（按平均 1.3 次检索推算，实数由块文件给出并写进 `diag_inputs.json`） | 约 10–20 分钟 |
| D_LAMBDA | T0″ 上的 POOL 与 EGS，选定 λ | 约 600 个触发题 | 约 10 分钟 |
| D_ARMS | 判定集上的 POOL、HYP、BOTH、VERIFY、EGS | 每臂约 2,000–2,600 个触发题（估计）；EGS 约 4 万次打分 | 约 40–70 分钟 |
| D_READ | J1–J5、有效性、门槛、决策（CPU） | — | 数分钟 |
| D_B2（可选） | 第二骨干读数 | 16,000 条 | 约 15 分钟 |

`diag` 合计约 1.5–2.5 小时四卡，含每阶段的模型与索引加载。

**主表阶段**：MT 约 16,700 题 × 16 条，约 27 万条轨迹（按 v2 的 14.4 万条用时 24.6 分钟折算，约 45–50 分钟）；重放约 17 万次检索；各臂约 5–6 万次生成。合计约 2–3 小时。方向一另加 EGS 打分约 17 万次，再加 1–2 小时。

**CHS 训练**
- C_POOLS：38.4 万条轨迹，约 1–1.5 小时。
- C_SMOKE：约 30 分钟。
- C_TRAIN：6 × 150 步。每步时间未测，按 2–3 分钟估，约 30–45 小时。
- C_EVAL：约 1.5–2 小时。

**SA 训练**
- S_LABELS：只用 CPU，复用主表结果。
- S_SMOKE：约 30 分钟。
- S_TRAIN：7 × 150 步，约 26–52 小时。
- S_EVAL：8 个模型 × MT 贪心，约 1 小时。

**保活与检索服务**
- `diag`、主表与评测阶段，在进程内加载精确检索索引，并用满 4 卡。
- 训练阶段由编排器自己拉起 Search-R1 检索服务（同甲 G1）。
- 所以从 `diag` 到训练结束，都须暂停保活训练与常驻检索服务。具体步骤写在厂内指南里。

---

## 四、回传清单（纯 ASCII，按节分片，每片 ≤ 90 KB，每节带 SHA-256；格式同甲的 `return_bundle`）

| 阶段 | 回传的节 |
| --- | --- |
| 全部 | `inputs.json`（协议号、提交号、代码指纹、参数）、`timings.json`、`incomplete.json`、`failures.txt`（各 `FAILED_*.txt` 拼接） |
| `diag` | `diag_inputs.json`（集合散列与题数、v1/v2 重算核对、重放核对、检索次数）、`lambda.json`、`diag_summary.json`（J1–J5、H8、有效性、G1–G3 全部数值与下界、四格、判定与原因）、`diag_examples.jsonl`（触发题样例 20 条：题号、候选、各臂答案与 em，不含段落正文）、`backbone2.json`（可选） |
| 主表 | `main_inputs.json`（七个文件的散列与行数、MT 各集题数）、`main_summary.json`（全部臂 × 七集的 em、额外 token、额外检索、触发率，M0–M3 与判定）、`main_examples.jsonl`（20 条） |
| 训练 | `train_inputs.json`（训练器清点、每次训练的覆盖项、parquet 散列、桩服务级别）、`smoke.json`、`train_curves.json`（每次训练每 10 步的平均奖励与回复长度）、`train_log_tail.txt`（每次训练的日志末 200 行）、`eval_summary.json`（T 门槛与判定） |

`pools/`、块文件与检查点留在厂内，不回传。
