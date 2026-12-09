# 甲测试实验 `jia_test_v1` 冻结协议（G0 前提与目标可行性、G1 短对照训练）

协议号 `jia_test_v1`。**随入口 `scripts/run_jia_test.sh` 推送公开 `main` 时冻结**；冻结后不调门槛、不换题、不改样本量与种子，任何改动都换版本号（`jia_test_v2`），并在读新数据之前完成。技术原因的中断（`INCOMPLETE`）可用 `resume` 接着跑，或换运行名、用同一份代码与参数重跑。厂内运行指南见 [docs/factory/jia_test.md](../../docs/factory/jia_test.md)。

口径：标「估计」的时间没有实测；比例在门槛里一律按整数式或分数式判（`fractions.Fraction`），不用四舍五入后的小数。判定按「有效性 → 可行性 → 研究门槛」顺序读，只有终读。

---

## 〇、问题

在知识密集的搜索问答任务上，把训练目标从「单次答对」（GRPO）换成「k 票多数命中金答案」，验证集上的多数票精度是否有可测的提升，同时单次精度不变差。

- **G0（只推理）**：在 RL 后的搜索智能体 Search-R1 v0.3 3B 上，读 maj@k 与 pass@k 的差距、可翻转集、错答集中度；再在训练分布上读「多数票目标的信号密度」，检验这个目标在训练时有没有梯度可用。
- **G1（短对照训练）**：从同一检查点出发，GRPO 与多数票目标各一臂，同数据顺序、同种子、各 100 步，比验证集的 Maj@5 与贪心 EM。

G0 判 `PASS_G0` 才跑 G1；两者可以串成一条命令（`chain`）。

## 一、与已测结果的区别与风险

- 此前的数学 RLVR 读数（`mv_diag_v1` 试验一）判不通过：数学上的错误多是各不相同的推理失误，错答分散，多数票本来就很少丢掉正确答案。
- 搜索问答上的读数（`mv_diag_v1` 试验零，训练集、每题 5 条）判通过：同一模型多次采样会错到同一处（共同的错误先验，或排名第一的误导段落），多数票明显落后于 pass@k。
- 多数票目标的梯度只落在「票数接近打平」的题上，所以只有错答集中、正确答案处于少数的题多时，它才和 GRPO 有区别。甲押的就是这个领域差异；它在测试集、每题 64 条、更严的可翻转定义下是否仍成立，由 G0 回答。

**风险**（按严重程度排）：

1. 前提可能不延续：G0 换成测试集、每题 64 条，可翻转定义也更严（正确票 ≥ 10% 且少于最大错答票）。
2. 错答集中可能来自「不会」，不是「被带偏」：若正确答案只是偶尔撞对，多数票目标造不出知识，增益会很小。
3. 从已收敛的检查点继续训练 100 步，两臂都可能几乎不动；G1 若为「弱正」，可能是步数不够，而不是目标无效。
4. 单种子：G1 每臂只有一个种子，配对自助法只覆盖评测抽样的噪声，不覆盖训练噪声。G1 只是「有没有信号」的检验，不是主表结论。
5. 工程：G1 要在 Search-R1 的 veRL 训练代码里替换优势计算，代码版本与接口由 preflight 先清点（第三节）。

---

## 二、冻结协议

### 2.1 协议号、运行与散列

- 协议号 `jia_test_v1`。运行名 `jia-g0-<名>`、`jia-g1-<名>`（正则 `jia-g[01]-[a-z0-9][a-z0-9-]{0,40}`），目录 `$WIKI_RSI_ROOT/<运行名>/`；目录已存在时拒绝启动，只能 `resume` 或换名。
- `jia_key(*parts)` = SHA-256 十六进制，原文 `"jia_test_v1|" + "|".join(parts)`；`jia_seed(*parts)` = `int(jia_key(*parts)[:8], 16)`。
- 自助法：`random.Random(20261209)`，10,000 次，按题有放回；95% 下界取升序下标 250，上界取下标 9,749。
- 蒙特卡洛子集：每题每个 $k$ 用 `random.Random(int(jia_key("maj", 运行, 模型, 题号, k)[:16], 16))` 抽 4,000 个无放回子集。
- 门槛一律用整数式或分数式判（`fractions.Fraction`）。判定按「有效性 → 可行性 → 研究门槛」顺序读，只有终读。

### 2.2 模型、交互契约与判对

- 智能体：Search-R1 v0.3 3B GRPO，与 `mv_diag_v1` 试验三的判定智能体同一检查点（`--searchr1-ckpt`，未给时按 `rspo_inventory` 的 R7 规则查找）。
- 交互契约同 `rspo_diag_v1` 与 `mv_diag_v1` 试验三：Search-R1 v0.3 逐字模板、`prompt_question`、最多 4 次检索加 1 次收尾、每轮生成 ≤ 500 token、观测 ≤ 500 token、E5 全库精确检索前 3、wiki-18。
- 投票键：`normalize_answer(extract_answer(...))`，没有答案或归一化后为空记 ⊥。
- 正确键：等于任一金答案归一化后的串，与 `em_check` 等价。
- 并列计分、Maj@k、Pass@k、κ 的定义与 `mv_diag_v1` 1.2 逐字相同：并列均分；⊥ 不投票、计为答错。

### 2.3 数据（冻结）

FlashRAG 文件用 `kr_data.read_set` 读（已去重）。

| 集合 | 来源 | 抽取规则 | 用途 |
| --- | --- | --- | --- |
| $E_0$ | `nq/test`、`hotpotqa/dev` | 每集按 `jia_key("g0", 数据集, qkey)` 升序取前 1,000 道 | G0 前提读数 |
| $T_0$ | `nq/train`、`hotpotqa/train` | 每集按 `jia_key("g0train", 数据集, qkey)` 升序取前 1,000 道 | 信号密度（训练分布） |
| $V_1$ | `nq/test`、`hotpotqa/dev` | 每集按 `jia_key("g1val", 数据集, qkey)` 升序，跳过 $E_0$ 里的题，取前 1,000 道 | G1 验证集 |
| G1 训练题 | Search-R1 v0.3 的训练数据（NQ 与 HotpotQA 训练集；路径与文件由 preflight 记录） | 按 `jia_seed("g1order")` 固定打乱，两臂逐题相同 | G1 训练 |

- 只用 NQ 与 HotpotQA，因为它们是 Search-R1 的训练域，也是试验零测到现象的两个数据集。
- 题号列表与各集合的 SHA-256 在 preflight 写进 `inputs.json`，此后不得改。

### 2.4 G0：前提与目标可行性（只推理）

**G0a 前提（$E_0$，2,000 题）**：每题 64 条，温度 1.0、top_p 1.0，种子 `jia_seed("g0", item, r, turn)`。读数按两个数据集与合并分别报：

- Pass@k、Maj@k，k ∈ {1, 4, 16, 64}：Maj@1 = Pass@1；Maj@64 精确计算；Maj@4、Maj@16 用 2.1 的蒙特卡洛。
- 可翻转集 F = $\#\{x: 10c_x\ge64\ \text{且}\ c_x<m_x\}/N$（即 $c\ge7$）；选择缺口 SG = Pass@16 − Maj@16；κ 中位数；⊥ 占比；平均检索次数。

**G0b 目标可行性（$T_0$，2,000 题）**：每题 8 条（与 G1 的组大小相同），种子 `jia_seed("g0train", item, r, turn)`。对每组算第 2.6 节的 $c^{(3)}_i$、$c^{(5)}_i$（精确枚举）。

- 信号密度 $P_{nz}$ = 至少一条样本的 $c^{(3)}$ 或 $c^{(5)}$ 不为 0 的组数 ÷ 2,000；
- 并报：GRPO 有信号的组占比（组内有对有错）；$k\ge3$ 各项在全部信用绝对值中的占比。

**门槛（看数据前冻结）**：

| 编号 | 条件 | 整数式 |
| --- | --- | --- |
| G0-i | 可翻转集 ≥ 6%，且自助下界 ≥ 4% | $50\,n_F\ge3N$；下标 250 的重抽计数 × 25 ≥ $N$（$N$ = 2,000） |
| G0-ii | SG ≥ 8 个点 | $\text{Pass@16}-\text{Maj@16}\ge 8/100$ |
| G0-iii | 信号密度 ≥ 10% | $n_{nz}\ge200$ |

**可行性前提**：

- 计划的轨迹全部完成；
- 在上限内结束的轨迹中，含非空 `<answer>` 的比例 ≥ 98%（不过为 `UNTESTABLE_G0`）；
- 输入齐全、散列正确（不过为 `INFEASIBLE_G0`）。

**判定**：

| 行 | 条件 | 判定 | 下一步 |
| --- | --- | --- | --- |
| 1 | 输入缺失或散列不符 | `INFEASIBLE_G0` | 修好后换名重跑（技术问题，不算读数） |
| 2 | 前提不过 | `UNTESTABLE_G0` | 甲收束 |
| 3 | G0-i、G0-ii、G0-iii 全过 | `PASS_G0` | 自动进入 G1 |
| 4 | 否则 | `FAIL_G0` | 甲收束，不跑 G1 |

### 2.5 G1：短对照训练

- **起点**：两臂都从 2.2 的同一检查点出发。
- **训练器**：厂内保活所用的 Search-R1 veRL 训练代码。超参照它的 GRPO 脚本（学习率、KL 系数、裁剪、微批、交互契约、EM 奖励等，由 preflight 从脚本里读出并记录，不改），只改以下几项，两臂相同：
  - 每题组大小 $n$ = 8；
  - 每步 128 道题；
  - 共 100 步；
  - 数据顺序按 2.3 固定；
  - 随机种子固定为 `jia_seed("g1")` 的低 31 位；
  - 训练中不做验证；
  - 只在第 25、50、75、100 步存检查点，供续跑。
- **臂 A（GRPO）**：Search-R1 原有的 `grpo` 优势，不改。
- **臂 B（多数票目标）**：优势换成 2.6 的混合信用 $c_i$，组内除以 $c$ 的标准差（算法与原 `grpo` 实现相同，无偏或有偏照原实现，由 preflight 读出），按结果级广播到回答的所有 token（与 GRPO 的形式相同）；其余一切与臂 A 相同。
- **评测**：两臂第 100 步的检查点，在 $V_1$（2,000 题）上：
  - 每题 16 条温度 1.0 的采样，种子 `jia_seed("g1eval", item, r, turn)`，两臂相同；
  - 外加 1 条贪心；
  - 交互契约与检索同 G0（我们自己的精确检索，两臂一致）。
- **读数**：
  - Maj@5（16 条上 4,000 子集的蒙特卡洛）；
  - 贪心 EM、采样 pass@1、Pass@16、可翻转集、κ、平均检索次数；
  - 逐题配对差 $d_q=\text{Maj@5}_B(q)-\text{Maj@5}_A(q)$。

**门槛（看数据前冻结）**：

| 编号 | 条件 | 整数式 |
| --- | --- | --- |
| G1-i | Maj@5 提升 ≥ 1.5 个点，且配对自助下界 > 0 | $\sum_q d_q\ge0.015N$（精确分数）；下标 250 的重抽均值 > 0 |
| G1-ii | 贪心 EM 不劣于 1 个点 | $100\,(e_B-e_A)\ge-N$ |

**可行性前提**：

- preflight 的训练器清点全部通过（第三节）；
- 两臂冒烟各 2 步：前 2 步的题集逐题相同（数据顺序一致）；臂 A 经包装后的优势与原 `grpo` 逐元素相同；
- 两臂都跑满 100 步、无 NaN；
- 评测中含非空 `<answer>` 的比例 ≥ 98%。

**判定**：

| 行 | 条件 | 判定 | 下一步 |
| --- | --- | --- | --- |
| 1 | 训练器清点或冒烟不过 | `INFEASIBLE_G1` | G1 这周做不了；向用户报告，G0 的读数照用 |
| 2 | 两臂未跑完、出现 NaN 或评测解析率不足 | `INVALID_G1` | 修好后续跑或换名重跑 |
| 3 | G1-i 与 G1-ii 都过 | `PASS_G1` | 准备主表训练：多种子、学习率重调的 GRPO、7 个问答集；另立协议 |
| 4 | G1-ii 过，提升在 0.5–1.5 个点之间 | `WEAK_G1` | 报告，不进主表；是否加步数或种子由用户定 |
| 5 | 否则 | `FAIL_G1` | 甲收束 |

### 2.6 多数票目标的信用（冻结定义）

一组 $G$ 条样本，投票键 $a_1,\dots,a_G$（⊥ 记为 None），正确键集合为奖励为 1 的样本的键。$W(\cdot)$ 为一小撮票的并列计分。对样本 $i$ 与 $k\le G-1$：

$$
c_i^{(k)}=k\cdot\frac{1}{|\mathcal S_i|}\sum_{S\in\mathcal S_i}\frac{1}{|J_S|}\sum_{j\in J_S}\big[W(a_S\cup\{a_i\})-W(a_S\cup\{a_j\})\big]
$$

其中 $\mathcal S_i$ 为 $[G]\setminus\{i\}$ 的全部 $(k-1)$ 元子集，$J_S=[G]\setminus(S\cup\{i\})$。

- 混合信用：$c_i=0.4\,c_i^{(1)}+0.3\,c_i^{(3)}+0.3\,c_i^{(5)}$（权重冻结，不改）。
- 优势：$A_i=c_i/(\mathrm{std}_j\,c_j+\epsilon)$，标准差的算法与 $\epsilon$ 都与原 `grpo` 实现相同；组内全为 0 时优势为 0。
- $k=1$ 时 $c_i^{(1)}=r_i-\frac{1}{G-1}\sum_{j\ne i}r_j$（留一基线）。只用 $k=1$ 时，上式与 GRPO 的 $(r_i-\bar r)/\mathrm{std}$ 只差 $\epsilon$ 的处理：留一差等于 $\frac{G}{G-1}(r_i-\bar r)$，这个比例在除以标准差后消去。
- 性质（单测逐分量精确核对）：$\mathbb E[c_i^{(k)}\nabla\log\pi(y_i)]=\nabla\Phi_k$，$\Phi_k$ 为 $k$ 票多数命中金答案的概率；组内 $\sum_i c_i^{(k)}=0$。

### 2.7 种子汇总

| 用途 | 种子 |
| --- | --- |
| G0a 采样 | `jia_seed("g0", item, r, turn)` |
| G0b 采样 | `jia_seed("g0train", item, r, turn)` |
| G1 数据顺序 | `jia_seed("g1order")` |
| G1 训练 | `jia_seed("g1")` 的低 31 位，两臂相同 |
| G1 评测采样 | `jia_seed("g1eval", item, r, turn)` |
| 蒙特卡洛 | 2.1 |
| 自助法 | 20261209 |
| vLLM 引擎 | 20261209 + 卡号 |

---

## 三、实现说明（不改变上文任何定义）

- **入口与代码**：`scripts/run_jia_test.sh`（子命令 `selftest`、`preflight`、`g0`、`g1`、`chain`、`resume`、`status`、`unpack`）；代码 `work3/jia_votes.py`（2.6 的信用）、`work3/jia_g0.py`（题集、采样 worker、读数与门槛）、`work3/jia_verl.py`（优势包装）、`work3/jia_train.py`（训练器清点、数据顺序、训练入口）、`work3/jia_diag.py`（编排）、`work3/jia_selftest.py`（自测）；已有文件一个都不改。代码指纹为 `jia_diag.CODE_FILES`（新增文件加被导入的已有文件）的 SHA-256 组合值，写进每个运行的 `inputs.json`；`resume` 只在指纹不变时接着跑。
- **阶段**：G0 `G0_INPUTS → G0_SAMPLE → G0_TRAINDIST → G0_READ`；G1 `G1_PREP → G1_SMOKE → G1_TRAIN_A → G1_TRAIN_B → G1_EVAL → G1_READ`；回传包在每个运行结束时写（相当于 `BUNDLE`）。每个阶段完成写 `stages/<阶段>.json`，记录输出文件的 SHA-256；采样结果按块写盘（每块 250 题），块尾有校验页脚，续跑只跳过校验通过的块。
- **判对与读数口径**：
  - 「在上限内结束的轨迹」指最后一轮生成没有触到每轮 500 token 的上限（`finish != "length"`）；比例按 $100\cdot\text{answered}\ge98\cdot\text{finished}$ 判。G0 把 G0a 与 G0b 的轨迹合起来判；G1 两臂分别判，任一臂不过即 `INVALID_G1`。
  - 2.1 的「运行」取运行名；「模型」在 G0 取 `searchr1`，在 G1 取臂的目标名 `grpo`、`majority`。
  - G1 的可翻转集沿用 $10c\ge n$ 且 $c<m$（$n=16$）。
  - 「$k\ge3$ 各项的占比」按混合权重加权报（$\sum_{k\ge3}w_kS_k/\sum_kw_kS_k$，$S_k$ 为全部组与样本的 $|c^{(k)}|$ 之和），并附不加权的值。
  - `WEAK_G1` 取 $0.005N\le\sum_qd_q<0.015N$ 且 G1-ii 过；提升 ≥ 1.5 个点但自助下界不为正时，按表中「否则」判 `FAIL_G1`。
  - 输入清点失败（G0）记 `INFEASIBLE_G0`，退出码 4。冒烟阶段训练进程崩溃也属「冒烟不过」，记 `INFEASIBLE_G1`。
- **题集的记录**：preflight 按运行同一份代码建好 $E_0$、$T_0$、$V_1$，在其输出里报题数与 SHA-256（不建运行目录）；G0 运行的 `G0_INPUTS` 用同一代码重建，把题号列表与散列写进运行目录的 `g0/inputs.json` 与 `g0/{e0,t0,v1}.jsonl`；G1 从所引用的 G0 运行读 $V_1$，核对散列不符即拒绝（`SET_HASH_MISMATCH`）。
- **G1 起点**：取所引用 G0 运行记录的检查点；若另给 `--searchr1-ckpt` 且与之不同，拒绝（`CHECKPOINT_MISMATCH`）。检索服务的 E5 模型同样取 G0 运行记录的那一个。
- **训练器清点**（`jia_train probe`，只用 CPU）：记录 `main_ppo` 运行训练器的方式（Ray 任务、Ray actor 或普通类）、`compute_advantage` 与 `compute_grpo_outcome_advantage` 的源码散列、签名、$\epsilon$ 与标准差是否无偏、组合后的 Hydra 配置键、`fit()` 的末步规则、检查点格式与合并脚本、GRPO 脚本的全部覆盖项与环境变量、检索服务脚本及其参数、保活日志中的每步耗时（若能找到）。是否可跑（`g1_ready`）由 `jia_diag.trainer_plan` 判，任一不符记 `INFEASIBLE_G1`。
- **包装的装法**：不改 Search-R1 的任何文件。`jia_train train` 在驱动进程里把 `main_ppo.main_task`（Ray 任务）或 `main_ppo.TaskRunner`（Ray actor 或普通类）换成本仓库的替代品；替代品在 Ray 进程里先 `jia_verl.install`，再执行原函数体（参数原样透传）。包装替换 `verl.trainer.ppo.ray_trainer.compute_advantage`：先调用原函数（`adv_estimator=grpo`），臂 A 原样返回；臂 B 换掉 `advantages` 与 `returns`。
- **掩码**：臂 B 的结果级广播用 GRPO 在同一条样本上的非零位置（verl 自己的输出）；GRPO 为 0 的样本（组内全对或全错）多数票信用也为 0。两臂每步都用同样的分组与掩码重算 GRPO，与 verl 的输出比，最大差 ≤ $10^{-4}$ 才算冒烟通过。
- **Hydra 覆盖项**：GRPO 脚本的覆盖项原样保留，只替换 2.5 列出的各项与运行路径（训练与验证数据、检查点目录、Hydra 目录、起点检查点、检索服务地址与前 3）、四卡单机、只记控制台日志。末步规则为「先加一再判」的旧版训练器，`trainer.total_training_steps` 取 101（实际更新 100 步），新版取 100；冒烟按同一规则取 3 或 2，并核对恰好记下 2 步。脚本的 `ppo_mini_batch_size` 大于每步 128 题时降到 128（否则训练器无法运行）。
- **数据顺序**：`jia_train prepare` 用 `random.Random(jia_seed("g1order"))` 打乱训练数据的行号，取前 $128\times104$ 行（多 4 步的余量，防训练器丢掉超长提示）写 `train.parquet`，再取其后 `data.val_batch_size` 行写 `val.parquet`（旧版训练器在训练结束后必做一次验证，这个读数不进任何门槛）；训练数据不再打乱。
- **检索服务**：用 `work3.p0_launch serve` 在空闲端口启动 Search-R1 的 `retrieval_server.py`（E5、前 3，`--faiss_gpu` 照其启动脚本），用 `/retrieve` 探测就绪（≤ 30 分钟），训练阶段共用，评测前关闭。
- **续跑**：训练器支持 `trainer.resume_mode` 时从该臂最近的检查点续跑（包装的步号与日志同步截到该步）；不支持时该臂从第 0 步重跑。每臂跑完只保留第 100 步的检查点。
- **退出码**：0 研究判定；1 有效性或可行性不满足（也是读数）；2 启动前拒绝；3 阶段失败（`FAILED_<阶段>.txt`、`incomplete.json`、不完整回传包）；4 输入清点失败。时限：G0 4 小时、G1 48 小时。
- **回传包**：沿用 `rspo_bundle`，纯 ASCII，每片 ≤ 90,000 字节。G0 分节 `inputs.json`、`g0_summary.json`、`g0_inputs.json`、`timings.json`、`failures.txt`；G1 另含 `g1_summary.json`、`g0_summary.json`、`trainer_inventory.json`、`g1_smoke.json`、`train_a.json`、`train_b.json`、`train_log_a.txt`、`train_log_b.txt`（每臂每步一行）、`g1_examples.jsonl`。
