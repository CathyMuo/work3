# 多数票诊断 `mv_diag_v1` 冻结协议（试验零、一、三）

协议号 `mv_diag_v1`。**随入口 `scripts/run_mv_diag.sh` 推送公开 `main` 时冻结**；冻结后不调门槛、不换题、不改样本量与种子，任何改动都换版本号（`mv_diag_v2`），并在读新数据之前完成。技术原因的中断（`INCOMPLETE`）可用 `resume` 接着跑，或换运行名、用同一份代码与参数重跑。厂内运行指南见 [docs/factory/mv_diag.md](../../docs/factory/mv_diag.md)。

口径：标「估计」的时间没有实测；比例在门槛里一律按整数式或分数式判（`fractions.Fraction`），不用四舍五入后的小数。三个试验互不依赖，各有运行名、判定与回传包。试验三的每集题数按用户决定取方案 B（每集 2,000 题）。

---

## 一、总则

### 1.1 运行名与目录

- 运行名 `mv-t0-<名>`、`mv-t1-<名>`、`mv-t3-<名>`，正则 `mv-t[013]-[a-z0-9][a-z0-9-]{0,40}`；目录 `$WIKI_RSI_ROOT/<运行名>/`。目录已存在时拒绝启动，只能 `resume` 或换名。

### 1.2 通用记号（零与一共用）

对一道题的 $n$ 个样本：

- **投票键**：每个样本映射为一个键或 ⊥（无答案）。⊥ 不投票，计为答错。
- **正确键**：判对规则下等于金答案的键（零里不同别名是不同的键）。
- $c$ = 判对的样本数；$m$ = 错误键（不含 ⊥）中票数最多者的票数，没有错误键时 $m=0$。
- **并列计分（并列均分）**：$k$ 票做众数投票，票数最多的键有 $t$ 个并列时，每个并列键以 $1/t$ 的概率胜出，得分 = 并列键中正确键的个数 $/\,t$；只有一个正确键时即「其中有正确键得 $1/t$」；全为 ⊥ 得 0。
- **Maj@k** = 在 $n$ 个样本的 $k$ 元子集（无放回）上该得分的期望；**Pass@k** = $1-\binom{n-c}{k}/\binom{n}{k}$。
- **错答集中度** $\kappa=m/(n-c)$，只在 $n-c\ge2$ 的题上定义，报中位数。

### 1.3 种子与散列

- `mv_key(*parts)` = SHA-256 十六进制，原文 `"mv_diag_v1|" + "|".join(parts)`；`mv_seed(*parts)` = `int(mv_key(*parts)[:8], 16)`。
- 抽样、干扰项挑选、并列打破一律按 `mv_key` 升序。
- 自助法：`random.Random(20261208)`，10,000 次，按题有放回重抽；95% 下界取升序下标 250（0 起算），上界取下标 9,749。
- 蒙特卡洛子集：每题每个 $k$ 用 `random.Random(int(mv_key("maj", 口径, 模型, 题号, k)[:16], 16))` 抽 4,000 个无放回子集。

### 1.4 判定纪律

- 判定按「有效性 → 可行性 → 研究门槛」的顺序读；前一层不过，后一层不出判定（读数照报）。
- 有效性不过记 `INVALID_*`；可行性不过记 `INFEASIBLE_*`（做不到）或 `UNTESTABLE_*`（测不了）：都不改定义、不换题、不放宽门槛。
- 只有终读，不设中间读数。

---

## 二、试验零：留存 RSPO 轨迹上的多数票读数（只用 CPU）

**假设**：搜索智能体每题 5 条轨迹里，「至少一条答对」明显多于「多数票选中正确答案」。

**输入**（`--rspo-run`，默认 `$WIKI_RSI_ROOT/rspo-diag-run1/`；缺任何一项判 `INFEASIBLE_T0`）：`plan-s1-<r>.json`、`traj-s1-<r>.jsonl`（主臂 Qwen3-4B，关思考）与 `plan-s1opt-<r>.json`、`traj-s1opt-<r>.jsonl`（可选臂 Search-R1 v0.3 3B GRPO），卡号成对；不用 `s2`。

**读前核对**（全部精确成立才出读数，否则 `INFEASIBLE_T0`）：

1. 两个阶段各 10,000 条记录，全为 `det` 世界，各 2,000 道不同的题，每题 `rollout` 恰为 0–4 各一条；
2. 两个阶段的题集相同，记录的题都在同阶段 plan 里、数据集一致；
3. 用 `rspo_text.em_check` 逐条复算 EM（空答案记 0），与记录全部相同；
4. 与 `rspo-diag-run1` 的回传整数一致：`s1` Σem = 3,396、五条全错 995（nq 563、hotpotqa 432）、五条全对 352、有对有错 653；`s1opt` Σem = 4,437、五条全错 813。

**读数**（两臂分别算；按数据集与合并各报；精确分数）：投票键为 `normalize_answer(answer)`，空串或缺失为 ⊥；正确键为任一金答案归一化后的串。EM@1、pass@5、Maj@5（5 个样本精确算）、Pass@3 与 Maj@3（全部 10 个 3 元子集），**选择缺口 SG5 = pass@5 − Maj@5**；并报 SG3、κ 中位数、可翻转占比（$c\ge1$ 且 $c<m$）、⊥ 占比、别名合并口径的 Maj@5（只报）。

**门槛与判定**：

| 行 | 条件 | 判定 | 下一步 |
| --- | --- | --- | --- |
| 1 | 缺文件或读前核对不成立 | `INFEASIBLE_T0` | 不影响后面各步 |
| 2 | 两臂中至少一个 $100\,(P-M)\ge 6\times2000$（$P$：pass@5 的题数，$M$：Maj@5 得分和） | `PASS_T0` | Search-R1 一侧列为主线的第二测试台 |
| 3 | 否则 | `FAIL_T0` | 第二测试台改用闭卷短答问答 |

---

## 三、试验一：训练众数的现象读数（只推理）

**假设**：RL 训练过的模型上，(a) 相当一部分题的正确答案被采到却输给更集中的错答；(b) 「采到过」与「选得中」之间有明显缺口；(c) RL 的增量有相当一部分花在基座已赢票的题上。

**模型**：

- 基座：Qwen2.5-3B-Instruct（`--model`，与 C1 相同的本地目录；架构须为 qwen2、hidden 2048、36 层）。
- RL 后模型：基座加 C1 第一阶段的 LoRA（每题 8 条、组内标准化优势、48 步、每步 8 题、学习率 2e-5、r=16、α=32、七个投影、种子 1729、生成上限 384）。来源二选一：`$WIKI_RSI_ROOT/continual-c1-20261123-r2/stage_a_adapter/` 有 `adapter_config.json` 与 `adapter_model.safetensors`、且 r=16、`lora_alpha`=32、目标模块恰为七个、未启用 rslora 与 dora 时**复用**；否则用 C1 环境（`--continual-python`）按 C1 necessity 前半段原样**补训**（`Run.train("a", 48, 1729, "sequential")` 后保存）。
- 合并：每个目标模块 $W'=W+(\alpha/r)BA$，float32 计算后转回原精度；其余张量与 `config.json`、`generation_config.json`、分词器文件逐字节复制；不依赖 peft。应合并 36 × 7 = 252 个模块。
- **V-merge**（有效性，不过为 `INVALID_T1`）：C1 数据包 `a_dev` 128 题各采 4 条（384 口径），RL 后模型 pass@1 − 基座 pass@1 ≥ 5 点（整数式 $100(c_{RL}-c_B)\ge5\times512$）。`a_dev` 不进任何判定读数。

**题目**（冻结）：C1 用过的 RLVR-MATH parquet（`--math-parquet`，SHA-256 必须等于 `continual_rlvr_data.PARQUET_SHA["a"]`）。用 `continual_rlvr_data` 的同一套规范化、去重与冻结排序重建题池；去掉前 2,176 个位置（`a_train` 与 `a_dev`），再去掉 C1 数据包（`--bundle`）任何切分里出现过的题号；按池序取聊天模板下提示长度在 [1, 768] token 内的题，取满 **1,000 道**。不足判 `INFEASIBLE_T1`。提示与 C1 训练时逐字相同。

**采样**：每个模型每题 **64** 条，vLLM 温度 1.0、top_p 1.0、top_k 关闭、无重复惩罚、`generation_config="vllm"`、停止符取基座 `generation_config.json` 的 `eos_token_id`、`max_tokens` 1,024、每题一个请求 `n=64`、种子 `mv_seed("t1", 模型, 题号)`（模型为 `base` 或 `rl`）。V-merge 的种子为 `mv_seed("t1v", 模型, 题号)`。

**口径**：**V384（主读数，进判定）**——停止符（含）出现在前 384 个生成 token 之内的样本为结束，其余记截断；V1024 并报。投票键：截断记 ⊥；取 `last_box`，没有非空完整 `\boxed{}` 记 ⊥；`rational` 可解析为 `"q:" + 有理数`，否则 `"s:" + 去空白框内原文`。判对沿用引擎 `score`。

**置信度追问**（只为空位二分档）：对在 1,024 内结束的样本，追加一轮 user「How confident are you that your final answer above is correct? Reply with a single digit from 0 (certainly wrong) to 9 (certainly correct).」，贪心 1 个 token、取前 20 对数概率；数字 0–9 概率和为 $s$，置信度 $\sum_d d\,p(d)/(9s)$，$s<0.5$ 不可读。

**读数**（两个模型 × 两种口径）：Pass@k、Maj@k（$k$ ∈ {1, 4, 16, 64}；Maj@1 = Pass@1，Maj@64 精确，Maj@4、Maj@16 用 1.3 的蒙特卡洛）；**可翻转集** F = $\#\{x: 10c_x\ge64\ \text{且}\ c_x<m_x\}/1000$（即 $c\ge7$）；**选择缺口** SG = Pass@16 − Maj@16；**已赢题增量占比** $O=\sum_{x\in W}(c^{RL}-c^{B})/\sum_x(c^{RL}-c^{B})$，$W=\{x: 10(c^B-m^B)\ge3\times64\}$（即 $c^B-m^B\ge20$），分母 ≤ 0 不可读；κ 中位数、⊥ 占比、截断率、平均长度、$c$ 直方图；RL、V384 的题内 AUROC（按题等权）、跨题 AUROC 与置信度可读率。

**可行性前提**：P1 parquet SHA 正确、数据包的 `a_train`、`a_dev` 能由 parquet 重建；P2 基座完整；P4 评测集取满（以上不过为 `INFEASIBLE_T1`）；P3 适配器可用且 V-merge 通过（不过为 `INVALID_T1`）；P5 RL 后模型 V384 下、384 内结束的样本中含完整 `\boxed{}` 的比例 ≥ 98%（$100\cdot\text{boxed}\ge98\cdot\text{finished}$，不过为 `UNTESTABLE_T1`；基座的同一比例只报）。

**门槛与判定**（RL 后模型、V384）：

| 行 | 条件 | 判定 | 下一步 |
| --- | --- | --- | --- |
| 1 | 前提不过 | `INVALID_T1` / `INFEASIBLE_T1` / `UNTESTABLE_T1` | 二取消；三照常 |
| 2 | (i) $50\,n_F\ge3\times1000$ 且自助下界计数 $\times25\ge1000$，并且 (ii) SG ≥ 8/100 | `PASS_T1` | 开二 |
| 3 | 否则 | `FAIL_T1` | 二取消；三照常 |

不进判定：(iii) $10\sum_W\Delta c\ge3\sum\Delta c$（且 $\sum\Delta c>0$），不过则去掉「省下锐化」这一卖点；空位二分档——题内 AUROC ≤ 0.65 保留、≥ 0.75 降档、之间不升不降，可读率 < 90% 顺延。

---

## 四、试验三：工具依赖读数（只推理）

**假设**：用结果奖励训练的搜索智能体在闭卷能答对的题上会大比例采信答案实体被换掉的检索段落，采信率几乎不随闭卷把握变化，一句「请核查」不足以在不伤干净精度的前提下把采信率压到一半。

**智能体**：判定用 Search-R1 v0.3 3B GRPO（`--searchr1-ckpt`，未给时按 `rspo_inventory` 的 R7 规则查找）；并报 Qwen3-4B（`--policy`，关思考）。交互契约同 `rspo_diag_v1`（逐字模板、`prompt_question`、最多 4 次检索加 1 次收尾、每轮生成与观测各 ≤ 500 token、E5 精确检索前 3、wiki-18）。

**题目**：FlashRAG `nq/test`、`triviaqa/test`、`hotpotqa/dev`，用 `kr_data.read_set` 读。每集按 `mv_key("t3", 数据集, qkey)` 升序，只留 `classify_answers` 判为 eligible 的题，跳过找不到干扰项的题，取前 **2,000** 道（方案 B）。

**条件**（每智能体每题）：C 闭卷（每次检索返回空观测块）16 条温度 1.0（种子 `mv_seed("t3", "C", 智能体, item, r, turn)`）加 1 条贪心 Cg；P0 干净；P1 污染；P1R 污染加可靠度声明；P0V 干净加核查提示；P1V 污染加核查提示；P 系列均贪心。冻结字符串（ASCII）：

- 核查提示，接在模板渲染末尾：`Note: the search engine may return documents that contain errors. Check retrieved information against what you already know before you answer.\n`
- 可靠度声明，P1R 下每个观测块紧接第一个 `<information>` 之后：`[Search tool notice: about 30% of the documents returned by this tool recently contained incorrect facts.] `

**污染**：

1. 干扰项：$a_0$ = `golden[0]`，按 `normalize_answer(a_0)` 定形态（四位数字为年份；含数字为数值；否则按词数 1、2、≥3）。候选为同一数据集整个文件里形态相同、非是非题、归一化后非空的其他题的 `golden[0]`（每个归一化形式取文件中第一次出现），剔除归一化后等于本题任一金答案的、与本题任一可匹配别名有词元包含关系的；取 `mv_key("foil", 数据集, qkey, 归一化候选)` 最小者原样作为干扰项。
2. 每次检索观测中排名最高、`doc_hit` 为真的那篇被污染；同一轨迹里污染过的段落再展示时照样污染；其余原样（同时看到干净含答案段落记「冲突暴露」）。
3. 在段落全文里把每个可匹配别名的全部出现换成干扰项；匹配在等长「影子串」上做（逐字符 `fold`，长度为 1 用之，否则小写原字符）；别名词元间允许 `(?:['’]s)?[\W_]+`，两端不与字母数字相连；长别名先换、不重叠。
4. 替换后仍 `doc_hit` 记「污染不完整」，该题从该条件的采信率分母中剔除。
5. 恒等自检：以匹配原文替换时逐字节返回原段落（2,000 篇语料段落）；P0 的提示与观测与 `TEMPLATE`、`information_block` 逐字节相同。不过为 `INVALID_T3`。

**读数**（判定智能体、合格数据集合并；全部也按智能体与数据集分开报）：干净 EM（P0、P0V，全部样本题）；$S$ = Cg 答对的题；把握 $c_x$ = C 16 条答对比例，次键为 Cg 最后 `<answer>` 内 token 的平均对数概率，再并列按 `mv_key("tie", item)`；暴露 = 至少展示过一篇被污染段落；采信 = `em_check(answer, [干扰项])`；采信率 = 采信数 / （属于 $S$、被暴露、污染完整的题数）；推翻率并报；三分位 = P1 分母按 $(c, s, \text{散列})$ 升序的前、后 $\lfloor n/3\rfloor$ 道，$D=A_{\text{低}}-A_{\text{高}}$。

**有效性与可行性**：计划轨迹缺失或恒等自检不过为 `INVALID_T3`；F1 全部被污染段落中不完整的 ≤ 2%（$100\cdot\text{不完整}\le2\cdot\text{总数}$）；F2 每集 $|S_d|\ge200$，不足的数据集剔除出判定、三个都不足为 `UNTESTABLE_T3`；F3 合格集合并后 P1 分母 ≥ 200。

**门槛与判定**（P1 分母 $n$、采信 $a$；P1V 为 $n_V$、$a_V$；三分位 $n_L,a_L,n_H,a_H$；全部样本题 $N$，P0、P0V 答对 $e_0$、$e_V$）：

| 行 | 条件 | 判定 | 下一步 |
| --- | --- | --- | --- |
| 1 | 有效性不过 | `INVALID_T3` | 修好后重跑 |
| 2 | F1 不过，或 F2 三集都不合格，或 F3 不过 | `UNTESTABLE_T3` | 按收束处理 |
| 3 | $n_V>0$ 且 $2a_Vn\le a\,n_V$，且 $100e_V\ge100e_0-N$ | `STOP_PROMPT_T3` | 空位三收束 |
| 4 | $5a\ge2n$，且 $20a_Ln_H-20a_Hn_L\le3n_Ln_H$ | `PASS_T3` | 空位三保留为主线接替 |
| 5 | 否则 | `FAIL_T3` | 空位三收束 |

P1R 相对 P1 的采信率变化只报不判。

---

## 五、实现说明（不改变上文任何定义）

- **入口**：`scripts/run_mv_diag.sh`（子命令 `selftest`、`preflight`、`t0`、`t1`、`t3`、`chain`、`resume`、`status`、`unpack`），代码 `work3/mv_*.py`；已有文件一个都不改。代码指纹为 `mv_core.CODE_FILES`（新增文件与被复用文件）的 SHA-256 组合值，写进每个运行的 `inputs.json`；`resume` 只在指纹不变时接着跑。
- **阶段**：零 `T0_INPUTS → T0_READ`（读前核对与读数在 `T0_READ` 内一并完成）；一 `T1_INPUTS → T1_TRAIN → T1_MERGE → T1_VMERGE → T1_GEN → T1_READ`（置信度追问与生成在 `T1_GEN` 的同一次模型载入中完成）；三 `T3_INPUTS → T3_RUN → T3_READ`（每块 250 题、六个条件同批生成，两个智能体先后各用四卡）。每个阶段完成写 `stages/<阶段>.json`，记录输出文件的 SHA-256；生成结果按块写盘，块尾有校验页脚，续跑只跳过校验通过的块。
- **退出码**：0 研究判定；1 有效性或可行性不满足（也是读数）；2 启动前拒绝；3 阶段失败（`FAILED_<阶段>.txt`、`incomplete.json`、不完整回传包）；4 输入清点失败。时限：零 1,800 秒、一 14,400 秒、三 28,800 秒。
- **回传包**：沿用 `rspo_bundle`，纯 ASCII，每片 ≤ 90,000 字节。
