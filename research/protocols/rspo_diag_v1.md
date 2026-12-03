
# 检索平滑第一轮诊断冻结协议

协议号 `rspo_diag_v1`。**随诊断入口推送公开 `main` 时冻结**，冻结后不改门槛。

**写于看到任何数据之前。** 冻结时没有在厂内跑过本协议的任何一步，没有读过初始策略在训练集上的任何一条轨迹、检索结果或得分。

- 本协议与诊断入口（S0 只读清点 → S1 训练分布抽样 → σ₀ 自动定标 → S2 平滑重跑 → 可选并报臂 → 分析与文本包）一起提交。入口须与本协议逐条一致；不一致以本协议为准，并视为实现缺陷。
- 冻结后、任何读数之前如需修订，写成带日期的修订条目（第十四节）。读数后不改门槛，不换判据。
- 第二段（A4 短训）的工程映射在第一段读到 `PASS_TO_A4` 之后、A4 运行之前以修订条目补入；修订条目不得改动本协议第十节已冻结的任何一项。

## 术语

| 术语 | 定义 |
| --- | --- |
| 题 | 训练集里的一条问答，有问题文本与金标答案列表 |
| rollout / 轨迹 | 策略对一道题从初始提示开始的一次完整交互 |
| 组 | 同一道题的 $G=5$ 条 rollout |
| 全错组 / 全对组 / 有信号组 | 组内 5 条的 EM 奖励全为 0 / 全为 1 / 不全相同 |
| 查询实例 | 某条轨迹第 $t$ 轮发出的一次检索，键为 `题键|rollout|t` |
| 池 | 一个查询按分数取的前 50 篇（第五节） |
| 展示集 | 实际放进 `<information>` 给策略看的 3 篇 |
| 世界 | 决定文档噪声的标识；同一世界里每篇文档的噪声固定 |
| 可匹配题 | 能用答案串匹配判断「文档是否含答案」的题（4.2） |
| 答案串命中 | 文档正文（含标题行）包含某个可匹配别名（4.3） |
| 读失败 / 近失 / 真缺失 | 全错组的三类，见第八节 |

## 一、要回答的问题

**第一段（本轮厂内诊断）**：在搜索智能体 RL 的标准设定（Search-R1：NQ + HotpotQA 训练集、E5 + wiki-18、前 3）下，

- **A1（平台普遍）**：初始策略在训练分布上的全错组是否普遍？
- **A2（近失可达）**：全错组里，是否有相当一部分是「已发查询的前 50 里有含答案的文档，但展示的前 3 都没有」？
- **A3（平滑能转出信号且代价有限）**：把检索换成按 rollout 固定噪声的扰动前 3（自动定标的 $\sigma_0$），与同种子的确定性检索相比，全错组变成有信号组的比例是否明显更高，而原本有信号的组奖励下降有限？

**第二段（A4，第一段读到 `PASS_TO_A4` 后）**：150 步 GRPO 短训，退火扰动对确定性检索，开发集 EM 是否更高？

本协议不检验任何方法优于其他方法；它只检验这条路的前提与短训信号。

## 二、固定常量

| 名称 | 值 | 说明 |
| --- | --- | --- |
| `PROTOCOL` | `rspo_diag_v1` | 出现在所有散列串里 |
| `GLOBAL_SEED` | `20261203` | |
| `DATASETS` | `nq`、`hotpotqa` | 训练集 |
| `N_PER_DATASET` | 1,000 | S1 共 2,000 题 |
| `G` | 5 | 组大小（Search-R1 v0.3 GRPO 默认） |
| `MAX_SEARCH_TURNS` | 4 | 可检索的生成轮数；之后至多再生成一轮收尾（不执行检索） |
| `MAX_NEW_TOKENS` | 500 | 每轮生成上限 |
| `MAX_OBS_TOKENS` | 500 | 每段观测的 token 截断 |
| `MAX_PROMPT_TOKENS` | 2,048 | 初始提示上限（超过即有效性失败） |
| `MAX_MODEL_LEN` | 8,192 | 上下文上限（本契约下最长约 4,750，不会触及） |
| 解码 | 温度 1.0，top-p 1.0，top-k 不限，min-p 0，重复与存在惩罚 0 | |
| `K_SHOW` | 3 | 展示篇数 |
| `M_POOL` | 50 | 池大小 |
| `CAND_PER_PASS` | 64 | 精确检索合并前每个查询保留的候选数 |
| `EPS`、`NU_MIN` | $10^{-6}$、$10^{-6}$ | 标准化 |
| `TARGET_OVERLAP`、`TOL` | 0.60、0.01 | σ₀ 定标 |
| `SIGMA_MIN`、`SIGMA_MAX` | 0.01、10.0 | σ₀ 搜索区间（单位：池内标准差） |
| `BISECT_ITERS` | 50 | |
| `CAL_MAX_QUERIES`、`CAL_REPLICATES` | 10,000、16 | |
| `N_NONFAIL_SAMPLE` | 500 | S2 的非全错组样本 |
| `A1_MIN` | 0.30 | |
| `A2_MIN` | 0.25 | |
| `A3A_MIN` | 0.05 | 全错组转出率差 $\Delta_C$ |
| `A3B_MAX` | 0.10 | 非全错组平均奖励下降 $D$ |
| `A2_MIN_DENOM` | 30 | A2 分母下限 |
| `BOOTSTRAP` | 2,000 次 | 只用于报告区间 |
| `BUNDLE_PART_MAX` | 90,000 字节 | 每个文本包分片上限 |
| `STOP_DATE` | 2026-12-12（北京时间） | 第一、二段的最终去留 |

## 三、S0 只读清点与确定性解析表

S0 只用 CPU，不加载任何模型、不联网，数分钟。S0 不通过时入口写出 S0 文本包并以退出码 4 结束，**不占用任何显卡**。

**启动前拒绝**（`REFUSED`，退出码 2，什么都不写）：参数不合法；运行名不符合 `rspo-diag-[a-z0-9][a-z0-9-]{0,40}` 或目录已存在；`git status --porcelain` 非空；可见显卡少于 4 张；任一可见显卡已用显存超过 1,024 MiB 或有计算进程（须先暂停保活）。

| 编号 | 清点项 | 解析规则（确定性） | 是否阻断 |
| --- | --- | --- | --- |
| R1 | 训练集 | 读 `--data-root` 下 `nq/train.jsonl` 与 `hotpotqa/train.jsonl`。逐行记录：总行数、JSON 解析失败数、各字段出现次数、有效行（4.1）、按题键重复的行、去重后的有效行，以及前 3 条有效行的样例（字段各截 200 字符，ASCII 转义）。**两个文件去重后的有效行都 ≥ 50,000 → 来源 = `flashrag`。**否则，若 `--searchr1-train`（默认按第十三节候选路径找 `nq_hotpotqa_train/train.parquet`）可由 `pyarrow` 读出，且按 `data_source` 分出的 `nq`、`hotpotqa` 去重后有效行都 ≥ 50,000 → 来源 = `parquet`（问题取 `question` 列；没有该列时取 `prompt[0].content` 中最后一个 `Question: ` 之后到结尾、去掉末尾换行的文本；答案取 `golden_answers` 列，没有时取 `reward_model.ground_truth.target`）。两者都不满足 → S0 不通过 | 是 |
| R1x | 两个来源都在时的交叉核对 | 报告 S1 抽中的 2,000 个题键在另一来源里能找到的比例 | 否 |
| R1b | A4 评测集 | `nq/test.jsonl`、`triviaqa/test.jsonl`、`popqa/test.jsonl`、`hotpotqa/dev.jsonl`、`2wikimultihopqa/dev.jsonl`、`musique/dev.jsonl`、`bamboogle/test.jsonl`：行数、字段、有效行、去重后有效行 | 否（A4 前须齐） |
| R2 | 语料 | `$WIKI_RSI_ROOT/answer-prior-prepare/` 的准备汇总判定为 `READY`；`--corpus` 解析后的绝对路径与字节数等于汇总所记；`offsets.npy` 存在且行数为 21,015,324 + 1 | 是 |
| R3 | E5 已存向量 | `--index-root/e5/shard-*.json` 全部 `complete`、对应 `.npy` 存在；各分片清单的 `model_sha256` 等于 `--e5` 模型文件散列；`corpus_range_sha256` 等于准备汇总的 `range_sha256`；分片行数合计 21,015,324，维度 768 | 是 |
| R4 | 策略模型 | `--policy` 的 `config.json`：`model_type = qwen3`、`num_hidden_layers = 36`、`hidden_size = 2560`；有 safetensors、分词器与对话模板。**对话模板文本含 `enable_thinking` → 思考开关 = `hybrid`（渲染时传 `enable_thinking=False`）；否则 = `non_thinking_only`（不传）。**记录全部模型文件的 SHA-256 | 是 |
| R5 | E5 模型 | `--e5` 的 `config.json`：`model_type = bert`、`hidden_size = 768`；散列见 R3 | 是 |
| R6 | 训练链路（A4 用） | 候选仓库：`$DRZERO_DIR`（默认 `/root/develop/workspace/drzero`）、`--searchr1-dir`（可选）、`/root/develop/workspace/Search-R1`、`/root/develop/workspace/search-r1`。对每个存在的候选记录：`git rev-parse HEAD`；`verl/` 是否存在；在其 `*.sh` 与 `*.yaml`（深度 ≤ 4）里用正则抽取 `adv_estimator`、`max_turns`、`n_agent`、`retriever.topk`、`optim.lr`、`train_batch_size` 的全部取值与所在文件。**算法分类：`grpo` → GRPO；`reinforce_plus_plus` → REINFORCE++；`gae` → PPO；`rloo` → RLOO；其他照记。**候选解释器：`--chain-python`（可多次）与 `~/miniconda3`、`~/anaconda3`、`/opt/conda` 下的 `envs/drzero/bin/python`、`envs/searchr1/bin/python`；对每个存在的解释器用子进程（60 秒超时）读 `torch`、`transformers`、`vllm`、`sglang`、`verl`、`flash_attn`、`ray` 的版本。**链路判定：按「Dr. Zero 仓库 → Search-R1 仓库」的顺序，取第一个「仓库存在、含 `verl/`、且有一个解释器装有 `verl` 与 `transformers ≥ 4.51`」的；都没有 → `none`** | 否 |
| R7 | 已训练检查点（可选并报臂） | 若给了 `--searchr1-ckpt` 就用它；否则在 `/root/develop/workspace/*`、`/root/develop/workspace/*/*`、`/root/develop/workspace/models/*` 里找目录名（小写）同时含 `search`、`r1`、`3b`、`grpo` 且有 `config.json` 的目录；含 `v0.3` 的优先，名字含 `-it-` 的排后，余下按路径字典序取第一个。须 `model_type = qwen2` 且有分词器与对话模板，否则不跑。另记录 `$DRZERO_DIR/checkpoints/dr-zero/` 下全部 `solver_iter*_hf` 目录（本轮不跑） | 否 |
| R8 | 第二骨干 | 在 `--models-root`（默认 `/root/develop/workspace/models`）下按顺序找目录名（不分大小写）恰为 `Qwen2.5-3B`、`Qwen2.5-3B-Instruct`、`Qwen2.5-7B`、`Qwen2.5-7B-Instruct`、`Qwen3-1.7B`、`Qwen3-8B` 的，记录 `model_type` 与有无 safetensors；第一个找到的记为第二骨干候选，都没有记 `none` | 否 |
| R9 | 环境与硬件 | 4 张可见显卡的型号与总显存（每张 ≥ 79,000 MiB）；CPU 核数；内存总量与可用量；运行目录所在盘剩余 ≥ 20 GiB；当前解释器的 `vllm`、`torch`、`transformers` 版本存在且 `transformers ≥ 4.51`；记录 `numpy`、`pyarrow` 版本 | 是 |

S0 通过 = R1、R2、R3、R4、R5、R9 全部满足。R1x、R1b、R6、R7、R8 只记录，供 A4 与主表规划。

## 四、S1 训练分布抽样与多轮交互契约

### 4.1 抽样

1. 按 R1 的来源逐行读入。**有效行**：问题为字符串且去首尾空白后非空；金标答案为列表，去掉非字符串与去空白后为空的项之后至少剩一项。
2. **题键** $\mathrm{qkey}$：问题文本经 `html.unescape` → NFKC → `casefold` → 去首尾空白 → 去掉末尾所有 `?` → 去首尾空白 → 连续空白合并为一个空格，再取 UTF-8 的 SHA-256 十六进制。**同一数据集训练集内题键重复的行全部丢弃**（计数报告）。
3. **题标识** `item_key = "<数据集>:<qkey 前 16 位>"`，须唯一。
4. 每个数据集按 `SHA-256("rspo_diag_v1|s1|<数据集>|<qkey>")` 的十六进制升序，取前 1,000 条。**抽样前不按可匹配性过滤。**
5. 提示里的问题文本：原问题去首尾空白，若不以 `?` 结尾则补一个 `?`（与 Search-R1 一致）。金标答案取去空白后的非空字符串，保持原顺序。

### 4.2 可匹配题（只用于 A2 与近失分层）

- **EM 规范化** $N(\cdot)$：小写 → 删去 `string.punctuation` 中的全部字符 → 把独立词 `a`、`an`、`the` 换成空格 → 连续空白合并（与 Search-R1 的 `normalize_answer` 逐字相同）。
- **词元化** $T(\cdot)$：NFKD → 删去组合附加符（U+0300–U+036F）→ `casefold` → 删去词尾所有格 `'s` 与 `’s` → 取正则 `\w+` 的全部匹配。
- **别名的词元串**：$t=T(a)$；若 $t$ 至少两个词元且首词元为 `a`、`an` 或 `the`，去掉首词元。
- **可匹配别名**：$N(a)\notin\{\texttt{yes},\texttt{no}\}$，$t$ 的各词元长度之和 ≥ 3，且 $t$ 不是「单个 Lucene 英文停用词」（`a an and are as at be but by for if in into is it no not of on or such that the their then there these they this to was will with`）。
- **是非题**：任一金标答案满足 $N(a)\in\{\texttt{yes},\texttt{no}\}$。
- **可匹配题**：不是是非题，且至少有一个可匹配别名。
- **严格别名**（敏感性用）：可匹配别名中词元长度之和 ≥ 5 的。

### 4.3 答案串命中

文档 $d$ 对题 $x$ 命中，当且仅当存在 $x$ 的可匹配别名，其词元串 `" " + " ".join(t) + " "` 是 `" " + " ".join(T(contents(d))) + " "` 的子串。`contents(d)` 是 wiki-18 该行的 `contents` 字段全文（标题行加正文）。

### 4.4 提示

用户消息的内容逐字为（`{question}` 换成 4.1 第 5 条的问题文本；末尾有一个换行；`your want` 原文如此）：

```
Answer the given question. You must conduct reasoning inside <think> and </think> first every time you get new information. After reasoning, if you find you lack some knowledge, you can call a search engine by <search> query </search> and it will return the top searched results between <information> and </information>. You can search as many times as your want. If you find no further external knowledge needed, you can directly provide the answer inside <answer> and </answer>, without detailed illustrations. For example, <answer> Beijing </answer>. Question: {question}
```

用策略模型自带的对话模板渲染为文本：消息列表只有这一条用户消息，`add_generation_prompt=True`，`tokenize=False`；R4 判为 `hybrid` 时另传 `enable_thinking=False`（关闭思考模式）。再以 `add_special_tokens=False` 分词得到初始上下文。初始上下文超过 2,048 个 token 即有效性失败。

### 4.5 生成

- 每张卡一个 vLLM 副本：bfloat16，张量并行 1，`max_model_len = 8192`，开前缀缓存，`generation_config = "vllm"`（不读模型自带的采样默认值），引擎种子 `GLOBAL_SEED + 卡序号`。
- 每次生成：温度 1.0，top-p 1.0，top-k −1，min-p 0，重复惩罚 1.0，存在与频率惩罚 0，`max_tokens = min(500, 8192 − 上下文长度 − 1)`，停止串 `</search>` 与 `</answer>` 且保留在输出里，停止 token 取分词器的 `eos_token_id`、`<|im_end|>`、`<|endoftext|>` 中存在的那些，`skip_special_tokens = True`。
- **请求种子**：`int(SHA-256("rspo_diag_v1|sample|20261203|<阶段>|<item_key>|<rollout>|<t>")[:8], 16)`；阶段为 `s1`、`s2` 或 `s1opt`，rollout 为 0–4，轮次 $t$ 为 1–5。S2 的两个世界用同一阶段名 `s2`，因此同一 (题, rollout, 轮次) 的种子相同。
- 本次生成的文本 $y_t$ 取 vLLM 输出文本（含停止串）；接回上下文的是 $y_t$ 以 `add_special_tokens=False` **重新分词**的结果（与 Search-R1 相同）。
- 生成在不同批次组合下不保证逐比特可复现；全部判读只用记录下来的输出。

### 4.6 动作与环境步进

对 $t=1,\dots,4$：

1. 生成 $y_t$。在 $y_t$ 里找正则 `<(search|answer)>(.*?)</\1>`（`re.DOTALL`）的**第一个**匹配，内容去首尾空白。
2. **作答**：$y_t$ 接回上下文，轨迹结束。
3. **检索**：查询 = 匹配内容（空串也照样检索）。按第五节得池与展示集，观测为
   `"\n\n<information>" + P.strip() + "</information>\n\n"`，其中 `P` 依展示顺序拼接 `f"Doc {j}(Title: {title}) {text}\n"`（$j$ 从 1 起；`title = contents.split("\n")[0]`，`text = "\n".join(contents.split("\n")[1:])`；与 Search-R1 的格式逐字相同，`Doc 1` 与 `(Title` 之间没有空格）。观测以 `add_special_tokens=False` 分词后截取前 500 个 token；$y_t$ 与截断后的观测依次接回上下文。
4. **无效动作**（没有匹配）：观测为下面这一行（首尾各有一个换行），截断与接回同上：
   `\nMy previous action is invalid. If I want to search, I should put the query between <search> and </search>. If I want to give the final answer, I should put the answer between <answer> and </answer>. Let me try again.\n`

4 轮后仍未结束：再生成一轮 $y_5$，按同一正则解析；是作答则结束，否则轨迹以「无答案」结束（$y_5$ 里的检索不执行）。

### 4.7 奖励

- **答案**：在 $y_1y_2\cdots$（只含生成文本，不含提示与观测）里找 `<answer>(.*?)</answer>`（`re.DOTALL`）的**最后一个**匹配，去首尾空白；没有匹配则答案为空。
- **EM 奖励**：答案非空且 $N(\text{答案})=N(g)$ 对某个金标 $g$ 成立时为 1，否则为 0。不加格式分。

### 4.8 记录（逐条留在厂内，不回传）

每条轨迹一行 JSON，字段：`stage`、`world`（`det` 或 `sig`）、`item`、`dataset`、`rollout`、`turns`（数组）、`answer`、`em`、`done`、`n_search`、`n_invalid`、`context_tokens`。`turns` 的每项：`t`、`seed`、`prompt_tokens`、`gen_tokens`、`finish`、`stop_str`、`action`（`search`、`answer`、`invalid`）、`query`、`pool`（50 个 `[doc_id, score]`，`score` 为该 float32 值转成双精度后的十进制表示，按 $(-s,\ \mathrm{doc\_id})$ 排序）、`shown`（3 个 doc_id，按展示顺序）、`obs_tokens`、`obs_truncated`、`text`。

### 4.9 可选并报臂（S1-opt）

R7 找到 Search-R1 v0.3 3B GRPO 检查点时，在 S2 之后用同一批 2,000 题、同一交互契约跑一遍（阶段名 `s1opt`；用该检查点自带的对话模板，不传 `enable_thinking`）。只报告第八节 A1、A2 式的读数与三类占比，**不进任何门槛**；它失败、缺失或超时都不影响判定，照实记录。

## 五、检索、池内标准化与按 rollout 固定的文档噪声

### 5.1 精确检索

- 查询编码：e5-base-v2，前缀 `query: `，截断 256 token，按注意力掩码平均池化后 L2 归一化（float16 编码器）。文档向量：`--index-root/e5/` 的已存 float16 分片（不重新编码）。
- 分数 $s(q,d)$：float32 查询向量与升为 float32 的文档向量的内积（关闭 TF32）。
- 每张卡对自己负责的查询扫描**全部**分片：每块保留每个查询的前 64；全部块合并后按 $(-s,\ \mathrm{doc\_id})$ 升序排序，前 50 篇为池 $C_{50}(q)$。合并时第 50、51 名分数相同的查询计数报告（`tie_at_boundary`）。
- **同一阶段内同一查询串只检索一次**（按查询串缓存），保证同串同池。

### 5.2 确定性前 3

$\mathrm{top}^0_3(q)$ = 池的前 3 篇。$\sigma=0$ 的世界（S1、S2 对照世界）展示集就是它，按池顺序展示。

### 5.3 池内标准化

把池内 50 个 float32 分数转成双精度 $s_1,\dots,s_{50}$（精确转换），
$$\mu=\frac{\mathrm{fsum}(s_j)}{50},\quad \nu=\sqrt{\frac{\mathrm{fsum}\big((s_j-\mu)^2\big)}{50}},\quad z_j=\frac{s_j-\mu}{\nu+10^{-6}};\qquad \nu\le10^{-6}\ \text{时}\ z_j\equiv0 .$$
`fsum` 是正确舍入的求和（Python `math.fsum`），开方用 `math.sqrt`；全部为 IEEE 双精度运算。$\nu\le10^{-6}$ 的查询计数报告。

### 5.4 SHA-256 → Gumbel(0,1) 映射（任何平台逐字节相同）

对世界标签 `tag`、题键 `key`、rollout 序号 `r` 与文档行号 `doc_id`（wiki-18 的 0 起行号，十进制）：

1. 串 `"rspo_diag_v1|gumbel|20261203|<tag>|<key>|<r>|<doc_id>"` 按 ASCII 编码，取 SHA-256 摘要的前 8 字节，按大端读成无符号整数 $m$；
2. $k=\lfloor m/2^{11}\rfloor$（53 位整数），$u=(2k+1)/2^{54}$（即 $(k+\tfrac12)/2^{53}$，严格落在 $(0,1)$ 内）；
3. 用 Python `decimal`、精度 40 位、`ROUND_HALF_EVEN` 计算 $g=-\ln(-\ln u)$（`ln` 在该库中正确舍入），再 `float()` 转成双精度（正确舍入）。

世界的取法：

| 用途 | `tag` | `key` | `r` |
| --- | --- | --- | --- |
| S2 扰动世界 | `s2` | `item_key` | rollout 序号 0–4 |
| σ₀ 定标 | `cal` | 查询实例键 `item_key|rollout|t` | 重复序号 0–15 |
| A4 训练第 $u$ 步 | `a4s<u>` | `item_key` | rollout 序号 0–4 |

噪声只依赖世界与文档，与查询、轮次无关：**同一 rollout 里同一文档的噪声永远相同；同一 rollout 里重复同一查询必得同一展示集。**

测试向量（单测须逐位复现）：

| 输入（tag, key, r, doc_id） | $g$ |
| --- | --- |
| (`s2`, `nq:c6e6747373d81b71`, 0, 0) | `-1.3973254581789978` |
| (`s2`, `nq:c6e6747373d81b71`, 0, 21015323) | `0.04606464707016941` |
| (`s2`, `hotpotqa:fedcba9876543210`, 4, 1234567) | `-1.1457120891866026` |
| (`cal`, `nq:c6e6747373d81b71|2|1`, 15, 42) | `-0.3140258927955922` |
| (`a4s17`, `hotpotqa:fedcba9876543210`, 3, 9999999) | `-0.1497915242568387` |

其中 `nq:c6e6747373d81b71` 是问题 `who got the first nobel prize in physics` 的题标识（题键 `c6e6747373d81b71235ec19ada439f0b5f3a4cd70e6f4b304df43c6d51130983`；`  Who got the first Nobel Prize in Physics?? ` 得同一题键）。该题 S1 的请求种子：rollout 0、第 1 轮为 `287931288`；S2 的 rollout 4、第 5 轮为 `1366894666`。

### 5.5 扰动选择与展示

$\sigma>0$ 时，池内每篇的键 $\kappa(d)=z(q,d)/\sigma+g_w(d)$（先除后加，IEEE 双精度）；取 $\kappa$ 最大的 3 篇，同值按 doc_id 小者优先；**展示顺序按原分数 $s$ 降序、同分按 doc_id 升序**。

示例（单测须复现）：池为 `(101, 0.8612)`、`(205, 0.8590)`、`(330, 0.8571)`、`(47, 0.8569)`、`(512, 0.8402)`、`(999, 0.8333)`（为便于手算只取 6 篇，标准化同样用这 6 篇），世界 (`s2`, `nq:c6e6747373d81b71`, rollout 1)。$\sigma=0.5$ 时展示 `[101, 205, 47]`；$\sigma=2.0$ 时展示 `[101, 205, 512]`。

### 5.6 检索自检（任一不满足即有效性失败）

1. 一切 $\sigma=0$ 世界的检索：展示集 = 池前 3，100%；
2. S2 扰动世界里，同一轨迹内查询串相同的两次检索展示集相同，100%；
3. 分析阶段按 `SHA-256("rspo_diag_v1|chk|<轨迹键>|<t>")` 升序取 200 次扰动世界检索，用记录的池与本节算法重算展示集，200/200 相同。

## 六、σ₀ 自动定标（无人工调参）

1. **数据**：S1 主臂全部池满 50 篇的查询实例。超过 10,000 个时，取 `SHA-256("rspo_diag_v1|cal|<实例键>")` 升序的前 10,000 个。记数量为 $Q$，重复次数 $R=16$。
2. **重合计数**：对候选 $\sigma$，
   $$O_{\mathrm{cnt}}(\sigma)=\sum_{q}\sum_{r=0}^{15}\big|\mathrm{top}^{\sigma,(\mathrm{cal},q,r)}_3(q)\cap\mathrm{top}^0_3(q)\big|,\qquad \hat O(\sigma)=\frac{O_{\mathrm{cnt}}(\sigma)}{3QR}.$$
   全部候选 $\sigma$ 共用同一组噪声（公共随机数）。
3. **括区检查**：须 $\hat O(0.01)\ge0.61$ 且 $\hat O(10)\le0.59$（整数式：$100\,O_{\mathrm{cnt}}\ge183QR$ 且 $100\,O_{\mathrm{cnt}}\le177QR$），否则定标失败。
4. **二分**：`lo = 0.01`，`hi = 10.0`，重复 50 次：`mid = (lo + hi) / 2`；若 $\hat O(\mathrm{mid})>0.60$（整数式 $5\,O_{\mathrm{cnt}}>9QR$）则 `lo = mid`，否则 `hi = mid`。结束时 $\sigma^\ast=(\mathrm{lo}+\mathrm{hi})/2$。全部为 IEEE 双精度加除。
5. **自检**：$|\hat O(\sigma^\ast)-0.60|\le0.01$（整数式 $|100\,O_{\mathrm{cnt}}-180QR|\le3QR$）成立则 $\sigma_0=\sigma^\ast$。
6. **兜底**：自检不过时，在 401 点网格 $\sigma_j=0.01\cdot\exp\!\big(\tfrac{j}{400}\ln1000\big)$（$j=0,\dots,400$；用 `decimal` 精度 40 位的 `exp`、`ln` 计算后转双精度）上取使 $|100\,O_{\mathrm{cnt}}-180QR|$ 最小的点，同值取较小的 $j$；满足容差则 $\sigma_0=\sigma_j$，否则定标失败。
7. **定标失败** → 有效性失败（`INCOMPLETE`）。
8. **只有这一个 $\sigma_0$** 用于 S2 的判据，并原值带入 A4。记录：$Q$、$R$、括区两端的 $\hat O$、二分轨迹（每步的 $\sigma$ 与 $O_{\mathrm{cnt}}$）、$\sigma_0$（17 位有效数字）、$\hat O(\sigma_0)$（全体与分数据集）、$\sigma_0$ 处原排名 1–50 各自进入扰动前 3 的比例。

## 七、S2 平滑重跑

1. **组**：$F$ = S1 主臂的全部全错组；$N$ = S1 主臂的非全错组（全对组与有信号组）里按 `SHA-256("rspo_diag_v1|s2n|<item_key>")` 升序的前 500 组，不足 500 则全取。
2. **两个世界**：每组 5 条 rollout 在**对照世界**（$\sigma=0$，`det`）与**扰动世界**（$\sigma=\sigma_0$，`sig`，rollout $i$ 的世界为 (`s2`, `item_key`, $i$)）各跑一次，共 $10(|F|+|N|)$ 条轨迹。
3. **成对**：两个世界里同一 (题, rollout, 轮次) 的请求种子相同（4.5）。S2 的种子与 S1 不同（阶段名不同），所以对照世界是一批新的确定性重采。
4. 交互契约、解码、奖励与 S1 完全相同；两个世界的轨迹在同一个逐轮同步的循环里一起生成。
5. **S2 不看 A1、A2 的结果，一律跑完**；A1 或 A2 不过时，S2 只作诊断。

## 八、读数定义（门槛一律用整数判定）

记 S1 主臂题集为 $\mathcal I$（$|\mathcal I|=2000$），题 $x$ 的 S1 奖励为 $r_{x,i}$。全错组 $F=\{x:\sum_ir_{x,i}=0\}$；可匹配题集合 $E$（4.2）。

**全错组的三类**（只对 $x\in F\cap E$）：

- **读失败**：某条 rollout 某次检索的展示集里有答案串命中的文档；
- **近失**：不是读失败，且某条 rollout 某次检索的池里第 4–50 名有答案串命中的文档；
- **真缺失**：其余（其中「五条 rollout 都没有发出任何检索」单列为子类）。
- 近失题的**初始近失排名** $r^\ast(x)$ = 全部检索的池里、答案串命中文档所处的最小名次（4–50）；分档 4–10、11–25、26–50。

S2：$\mathrm{mixed}^w(x)=1$ 当且仅当 $0<\sum_ir^w_{x,i}<5$；$n_w=\sum_{x\in F}\mathrm{mixed}^w(x)$；$C_w=n_w/|F|$；$\Delta_C=C_{\mathrm{sig}}-C_{\mathrm{det}}$。$S=\sum_{x\in N}\sum_i\big(r^{\mathrm{det}}_{x,i}-r^{\mathrm{sig}}_{x,i}\big)$，$D=S/(5|N|)$。

| 判据 | 读数 | 门槛 | 整数判定 |
| --- | --- | --- | --- |
| A1 | $a_1=|F|/|\mathcal I|$ | ≥ 0.30 | $10|F|\ge3|\mathcal I|$ |
| A2 | $a_2=|\text{近失}|/|F\cap E|$ | ≥ 0.25 | $4\,|\text{近失}|\ge|F\cap E|$，且 $|F\cap E|\ge30$ |
| A3a | $\Delta_C=C_{\mathrm{sig}}-C_{\mathrm{det}}$ | ≥ 0.05 | $20(n_{\mathrm{sig}}-n_{\mathrm{det}})\ge|F|$ |
| A3b | $D$（非全错组平均奖励下降，宏平均到组） | ≤ 0.10 | $10\,S\le5|N|$（等价 $2S\le|N|$） |

A3 = A3a 且 A3b。$|F|=0$ 时 A3 记为不过。

## 九、第一段判定表与必报读数

| 行 | 条件（自上而下，取第一个成立的） | 判定 | 退出码 |
| --- | --- | --- | --- |
| 0 | 启动前拒绝（第三节） | `REFUSED`（什么都不写） | 2 |
| 1 | S0 不通过 | `INCOMPLETE`（阶段 S0，零显卡；写 S0 文本包） | 4 |
| 2 | 第十一节任一有效性条件不满足 | `INCOMPLETE` | 1 |
| 3 | A1 不过 | `UNTESTABLE_NO_PLATEAU`（测不了：无平台） | 0 |
| 4 | A1 过，A2 不过 | `UNTESTABLE_NO_NEARMISS`（测不了：无近失） | 0 |
| 5 | A1、A2 过，A3 不过 | `NO-GO`（平滑转不出足够信号或代价过大） | 0 |
| 6 | A1、A2、A3 都过 | `PASS_TO_A4` | 0 |
| — | 运行中途因错误停下 | `INCOMPLETE`（写 `incomplete.json` 与已有部分的文本包） | 3 |

第 3–5 行任一成立都按协议收束这条路，不放宽、不换门槛重测。可选并报臂不影响任何一行。

**必报读数**（全部进汇总，不改判定）：

1. 按数据集（NQ、HotpotQA）分拆的 $a_1$、$a_2$、$C_{\mathrm{det}}$、$C_{\mathrm{sig}}$、$\Delta_C$、$D$ 及其分子分母；
2. 三类占比与真缺失的「零检索」子类；各类（以及不可匹配的全错组）内部的 $\Delta_C$；近失按 $r^\ast$ 分档（4–10、11–25、26–50）的题数与各档 $\Delta_C$；
3. 严格别名下的 $a_2$；可匹配题上的 $a_1$ 与 $\Delta_C$；
4. **重复查询率**：每条轨迹内查询串（去首尾空白、`casefold`、连续空白合并）完全相同的重复次数占全部检索的比例，分 S1、S2 对照、S2 扰动报告；5.6 第 2 条的自检结果；
5. **有信号组总比例**：$P_{\mathrm{sig}}(w)=a_1C_w(F)+(1-a_1)C_w(N)$，$\Delta P_{\mathrm{sig}}=P_{\mathrm{sig}}(\mathrm{sig})-P_{\mathrm{sig}}(\mathrm{det})$；$N$ 内「全对→有信号」「有信号→全错」「有信号→全对」的迁移计数；
6. 「至少一条答对」的比例 $C^{\ge1}_w$；字面读数 $C_{\mathrm{sig}}$ 与 0.15 的比较，以及对照读数 $\Delta_C\ge0.15$ 与 $D\le0.03$ 是否成立（只报告，不作门槛）；
7. σ₀ 定标的全部记录（第六节第 8 条）；池内第 1–5 名的平均 $z$；第 3、4 名标准化分差的分位数；
8. 行为统计（分 S1、S2 对照、S2 扰动、可选臂）：每条轨迹平均检索次数、至少检索一次的比例、作答率、无效动作率、各结束原因、平均生成 token、观测被截断的比例、最长上下文；
9. 2,000 次自助法 95% 区间（按题重采，`random.Random(20261203)`）：$a_1$、$a_2$、$\Delta_C$（成对）、$D$、$\Delta P_{\mathrm{sig}}$；
10. 样例（描述性，不改判定）：近失 20 条、读失败 6 条、真缺失 6 条，各按 `SHA-256("rspo_diag_v1|ex|<类别>|<item_key>")` 升序选取；每条含题标识、数据集、问题（≤ 200 字符）、至多 3 个金标答案（各 ≤ 60 字符）、一条代表性查询（≤ 150 字符）及近失文档名次、该文档标题、首个命中处前后共 ≤ 240 字符的片段；全部 ASCII 转义；
11. 可选并报臂的读数或未运行的原因；
12. `tie_at_boundary` 计数、$\nu\le10^{-6}$ 的查询数。

## 十、A4 第二段短训衔接条款（现在冻结）

**触发**：只在第一段判定为 `PASS_TO_A4` 时进行。A4 前须以修订条目补入工程映射：用哪条训练链路（按 R6 的判定）、配置键如何对应、每卡批量与显存设置、逐步记录有信号组比例的方式、A4 入口自己的有效性检查与预计用时。**修订条目不得改动下列任何一项。**

| 项目 | 冻结值 |
| --- | --- |
| 初始模型 | 与 S1 相同的策略模型（R4），关闭思考模式（同 4.4） |
| 训练数据 | 与 S1 同一来源（R1）的 NQ、HotpotQA 训练集全部有效去重题；用 `random.Random(20261203)` 打乱一次，第 $u$ 步取第 $128u$ 到 $128u+127$ 条；两臂顺序完全相同 |
| 步数与批量 | 150 步；每步 128 题 × 5 条 rollout；每步 2 次优化更新（每次 64 题）；每批数据只用 1 遍 |
| 算法 | GRPO（组内减均值除以标准差，常数 $10^{-6}$），裁剪 0.2，KL 损失系数 0.001（`low_var_kl`），熵系数 0；观测 token 不计损失 |
| 优化器 | AdamW，学习率 $10^{-6}$，前 42 步线性预热（$\lfloor0.285\times150\rfloor$），之后恒定；梯度裁剪 1.0 |
| 交互契约 | 第四节全部（温度 1.0、top-p 1.0、最多 4 次检索加收尾、前 3、500/500 token、逐字模板、EM 奖励、无格式分） |
| 两臂 | **确定性臂**：$\sigma\equiv0$。**退火臂**：第 $u$ 步（$u=0,\dots,149$，已完成的优化步数）$\sigma(u)=\sigma_0\cdot\max(0,1-u/90)$；第 $u$ 步题 $x$ 的第 $i$ 条 rollout 的世界为 (`a4s<u>`, `item_key`, $i$)；$\sigma_0$ 原值取自本轮 S2 汇总 |
| 评测集 | R1b 的 7 个文件；同 4.1 的有效行与题键去重；每个数据集按 `SHA-256("rspo_diag_v1|a4eval|<数据集>|<qkey>")` 升序取前 500，Bamboogle 取全部有效行；FlashRAG 文件缺失时改用 Search-R1 测试 parquet 的同名 `data_source`，规则相同 |
| 评测方式 | 两臂各取第 150 步的检查点；贪心解码（温度 0），$\sigma=0$，其余同第四节；EM |
| 算力上限 | 两臂训练加评测合计不超过 80 卡时；超出即 `INCOMPLETE` |

**A4 门槛**（记 $h^{\mathrm{ann}}_{ds}$、$h^{\mathrm{det}}_{ds}$ 为两臂在数据集 $ds$ 上答对的题数，$n_{ds}$ 为题数；有信号组比例 $\rho^{\mathrm{arm}}(u)$ = 第 $u$ 步 128 题里 5 条奖励不全相同的题所占比例）：

| 判据 | 读数 | 门槛 | 精确判定 |
| --- | --- | --- | --- |
| A4a | 7 集 EM 差的平均 | ≥ +0.010 | 有理数精确比较 $\frac17\sum_{ds}\frac{h^{\mathrm{ann}}_{ds}-h^{\mathrm{det}}_{ds}}{n_{ds}}\ge\frac1{100}$ |
| A4b | EM 不为负的数据集个数 | ≥ 5 | $\#\{ds:h^{\mathrm{ann}}_{ds}\ge h^{\mathrm{det}}_{ds}\}\ge5$ |

A4 全过为 `GO`，任一不过为 `NO-GO`。**必报机理读数（不作门槛）**：前 100 步有信号组比例差的平均 $\frac{1}{100}\sum_{u=0}^{99}\big(\rho^{\mathrm{ann}}(u)-\rho^{\mathrm{det}}(u)\big)$ 及逐步曲线。噪声参照（只作说明）：此前同类短训的微批次消融估计噪声约 0.5 个点。

## 十一、有效性（任一不满足即 `INCOMPLETE`）

1. S0 通过；运行中重读的数据文件散列、S1 抽样题键的 SHA-256 与 S0 记录一致；
2. 代码指纹在运行开始与结束时相同；
3. S1 每题恰有 5 条结束的轨迹；S2 每组恰有对照、扰动各 5 条；生成与检索零异常；
4. 每次检索的池都满 50 篇（没有 −1）；
5. 第 5.6 节三项自检全部通过；
6. σ₀ 定标成功（第六节）；
7. 每题初始上下文 ≤ 2,048 token；没有 `max_tokens < 1` 的生成调用；
8. S2 两个世界记录的请求种子逐一相同；
9. 总用时不超过 4 小时；
10. 每个文本包分片 ≤ 90,000 字节且只含 ASCII 字符。

可选并报臂的任何问题都不影响有效性。

## 十二、停止条款

- 第一段只有一次正式运行（运行名 `rspo-diag-run1`）。技术原因的 `INCOMPLETE` 或中途停下，可用新运行名、同一份代码与参数重跑；**一旦得到研究判定（第 3–6 行），不得重跑。**
- 冻结后不改门槛；读数后不换判据、不换 $\sigma_0$ 的定标规则、不追加 $\sigma$ 取值进判据。
- 第二段只有一次正式运行；技术原因同上。
- **2026-12-12（北京时间）前须得到第一、二段的最终判定**；届时未完成，这条路按协议收束，除非用户书面延长并以修订条目记录。
- 第一段四卡硬上限 4 小时；第二段见第十节。

## 十三、厂内配置、公开/私有边界、验收与回传

**配置**

- 四张 H800 全开，**运行期间暂停保活**；入口设置离线环境变量（`HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`、`VLLM_NO_USAGE_STATS=1`、`DO_NOT_TRACK=1`），不下载任何东西。
- 每张卡一个进程：vLLM 副本（`gpu_memory_utilization = 0.72`、`max_num_seqs = 1024`、`max_num_batched_tokens = 131072`）与同进程的精确检索（每块 1,048,576 篇 × 2,048 条查询，float32 计算）。**显存比例低于惯例的 0.92，是因为检索要与生成同卡常驻**：E5 模型、块缓冲与分数矩阵约需 14 GB。批量上限与并发数照惯例拉满。
- 显存不足时只允许依次改用 `--gpu-memory 0.65`、`--search-query-block 1024`，换新运行名重跑；这两项不影响任何读数，实际取值写进 `inputs.json`。
- 默认路径（可由参数覆盖）：`--data-root` 为此前清点用过的 FlashRAG 数据目录；`--corpus` 为 `$DRZERO_DIR/corpus/wiki-18.jsonl`；`--index-root` 为 `/root/develop/workspace/answer-prior-index`；`--searchr1-train` 候选为 `/root/develop/workspace/models/nq_hotpotqa_train/train.parquet` 与 `$DRZERO_DIR/data/nq_hotpotqa_train/train.parquet`。

**公开/私有边界**

- 公开仓库只放：本协议、入口与工具代码、标准库单测、厂内指南、回传后的汇总记录（经家服核验，不含逐条轨迹）。
- 逐条轨迹、池、文档原文留在厂内；文本包只含汇总与第九节第 10 条的少量样例（公开数据集与维基百科原文的短片段）。
- 不入库：任何凭据、私有路径、回执原件、未公开的规划文档。

**验收**：入口最后一行是一条 JSON：`verdict`、`validity`（第十一节十项）、`gates`（A1、A2、A3a、A3b 的分子、分母、是否通过）、`sigma0`、各文本包分片的路径、字节数与 SHA-256、全包 SHA-256、各阶段用时。

**回传**：`git rev-parse HEAD`；单测输出；入口终端输出（至少最后一行）；文本包全文（一片或按序号多片）。回执正文只写最后一行与是否通过，不摘录包内数字。

**文本包规格**

- 全文只含 ASCII；首行为 `# work3 rspo diag return bundle v1`，随后是 `键: 值` 形式的头部（运行名、提交号、生成时间、判定、分节列表）；每节为
  `===== BEGIN <路径> | bytes=<字节数> | sha256=<原文散列> | canonical_sha256=<规范化散列> =====`、原文、`===== END <路径> =====`。规范化散列对 `.json` 取排序键、紧凑分隔、ASCII 转义后的散列，对 `.jsonl` 逐行同样处理，对其他文本把空白合并后散列，以便粘贴造成的空白变化仍可核验。
- 分节：`rspo_summary.json`（判定、有效性、门槛、全部必报读数）、`inputs.json`（S0 清点、代码指纹、模型与数据散列、参数、σ₀ 定标记录）、`examples.jsonl`（样例）、`s1opt_summary.json`（可选臂，有则附）。
- 全包不超过 90,000 字节时为一个文件 `return_bundle.txt`；超过时按行边界切成 `return_bundle.part<i>of<n>.txt`，每片不超过 90,000 字节（含片头），首行为 `# work3 rspo bundle part <i>/<n> total_bytes=<全包字节数> total_sha256=<全包散列> part_sha256=<本片去掉首行后的散列>`。家服按序号去掉片头、拼接、核对全包散列，再逐节核对。
- S0 不通过时只写 `return_bundle.txt`，内含 `s0_inventory.json` 一节。

## 十四、修订记录

（冻结时为空。）
