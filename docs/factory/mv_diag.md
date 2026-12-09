# 厂内运行：多数票诊断（`mv_diag_v1`，试验零、一、三）

单一入口 `scripts/run_mv_diag.sh`。三个试验互不依赖，各有运行名、判定与回传包；`chain` 按 零 → 一 → 三 连跑，前一个读到什么、甚至失败，都接着跑下一个。门槛与读数的定义见[冻结协议](../../research/protocols/mv_diag_v1.md)。

- **只推理，不联网。** 试验一只在找不到 C1 第一阶段适配器时才补训约 30 分钟（四卡）。
- **第一条命令是只用 CPU 的 `preflight`，保活训练运行时也可以执行。** 真正占卡的 `t1`、`t3` 启动前会检查四张卡是否空闲。
- **协议参数（样本量、门槛、种子、提示与交互契约、解码参数）全部写死在代码里。** 命令行只有路径、批量参数与显存兜底（`--gpu-memory 0.65`、`--search-query-block 1024`），没有改样本量或门槛的参数。

> **修订说明（2026-12-09）**：读取 JSON 行时，`splitlines()` 会在 U+0085、U+2028、U+2029 处把记录从字符串中间切开（`mv-t3-run1` 崩溃的原因）。这个修复已进入公开 `main`：`mv_core.json_lines` 只按 `"\n"` 切行，`read_chunk` 与各处行解析都改用它，并加了回归单测 `tests/test_mv_lines.py`。只改读取，不改任何协议数字、门槛、种子、提示，也不改已得到的三个判定（`mv-t3-run1b` 仍为 `FAIL_T3`）。**厂内如已有本地修改，以公开版为准**：拉取前先撤销本地改动，即 `git checkout -- work3/mv_core.py work3/mv_diag.py work3/mv_t1.py work3/mv_t3.py`，再按第三节拉取。

## 一、冻结条件

- 四张 H800 全开。跑 `t1`、`t3`（或 `chain`）前暂停保活训练与 GPU 0 上的检索服务（启动检查要求每张卡已用显存不超过 1,024 MiB、没有计算进程）；跑完先拉起检索服务，再拉起训练。
- 入口设了离线环境变量（`HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`、`VLLM_NO_USAGE_STATS=1`、`DO_NOT_TRACK=1` 等），不下载任何东西。
- 运行名须形如 `mv-t0-<小写字母、数字、连字符>`（试验一、三分别为 `mv-t1-`、`mv-t3-`），目录已存在即拒绝启动。正式运行名固定为 `mv-t0-run1`、`mv-t1-run1`、`mv-t3-run1`。**一旦得到判定（第五节），不得换名重跑**；技术原因中断时用 `resume` 接着跑（自动跳过已完成的阶段与块），代码有改动时入口会拒绝 `resume`。
- 运行盘空闲须 ≥ 30 GiB（试验一的合并权重约 6 GB）。

## 二、需要在厂内已有的东西

| 名称 | 说明 |
| --- | --- |
| `rspo-diag-run1` 运行目录 | 试验零只读其中 `plan-s1-*.json`、`traj-s1-*.jsonl`、`plan-s1opt-*.json`、`traj-s1opt-*.jsonl` |
| C1 的 `math.parquet` 与 `bundle_r2.json` | 持续 RLVR 那一轮用过的同两份（parquet 的 SHA-256 会被核对） |
| Qwen2.5-3B-Instruct | 与 C1 相同的本地目录 |
| C1 第一阶段适配器 | `$WIKI_RSI_ROOT/continual-c1-20261123-r2/stage_a_adapter/`；不在也行，入口会用 C1 环境补训 |
| C1 环境的 Python | transformers 4.56.2、peft 0.17.1；只在补训时用（`--continual-python` 或环境变量 `CONTINUAL_PYTHON`） |
| 推理环境的 Python | vLLM 0.8.5.post1 那一个（环境变量 `MV_PYTHON`），需能导入 vllm、transformers、pyarrow、numpy |
| Qwen3-4B、e5-base-v2、Search-R1 v0.3 3B GRPO | 与 `rspo-diag-run1` 相同；Search-R1 不给路径时按固定规则查找 |
| FlashRAG 数据目录 | 含 `nq/test.jsonl`、`triviaqa/test.jsonl`、`hotpotqa/dev.jsonl` |
| wiki-18 语料、语料准备产物与已存 E5 向量 | 与 `rspo-diag-run1` 相同的 `--corpus`、`--index-root`；`$WIKI_RSI_ROOT/answer-prior-prepare/` 须为 `READY` |

## 三、第一条命令（只用 CPU，保活运行时也可执行）

先拉取并核对提交，再跑单测、自测与 `preflight`：

```bash
git fetch origin refs/heads/main && git merge --ff-only FETCH_HEAD
git rev-parse HEAD                 # 应等于交付的提交号
export MV_PYTHON=<推理环境的 python>
export CONTINUAL_PYTHON=<C1 环境的 python>
export WIKI_RSI_ROOT="$PWD/outputs/wiki_rsi"
"$MV_PYTHON" -m unittest discover -s tests -p 'test_mv_*.py'
bash scripts/run_mv_diag.sh selftest --out /tmp/mv-selftest
bash scripts/run_mv_diag.sh preflight \
  --rspo-run "$WIKI_RSI_ROOT/rspo-diag-run1" \
  --model <Qwen2.5-3B-Instruct 目录> --math-parquet <C1 的 math.parquet> --bundle <C1 的 bundle_r2.json> \
  --policy <Qwen3-4B 目录> --searchr1-ckpt <Search-R1 v0.3 3B 目录> --e5 <e5-base-v2 目录> \
  --data-root <FlashRAG 数据目录> --corpus <与 rspo-diag-run1 相同> --index-root <与 rspo-diag-run1 相同> \
  --out /tmp/mv-preflight.json
```

- 单测应为 OK；`selftest` 最后一行应含 `"selftest": "PASS"`，退出码 0。
- `preflight` 约数分钟（试验三的抽样与干扰项挑选、2,000 篇段落的恒等自检、试验一的题集重建都在这里做一遍），不建运行目录。最后一行 JSON 里 `"ok": true` 才往下走；不是的话把整行回传，不要改参数重试。它会顺带报告显卡是否空闲，但只报告、不拒绝。

## 四、正式运行（暂停保活后）

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3
bash scripts/run_mv_diag.sh chain --t0-id mv-t0-run1 --t1-id mv-t1-run1 --t3-id mv-t3-run1 <与 preflight 相同的路径参数>
```

- 也可分开跑：`t0 --id mv-t0-run1 --rspo-run ...`、`t1 --id mv-t1-run1 --model ... --math-parquet ... --bundle ...`、`t3 --id mv-t3-run1 --policy ... --searchr1-ckpt ... --e5 ... --data-root ... --corpus ... --index-root ...`。
- 中途看进度：`bash scripts/run_mv_diag.sh status --id <运行名>`。
- 中断后接着跑：`bash scripts/run_mv_diag.sh resume --id <运行名>`（进程崩溃时入口外壳会自动接着跑，最多 3 次）。
- 显存不足（OOM）：换新运行名（如 `mv-t3-run1b`）并加 `--gpu-memory 0.65`（试验三另可加 `--search-query-block 1024`），其余参数不变。

**估计时长（未实测）**

| 试验 | 显卡 | 估计 | 预期完成数 |
| --- | --- | --- | --- |
| 零 | 不占 | 约 10 分钟 | 读 20,000 条轨迹记录 |
| 一 | 四卡 | 约 1–1.5 小时；需补训时约 1.5–2 小时 | 2 个模型 × 1,000 题 × 64 条 = 128,000 条样本，至多 128,000 次置信度追问；V-merge 1,024 条 |
| 三 | 四卡 | 约 3–4 小时 | 2 个智能体 × 6,000 题 × 22 条 = 264,000 条轨迹 |
| `chain` 合计 | | 约 4.5–6 小时，可无人值守 | |

时限：零 30 分钟、一 4 小时、三 8 小时；到时停下并写不完整回传包。

## 五、验收与回传

**退出码**：0 研究判定（`PASS_*`、`FAIL_*`、`STOP_PROMPT_T3`）；1 有效性或可行性不满足（`INVALID_*`、`INFEASIBLE_*`、`UNTESTABLE_*`，**也是读数，不要重跑**）；2 启动前拒绝（显卡忙、目录已存在、代码改了）；3 阶段失败（有 `FAILED_<阶段>.txt` 与不完整回传包，用 `resume`）；4 输入清点失败。

**验收**：每个运行以退出码 0 或 1 结束，运行目录里有 `return_bundle.txt`（或分片 `return_bundle.partXofY.txt`），纯 ASCII、每片 ≤ 90 KB；没有 `FAILED_*.txt`。

**回传**（原样粘贴，不要改动）：

1. 三个运行目录各自的 `return_bundle*.txt`；
2. `chain` 打印的每行 JSON 与最后一行汇总；
3. 终端最后 50 行；
4. 失败时另附 `incomplete.json`、`FAILED_*.txt` 与 `progress.json`；`preflight` 不通过时回传其最后一行 JSON。

**各判定的下一步**（由家服判读，厂内不用操作）：零 `PASS_T0` → Search-R1 一侧作第二测试台；一 `PASS_T1` → 准备试验二（短训），其余 → 试验二取消；三 `PASS_T3` → 空位三保留为接替，`FAIL_T3`、`STOP_PROMPT_T3`、`UNTESTABLE_T3` → 空位三收束。
