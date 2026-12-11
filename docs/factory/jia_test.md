# 厂内运行：甲测试实验（当前 `jia_test_v2`，只跑 G0）

## v2（当前）

v1 的 G0 已判 `UNTESTABLE_G0`（运行 `jia-g0-run1b`，答题率 97.46% < 98%），已收束。v2 换新题、在 G0a 加一轮「收尾作答」，门槛一字不改，只冻结 G0。定义见[冻结协议 v2](../../research/protocols/jia_test_v2.md)，它是 [v1 协议](../../research/protocols/jia_test_v1.md)的增量。

### v2.1 冻结条件

- 四张 H800 全开。跑 `g0` 前**暂停保活训练与常驻检索服务**。启动检查要求每张卡已用显存不超过 1,024 MiB、没有计算进程。
- vLLM 显存默认 **0.65**，不用再加 `--gpu-memory`。v1 第一次在 0.72 下 OOM。
- 正式运行名固定为 **`jia-g0-v2-run1`**，目录已存在即拒绝。**一旦得到判定，不得换名重跑**；技术中断用 `resume`。
- **只跑 G0**：`g1` 在 v2 下拒绝启动（`G1_NOT_FROZEN`），`chain` 也只跑 G0。
- **不开 v3**：v2 判 `UNTESTABLE_G0` 或 `FAIL_G0`，甲即收束。

### v2.2 需要在厂内已有的东西

与 `jia-g0-run1b` 相同：
- 推理环境的 Python（`MV_PYTHON`）；
- Search-R1 v0.3 3B GRPO 检查点；
- e5-base-v2；
- FlashRAG 数据目录：`nq/test`、`nq/train`、`hotpotqa/dev`、`hotpotqa/train` 四个文件，须与 v1 读的逐字节相同，入口会核对散列；
- 与 `rspo-diag-run1` 相同的 wiki-18 语料与 E5 向量。

不需要 Search-R1 训练相关的路径。

### v2.3 第一条命令（只用 CPU，保活运行时也可执行）

```bash
git fetch origin refs/heads/main && git merge --ff-only FETCH_HEAD
git rev-parse HEAD                 # 应等于交付的提交号
export MV_PYTHON=<推理环境的 python>
export WIKI_RSI_ROOT="$PWD/outputs/wiki_rsi"
"$MV_PYTHON" -m unittest discover -s tests -p 'test_jia_*.py'
bash scripts/run_jia_test.sh selftest --out /tmp/jia-v2-selftest
bash scripts/run_jia_test.sh preflight --searchr1-ckpt <与 jia-g0-run1b 相同> --e5 <与 jia-g0-run1b 相同> \
  --data-root <与 jia-g0-run1b 相同> --corpus <与 jia-g0-run1b 相同> --index-root <与 jia-g0-run1b 相同> \
  --out /tmp/jia-v2-preflight.json
```

- 单测应为 OK；`selftest` 最后一行含 `"selftest": "PASS"`，退出码 0。
- `preflight` 不建运行目录，最后一行 JSON 里 `"ok": true` 才往下走。它会报告：
  - 四个数据文件的散列；
  - v1 题集的重建核对；
  - 新题集 E0′、T0′ 每集的可选池大小（`e0_pool`、`t0_pool`）与散列。
- 不是 `"ok": true` 的话，把最后一行与 `/tmp/jia-v2-preflight.json` 全文回传，不要改参数重试。其中 `SET_SHORT`（新题不够）不放宽。
- `"g1_ready": false` 是预期的：v2 不做 G1 的清点。

**可选，只读诊断（D0，只用 CPU，可在保活运行时做）**：对 v1 已有的轨迹做未答分解，只作描述，不改 v1 的任何数字。

```bash
bash scripts/run_jia_test.sh diagnose --run jia-g0-run1b --out /tmp/jia-d0-run1b.json
```

### v2.4 正式运行（暂停保活与常驻检索服务后）

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3
bash scripts/run_jia_test.sh g0 --id jia-g0-v2-run1 <与 preflight 相同的路径参数，去掉 --out>
```

- 看进度：`bash scripts/run_jia_test.sh status --id jia-g0-v2-run1`。
- 中断后接着跑：`bash scripts/run_jia_test.sh resume --id jia-g0-v2-run1`。
- 估计约 25–40 分钟四卡（v1 实测 1,367.7 秒；收尾轮只加在约 2.6% 的 G0a 轨迹上）。
- 预期完成数：
  - G0a：2,000 题 × 64 条，外加少量收尾轮；
  - G0b：2,000 题 × 8 条。

### v2.5 验收与回传

- **退出码**：
  - 0：研究判定（`PASS_G0`、`FAIL_G0`）；
  - 1：`UNTESTABLE_G0`，也是读数，不要重跑；
  - 2：启动前拒绝；
  - 3：阶段失败，用 `resume`；
  - 4：输入清点失败（`INFEASIBLE_G0`，含 `SET_SHORT`、`INPUTS_CHANGED`、`V1_SET_MISMATCH`）。
- **验收**：以退出码 0 或 1 结束；运行目录里有纯 ASCII 的 `return_bundle*.txt`，每片 ≤ 90 KB；没有 `FAILED_*.txt`。
- **回传**（原样粘贴）：
  1. `jia-g0-v2-run1` 的 `return_bundle*.txt`；
  2. 终端最后 50 行；
  3. 若做了 D0，另附 `/tmp/jia-d0-run1b.json` 与它打印的最后一行；
  4. 失败时另附 `incomplete.json`、`FAILED_*.txt` 与 `progress.json`。
- **各判定的下一步**（由家里判读）：
  - `PASS_G0`：等 G1 另行冻结后再开；
  - `UNTESTABLE_G0`、`FAIL_G0`：甲收束，不开 v3；
  - `INFEASIBLE_G0`：如实回报，不放宽。

---

## v1（已收束，以下为存档）

单一入口 `scripts/run_jia_test.sh`。G0 只推理（约半小时四卡，估计）；G0 判 `PASS_G0` 才跑 G1（两臂各 100 步的短对照训练加评测，约 7–12 小时四卡，估计）。`chain` 把两者串成一条命令，可从周五晚无人值守跑到周六。门槛与读数的定义见[冻结协议](../../research/protocols/jia_test_v1.md)。

- **不联网。** 入口设了离线环境变量；训练只记控制台日志，不连任何日志服务。
- **第一条命令是只用 CPU 的 `preflight`，保活训练运行时也可以执行。** 真正占卡的 `g0`、`g1`、`chain` 启动前会检查四张卡是否空闲。
- **协议参数（题集、样本量、门槛、种子、组大小、步数、交互契约、解码参数）全部写死在代码里。** 命令行只有路径、批量参数与显存兜底，没有改样本量、步数或门槛的参数。
- **不改 Search-R1 的任何文件。** G1 用保活所用的那套 Search-R1 代码训练，训练超参取它的 GRPO 脚本，只按协议 2.5 改组大小、每步题数、步数、数据顺序、种子与检查点间隔。

### 一、冻结条件

- 四张 H800 全开。跑 `g0`、`g1`、`chain` 前**暂停保活训练与常驻检索服务**（启动检查要求每张卡已用显存不超过 1,024 MiB、没有计算进程）。G1 会自己在空闲端口拉起一个 Search-R1 检索服务、训练结束后关掉，不用厂内常驻的那个。全部跑完再恢复检索服务与保活训练。
- 运行名须形如 `jia-g0-<小写字母、数字、连字符>`、`jia-g1-<…>`，目录已存在即拒绝启动。正式运行名固定为 `jia-g0-run1`、`jia-g1-run1`。**一旦得到判定（第五节），不得换名重跑**；技术原因中断时用 `resume` 接着跑（自动跳过已完成的阶段与块），代码有改动时入口会拒绝 `resume`。
- 运行盘空闲须 ≥ 30 GiB；G1 训练期间每臂最多同时存 4 个检查点（每个约十余 GB，估计），每臂跑完只留第 100 步的那一个。

### 二、需要在厂内已有的东西

| 名称 | 说明 |
| --- | --- |
| 推理环境的 Python | vLLM 0.8.5.post1 那一个（环境变量 `MV_PYTHON`），与 `mv_diag` 相同 |
| Search-R1 v0.3 3B GRPO | 与 `mv_diag` 试验三相同（`--searchr1-ckpt`；不给时按固定规则查找） |
| e5-base-v2、wiki-18 语料、已存 E5 向量 | 与 `rspo-diag-run1` 相同的 `--e5`、`--corpus`、`--index-root` |
| FlashRAG 数据目录 | 含 `nq/test.jsonl`、`nq/train.jsonl`、`hotpotqa/dev.jsonl`、`hotpotqa/train.jsonl` |
| 保活所用的 Search-R1 代码目录 | `--searchr1-repo`；其中的 GRPO 脚本默认 `<目录>/train_grpo.sh`，不是这个名字时用 `--searchr1-script` 指定保活实际用的那个脚本 |
| 它的 Python | `--searchr1-python`，能导入 verl、ray、vllm、pyarrow |
| 它的训练数据 | `--searchr1-train`，Search-R1 的 `train.parquet`（NQ 与 HotpotQA 训练集） |
| 它的检索服务用的 E5 Flat 索引与语料 | `--retriever-index`、`--retriever-corpus`；检索服务若用单独的环境，用 `--retriever-python` 指定其解释器（需能导入 faiss、uvicorn、fastapi） |

### 三、第一条命令（只用 CPU，保活运行时也可执行）

先拉取并核对提交，再跑单测、自测与 `preflight`：

```bash
git fetch origin refs/heads/main && git merge --ff-only FETCH_HEAD
git rev-parse HEAD                 # 应等于交付的提交号
export MV_PYTHON=<推理环境的 python>
export WIKI_RSI_ROOT="$PWD/outputs/wiki_rsi"
"$MV_PYTHON" -m unittest discover -s tests -p 'test_jia_*.py'
bash scripts/run_jia_test.sh selftest --out /tmp/jia-selftest
bash scripts/run_jia_test.sh preflight --searchr1-ckpt <Search-R1 v0.3 3B> --e5 <e5-base-v2> \
  --data-root <FlashRAG 目录> --corpus <同 rspo-diag-run1> --index-root <同 rspo-diag-run1> \
  --searchr1-repo <保活所用的 Search-R1 目录> --searchr1-python <其解释器> --searchr1-train <其训练数据> \
  --retriever-index <其 E5 Flat 索引> --retriever-corpus <其语料> --out /tmp/jia-preflight.json
```

- 若厂内工作区里仍保留着对 `mv_*.py` 的本地修改，`git merge --ff-only` 会因冲突失败。先按 `docs/factory/mv_diag.md` 文首的修订说明撤销这些本地改动，再拉取。
- 单测应为 OK；`selftest` 最后一行应含 `"selftest": "PASS"`，退出码 0。
- `preflight` 约 5–10 分钟（估计）：建好三个题集并报散列，并在 Search-R1 的解释器里做训练器清点（只导入、不占卡）。不建运行目录。最后一行 JSON 里要同时有 `"ok": true` 与 `"g1_ready": true` 才往下走；`"ok": true` 但 `"g1_ready": false` 时 G0 仍可跑，G1 会判 `INFEASIBLE_G1`，请把整行回传、等家里判断要不要先跑 G0。其他情况把整行回传，不要改参数重试。

### 四、正式运行（暂停保活与常驻检索服务后）

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3
bash scripts/run_jia_test.sh chain --g0-id jia-g0-run1 --g1-id jia-g1-run1 <与 preflight 相同的路径参数，去掉 --out>
```

- G0 判 `PASS_G0` 时自动接 G1，否则停在 G0（这时 `chain` 正常结束，G1 不建目录）。
- 也可分开跑：`g0 --id jia-g0-run1 <路径参数>`；`g1 --id jia-g1-run1 --g0-run jia-g0-run1 <路径参数>`（只有所引用的 G0 运行判 `PASS_G0` 才会启动，否则退出码 2）。
- 中途看进度：`bash scripts/run_jia_test.sh status --id <运行名>`（G1 训练时会显示两臂已记下的步数）。
- 中断后接着跑：`bash scripts/run_jia_test.sh resume --id <运行名>`（进程崩溃时入口外壳会自动接着跑，最多 3 次）。训练阶段中断后，训练器支持续跑时从该臂最近的检查点接着训，不支持时该臂从头训。
- G0 或 G1 评测显存不足（OOM）：换新运行名（如 `jia-g0-run1b`）并加 `--gpu-memory 0.65`（另可加 `--search-query-block 1024`），其余参数不变。

**G1 内部顺序**：清点与数据准备（只用 CPU）→ 拉起检索服务 → 两臂各冒烟 2 步（核对两臂题集一致、包装算出的 GRPO 与 verl 自己的一致）→ 臂 A（GRPO）100 步 → 臂 B（多数票目标）100 步 → 关检索服务 → 两臂第 100 步检查点在验证集上评测 → 判读。

**估计时长（未实测）**

| 步骤 | 显卡 | 估计 | 预期完成数 |
| --- | --- | --- | --- |
| preflight | 不占 | 约 5–10 分钟 | 三个题集各 2,000 题；训练器清点一份 |
| G0 | 四卡 | 约 30–40 分钟 | 2,000 题 × 64 条 = 128,000 条轨迹；2,000 题 × 8 条 = 16,000 条 |
| G1 冒烟 | 四卡 | 约 30 分钟（含检索服务加载） | 两臂各 2 步 |
| G1 训练 | 四卡 | 两臂合计约 5–10 小时 | 两臂各 100 步，每步 128 题 × 8 条 |
| G1 评测 | 四卡 | 约 15–30 分钟 | 2 臂 × 2,000 题 × 17 条 = 68,000 条轨迹 |
| `chain` 合计 | | 约 7–12 小时，可无人值守 | |

时限：G0 4 小时、G1 48 小时；到时停下并写不完整回传包。

### 五、验收与回传

**退出码**：0 研究判定（`PASS_G0`、`FAIL_G0`、`PASS_G1`、`WEAK_G1`、`FAIL_G1`）；1 有效性或可行性不满足（`UNTESTABLE_G0`、`INFEASIBLE_G1`、`INVALID_G1`，**也是读数，不要重跑**）；2 启动前拒绝（显卡忙、目录已存在、代码改了、G0 未通过）；3 阶段失败（有 `FAILED_<阶段>.txt` 与不完整回传包，用 `resume`）；4 输入清点失败（G0 记 `INFEASIBLE_G0`：修好输入后换名重跑）。

**验收**：每个运行以退出码 0 或 1 结束，运行目录里有 `return_bundle.txt`（或分片 `return_bundle.partXofY.txt`），纯 ASCII、每片 ≤ 90 KB；没有 `FAILED_*.txt`。

**回传**（原样粘贴，不要改动）：

1. 两个运行目录各自的 `return_bundle*.txt`（G0 不过时只有 `jia-g0-run1` 的）；
2. `chain` 打印的每行 JSON 与最后一行汇总；
3. 终端最后 50 行；
4. 失败时另附 `incomplete.json`、`FAILED_*.txt` 与 `progress.json`；G1 冒烟或训练失败时再附 `logs/smoke-a.log`、`logs/smoke-b.log`、`logs/train-a.log` 或 `logs/train-b.log` 中出错那个的最后 200 行，以及 `logs/retriever.log` 的最后 50 行；`preflight` 不通过（或 `"g1_ready": false`）时回传其最后一行 JSON 与 `/tmp/jia-preflight.json` 全文（后者含训练器源码摘录，便于家里判断）。

**各判定的下一步**（由家里判读，厂内不用操作）：`PASS_G0` → G1 自动开跑；`FAIL_G0`、`UNTESTABLE_G0` → 甲收束；`PASS_G1` → 另立主表协议（多种子、多问答集）；`WEAK_G1` → 由用户定是否加步数或种子；`FAIL_G1` → 甲收束；`INFEASIBLE_G1` → G1 这周做不了，G0 读数照用；`INVALID_G1` → 修好后续跑或换名重跑。
