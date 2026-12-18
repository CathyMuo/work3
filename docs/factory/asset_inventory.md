# 厂内运行：机器资产只读清点（`asset_inventory`）

下一阶段的方法候选有五条：数学 RLVR、带 Python 工具的数学、代码沙箱、检索服务、Search-R1 训练链。它们各要用到哪些环境、模型和数据，家服需要先拿到厂内现状的清单，才能排期。本步只做一件事：把机器上已有的东西读一遍，整理成两份 JSON（明细与三态表），打成纯 ASCII 文本包回传。

- **只用 CPU，不联网，不占显卡。** 保活训练照常，不用停。
- **只读。** 不启动、不停止任何进程，不改动任何已有文件，不下载任何东西。
- **一条命令完成清点、自动验收和打包。** 预计十几分钟。每个探针都有时限，最坏约一小时。只需回传文本包和终端输出。

## 冻结条件

- **只用 CPU。**
  - 入口以 `nice -n 10` 运行，所有子进程都设 `CUDA_VISIBLE_DEVICES=""`。
  - 显卡信息只经 `nvidia-smi` 的查询命令读取，包括型号、显存、驱动与 CUDA 版本、当前计算进程。不在显卡上建任何上下文。
- **文件只读。** 按格式只读需要的部分：
  - parquet 只读文件尾的元数据，FAISS 索引只读前 37 字节，safetensors 与 `.npy` 只读文件头。
  - jsonl 数行，单个文件不超过 2 GiB，全程合计不超过 8 GiB。
  - 不超过 64 MiB 的数据文件算整份 SHA-256；模型目录只对每个文件的前 1 MiB 算散列。
  - 训练日志只读末尾 4 MiB，只从中取步数与每步耗时，不回传日志原文。
- **进程只看不碰。**
  - 只读 `/proc/<pid>/` 下的 `cmdline`、`stat`、`status`，以及 `exe`、`cwd`、`fd` 三个链接。用途是认出保活训练、Ray、vLLM、SGLang、检索服务，以及它们写的日志。
  - **从不读取进程的环境变量（`environ`）**，不向任何已有进程发信号。
- **脱敏。** 以下内容在写出前一律替换为 `<redacted>`：
  - 命令行和训练脚本里键名像 token、secret、password、api_key、access_key、credential、auth 的参数值；
  - 形如 `hf_…`、`sk-…`、`ghp_…`、`github_pat_…`、`AKIA…` 或 JWT 的值；
  - URL 里的用户名与密码。
- **导入探针。**
  - 选取范围：装了 torch 和训练相关包的环境最多 6 个；再给每个自带 verl 的仓库配一个解释器（优先用正在运行它的那个，其次用同名环境）。合计最多 10 个。
  - 每个探针是一个子进程，只做 `import`：torch、transformers、peft、accelerate、ray、flash_attn、vllm、sglang、verl、`verl.trainer.main_ppo` 等。另外读 verl 配置里的键名。
  - 运行方式：同时最多 3 个，每个限时 300 秒，以 `-I -B` 运行。`HOME`、各类缓存和临时目录都指向输出目录下新建的 `scratch-<随机后缀>/`，结束后整个删除。
  - 不启动训练，不连 Ray 集群，不起任何服务。
- **沙箱探针。**
  - 在一个 fork 出的子进程里依次尝试：建用户命名空间；建网络、IPC、UTS、PID 命名空间；`chroot("/")`；`no_new_privs`；装一个全部放行的 seccomp 过滤器；设 `RLIMIT_NPROC`。
  - 试完立即退出，不挂载，不建文件，不碰网络。
- **写出范围。**
  - 只在 `$WIKI_RSI_ROOT/asset-inventory/` 下写 `inventory.json`、`readiness.json` 和 `return_bundle*.txt`。
  - 运行期间另有新建的临时子目录 `scratch-<随机后缀>/`，结束时删除。
  - 重跑时覆盖这些文件，不碰别的文件。输出目录里若有本工具不会写的文件，入口拒绝运行（退出码 2）。
- **不加载模型，不算任何得分。** 入口设了离线环境变量，包括 `HF_HUB_OFFLINE=1`、`HF_DATASETS_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`、`VLLM_NO_USAGE_STATS=1`、`DO_NOT_TRACK=1`、`RAY_USAGE_STATS_ENABLED=0`、`WANDB_MODE=disabled`。

## 执行

在 Work3 仓库根目录：

```bash
git fetch origin refs/heads/main && git merge --ff-only FETCH_HEAD
git rev-parse HEAD                       # 应等于交付的提交号

export ASSET_PYTHON=<推理环境的 python>    # 清点本身只用标准库；带 pyarrow 时会顺带复核 parquet 行数
export WIKI_RSI_ROOT="$PWD/outputs/wiki_rsi"

# 0. 单元测试（CPU，几秒）：应为 OK，共 33 项
"$ASSET_PYTHON" -m unittest discover -s tests -p 'test_asset_*.py'

# 1. 自测（CPU，几秒）：在临时目录里造一台假机器清点一遍，最后一行应含 "selftest": "PASS"
bash scripts/run_asset_inventory.sh selftest

# 2. 清点、验收并打包（CPU）：最后一行应含 "verdict": "PASS"
bash scripts/run_asset_inventory.sh run
```

工作区不在 `/root/develop/workspace`，或者模型和数据放在别的盘，请看文末「路径与预想不同时」，补上参数再跑第 2 步。

### 这一步做什么

1. **找东西。** 依次扫描以下扫描根，每个最多 5 分钟：
   - 工作区（默认 `/root/develop/workspace`，深度 4）；
   - 本仓库（深度 4）；
   - `$WIKI_RSI_ROOT`（深度 3）；
   - `~/.cache/huggingface`（深度 5）；
   - `--drzero` 与 `--scan-root` 给出的目录。

   扫描时跟随目录链接。按名字认出以下几类：
   - 模型目录：有 `config.json` 和权重文件；
   - LoRA 适配器；
   - `global_step_N` 检查点；
   - 21 类数据（见下表的 `data`）。
2. **找环境。** 找到的解释器来自四处：conda 安装目录下的环境、`~/.conda/environments.txt` 里登记的环境、正在运行的训练进程所用的解释器、系统 Python。对每个解释器读出版本和 48 个关键包的版本，读法是 `importlib.metadata`，不导入这些包。
3. **看进程与保活。**
   - 认出 verl 驱动、Ray、vLLM、SGLang、检索服务、torchrun 和训练脚本这几类进程。
   - 对正在运行的 verl 训练，报告它的解释器、仓库、工作目录、Hydra 参数（脱敏），以及参数里的路径是否存在。
   - 顺着标准输出和 `tee` 找到它的日志，读出最新步与每步耗时（`timing_s/step`）。
4. **导入探针与沙箱探针。** 见「冻结条件」。
5. **三态表。** 按下节的规则，把五条候选和 ALFWorld 环境逐项判为 `available`（可用）、`missing`（缺失）或 `unknown`（未知），写进 `readiness.json`。
6. **自动验收。** 两项都为真才判 `PASS`：

   | 检查名 | 含义 |
   | --- | --- |
   | `probes_without_error` | 没有任何一个探针抛出异常（`inventory.json` 的 `errors` 为空） |
   | `bundle_parts_within_limit` | 文本包每一块都不超过 90,000 字节 |

   三态表不参与验收：缺东西不是失败，照样回传。
7. **打包。** 把 `readiness.json` 和 `inventory.json` 打成文本包 `return_bundle.txt`。
   - 格式与 RSPO 诊断的回传包相同，第一行是 `# work3 rspo diag return bundle v1`，包头 `experiment: asset_inventory`。
   - 每段带体积、原文校验值和规范化校验值。
   - 超过 90,000 字节时自动按行切成 `return_bundle.part1ofN.txt` 至 `return_bundle.partNofN.txt`。

### `inventory.json` 的字段

| 字段 | 内容 |
| --- | --- |
| `schema` | `work3-asset-inventory-v1` |
| `started_utc`、`finished_utc`、`total_seconds`、`seconds` | 起止时间、总耗时、各探针耗时 |
| `errors` | 抛出异常的探针：名称、报错与最后几行调用栈 |
| `code` | 本仓库的提交号、分支、已跟踪文件中有改动的个数与样例、代码指纹（下列五个文件逐个算 SHA-256 后再合成：入口脚本、`asset_formats.py`、`asset_inventory.py`、`rspo_bundle.py`、`wiki_rsi_progress.py`） |
| `system` | 内核、发行版、CPU 数与本进程可用的 CPU 数、cgroup 限额、内存、负载、是否在容器里、CUDA 工具包版本 |
| `gpus` | 驱动与 CUDA 版本；每张卡的型号、显存、已用显存、利用率、功率与功率上限，以及卡上的计算进程。只报告，不作停止判据 |
| `processes` | 训练相关进程：pid、角色、运行时长、可执行文件、工作目录、脱敏后的命令行、所占显存 |
| `keepalive` | 正在运行的 verl 训练：解释器、仓库、工作目录、脱敏后的参数、参数里的路径是否存在、日志位置与步数、每步耗时（条数、中位数、最近值）、检查点目录与最新步 |
| `disks` | 各挂载点的总量与空闲。另报五处路径各在哪块盘、空闲多少：`$WIKI_RSI_ROOT`、工作区、本仓库、`/tmp`、`/dev/shm` |
| `listing` | 列出六处目录下一层的名字、类型、链接目标、是否挂载点：`/`、`/data`、`/mnt`、`/root`、`/root/develop` 与工作区 |
| `interpreters` | 每个解释器：来源、版本、安装前缀、48 个关键包的版本（verl、SGLang、vLLM、torch、transformers、peft、flash-attn、ray、faiss、alfworld 等） |
| `scan` | 每个扫描根：深度、条目数、是否截断及原因、报错数、耗时 |
| `models` | 每个模型目录：名称、结构、层数、参数量、dtype、体积、分词器与对话模板是否齐全、散列前缀。另列 22 个常用模型各在哪里，以及 Search-R1 检查点与求解器检查点 |
| `adapters` | LoRA 适配器：秩、alpha、目标模块、基座、体积、散列前缀 |
| `checkpoints` | `global_step_N` 目录分组：步数个数、最新步 |
| `data` | 21 类数据各自命中的文件或目录。文件报体积、行数（parquet 读文件尾，jsonl 数行）、列名、FAISS 头（维度、条数、度量）、散列前缀；目录按划分（train、test 等）与子目录汇总文件数、体积和行数，ALFWorld 另数 `game.tw-pddl` 的个数 |
| `repos` | 工作区下的仓库：提交号与提交时间、已跟踪文件中有改动的个数、是否自带 verl 及其版本、是否带 Search-R1、检索服务脚本、训练与检索启动脚本里的参数（脱敏）及其中路径是否存在、最新几份日志的步数与每步耗时 |
| `imports` | 每个导入探针：解释器、仓库、各模块能否导入、版本、耗时、报错，torch 编译所用的 CUDA 与 cuDNN 版本；verl 配置里出现的关键键名（如 `multi_turn`、`lora_rank`、`tool_config_path`），以及 `tools`、`reward_score`、`rollout` 下的模块名。用了 `--skip-imports` 时为 `null` |
| `sandbox` | 内核、uid、能力位、`NoNewPrivs`、`Seccomp`、AppArmor、命名空间上限，以及六步各自成功与否、报错和耗时、可用 CPU 数 |

`data` 的 21 类：
- 数学：RLVR-MATH、RLVR-IFeval、MATH、GSM8K、MATH-500、AIME、AMC、其他 RL 数学集。
- 代码：CodeContests、HumanEval、MBPP、LiveCodeBench、其他 RL 代码集。
- 智能体：ALFWorld、WebShop、工具调用数据。
- 检索：wiki-18 语料、E5 FAISS 索引、已存的 E5 向量。
- 问答：`nq_hotpotqa_train` 与 FlashRAG 数据目录。

### 三态规则（`readiness.json`）

- **项与组。** 每项三种状态。一组的各项都可用，组才可用；有一项缺失，组即缺失；其余情况记未知。
- **缺失与未知的分界。**
  - 「没找到」只有在所有扫描根都没有截断时才记缺失，否则记未知。
  - 探针没跑成时，依赖它的项记未知，例如没有 `nvidia-smi`、导入探针被跳过或出错、沙箱探针没有结果。
- **另外两张表。** `readiness.json` 另有 `models`（22 个常用模型各自的状态）和 `data`（21 类数据各自的状态）。

| 组 | 项 | 判为可用的条件 |
| --- | --- | --- |
| `shared` | `gpus_4x80g` | 至少 4 张显存 ≥ 79,000 MiB 的卡 |
| | `run_disk_100g` | `$WIKI_RSI_ROOT` 所在盘空闲 ≥ 100 GiB |
| | `cpus_64` | 本进程可用的 CPU ≥ 64 个 |
| | `inference_env_vllm` | 有装了 vllm 的环境，且它的导入探针（若有）没有失败 |
| | `engine_env_peft` | 有装了 torch、peft 且 transformers ≥ 4.56 的环境 |
| | `verl_chain_imports` | 某个导入探针里 `verl.trainer.main_ppo`、torch、ray 都能导入，且 vllm 或 sglang 能导入 |
| `math_rlvr` | `train_data` | 找到 RLVR-MATH；没有时，找到 MATH、GSM8K 或其他 RL 数学集也算，证据里写明替代品 |
| | `eval_sets` | MATH-500、AIME、AMC、GSM8K、MATH 至少一个；缺的列在 `needs` |
| | `trainer` | verl 链可导入，或有上面的 peft 环境 |
| | `policy_models` | 以下任一：Qwen2.5-3B/7B（Instruct 或 Base）、Qwen2.5-Math-7B、Qwen3-4B、Qwen3-4B-Base、Qwen3-8B |
| `math_tir` | `sandbox` | 沙箱前五步（用户命名空间、其他命名空间、chroot、`no_new_privs`、seccomp）全部成功；`RLIMIT_NPROC` 只报告 |
| | `multi_turn_trainer` | 可导入的 verl 带 `tools` 模块，且配置里有 `multi_turn` |
| | `train_data` | 同 `math_rlvr.train_data` |
| `code` | `sandbox` | 同上 |
| | `train_data` | CodeContests 的 39 个训练分片都在 |
| | `eval_sets` | HumanEval、MBPP、LiveCodeBench 至少一个 |
| | `cpus` | 同 `cpus_64` |
| `search` | `server_code` | 某个仓库里有检索服务脚本（`retrieval_server.py` 一类） |
| | `corpus` | 找到 wiki-18 语料 |
| | `index` | 找到 E5 FAISS 索引且读出了条数，或找到已存的 E5 向量；索引文件在、文件头读不出时记未知 |
| | `encoder` | 找到 e5-base-v2 |
| | `retriever_env` | 有同时装了 faiss、fastapi、uvicorn 的环境 |
| `searchr1_chain` | `repo` | 工作区里有自带 verl 的仓库 |
| | `imports` | 以这类仓库为导入路径的探针通过，条件同 `verl_chain_imports` |
| | `train_data` | 找到 `nq_hotpotqa_train` 的 parquet，或训练脚本引用的 `train_files` 存在 |
| | `base_model` | Qwen2.5-3B 或 7B（Base 或 Instruct）任一 |
| | `keepalive` | 有正在运行的 verl 训练；没有在跑时记未知，不记缺失 |
| `agent_env` | `alfworld_data` | 找到 ALFWorld 数据，且其中有 `game.tw-pddl` |
| | `alfworld_env` | 有同时装了 alfworld、textworld 的环境 |

每项带 `evidence`（找到了什么，至多 8 条）与 `needs`（缺什么）。

### 预期输出

第 2 步终端只有一行 JSON，格式如下，数值以实际为准：

```text
{"verdict": "PASS", "checks": {"probes_without_error": true, "bundle_parts_within_limit": true}, "groups": {"shared": "<三态>", "math_rlvr": "<三态>", "math_tir": "<三态>", "code": "<三态>", "search": "<三态>", "searchr1_chain": "<三态>", "agent_env": "<三态>"}, "errors": [], "bundle": ["<WIKI_RSI_ROOT>/asset-inventory/return_bundle.txt"], "bundle_sha256": "<64 位十六进制>", "inventory_bytes": <字节数>, "seconds": <秒数>}
```

- 文本包包头的 `verdict` 与终端这一行一致。包头的 `head` 是本仓库提交号，`fingerprint` 是代码指纹。
- `groups` 里出现 `missing` 或 `unknown` 都不是失败。

## 验收

| 情况 | 处理 |
| --- | --- |
| `verdict` 为 `PASS`，退出码 0 | 按下节回传 |
| `verdict` 为 `FAIL`，退出码 1 | 文本包照样写出，包头标为 `FAIL`。原样回传最后一行和全部文本包，`inventory.json` 的 `errors` 里有出错的探针与调用栈 |
| 退出码 2 | 参数写错，或 `--out` 指向一个文件、一个装着别的东西的目录。请核对命令，换一个空目录 |
| 单测或自测不是 OK、PASS | 停下，回传完整输出与 `git rev-parse HEAD`，不要跑第 2 步 |
| 其他报错 | 回传完整报错与 `git rev-parse HEAD` |

## 回传

- `outputs/wiki_rsi/asset-inventory/` 下全部 `return_bundle*.txt` 的全文。分块时每块都要，请从第一行到最后一行整份粘贴，不删改、不截断。粘贴造成的换行和首尾空白变化不要紧，家服按规范化校验值核对。
- 第 0、1、2 步的终端输出，以及 `git rev-parse HEAD`。

数字都在包里，回执正文不必再摘录。模型和数据文件本身不用回传。

## 路径与预想不同时

| 情况 | 做法（加在第 2 步的命令后面） |
| --- | --- |
| 工作区不在 `/root/develop/workspace` | `--workspace <工作区目录>` |
| Dr. Zero 仓库不在工作区下 | `--drzero <仓库目录>` |
| 模型或数据放在别的盘（如 `/data`） | `--scan-root <目录>`，可重复；默认深度 4，要更深写成 `<目录>:6` |
| 某个 Python 环境没被找到 | `--python <解释器路径>`，可重复 |
| 某个仓库没被找到 | `--repo <仓库目录>`，可重复 |
| `scan.roots` 里某项 `truncated` 为 `seconds` | 加 `--root-seconds 900` 重跑 |
| 导入探针超时 | 加 `--import-timeout 600` 重跑 |
| 导入探针本身出问题，想先看文件 | 加 `--skip-imports`；三态表里依赖导入的项会记未知 |

重跑会覆盖上一次的输出，回传以最后一次为准。几次都跑了的，请把每次的命令和最后一行都附上。

## 尚未在厂内验证的部分

自测造的假机器覆盖了扫描、格式读取、进程与保活识别、脱敏、三态规则和打包。下列几项只在真实机器上才能确认，本次运行是第一次：
- `nvidia-smi` 在 H800 上的输出解析；
- 真实 conda 环境的发现，以及 verl、vLLM、SGLang 的真实导入；
- 容器内沙箱各步是否被允许；
- 真实 FAISS 索引文件头的读法；
- 真实 parquet 文件尾的读法。推理环境带 pyarrow 时，`data` 里每个 parquet 会多一个 `rows_pyarrow` 作对照。

读数与预想不符时，照样回传，家服据此修正。

## 之后

清点结果回来后，家服按三态表定下第一批候选并发布实验入口与指南。那些步骤才需要四卡并暂停保活，现在不用准备。缺的模型或数据也等那时一并给出来源与校验值，现在不用下载。
