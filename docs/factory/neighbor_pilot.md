# HellaSwag 相邻干扰校正首试 · 厂内离线指南

**排期更新（2026-12-29）。** 本案为共享 KV 首试的备选，待收到启用通知后再上四卡。 [共享 KV 指南](kv_pilot.md)

按[冻结协议](../../research/protocols/neighbor_pilot_v1.md)执行。版本以随本指南发布且由交接消息核验的完整 40 位提交号为准。运行时 `version.json` 记录 HEAD、代码与协议摘要、库版本。首试只训练轻量选择器，预估占用四张 H800 约 2.88 小时，实际以回传为准。

## 1. 从仓库根目录开始

快进后核对 `git rev-parse HEAD` 与本轮交接号相同，`git status --short` 中相关脚本、实现、协议均应干净。此后离线。

```bash
git pull --ff-only origin main
git rev-parse HEAD
git status --short
bash scripts/run_neighbor_pilot.sh --selftest
python3 -B -m unittest discover -s tests -p 'test_neighbor_pilot*.py' -q
```

代码与协议定版于 `0ad78a7e7895d63d3915cac86f4b1581937b9689`。拉取后，HEAD 应与交接消息的公开发布号一致。下面的命令可复核定版时已有的脚本、实现和协议字节。

```bash
git diff --exit-code --diff-filter=DMRTUXB 0ad78a7e7895d63d3915cac86f4b1581937b9689 HEAD -- scripts/run_neighbor_pilot.sh work3/ research/protocols/neighbor_pilot_v1.md
```

默认无参数等价于 CPU 自检，预期退出 0。生产需已有可运行的 PyTorch CUDA、Transformers、safetensors 和本地模型。默认使用 `python3`，也可将 `NEIGHBOR_PYTHON` 设为已有解释器的绝对路径。自检与单测只用标准库。资产路径由运行者指定，均可为绝对路径。脚本可从任意工作目录按实际路径启动，数据相对路径以启动目录为准。

## 2. 核对资产与历史

- `DATA` 指向已存 FlashRAG 数据根目录。训练文件 `hellaswag/train.jsonl`，每行 JSON 对象。支持顶层或 metadata 中的 `ctx/context/question`、`endings/choices/options` 四项数组或 A–D 键字典，另接受按 A–D 标注的 label/text 选项对象。结尾已渲染在 question 时须为协议规定的可逆四行。原始 HellaSwag 训练 JSONL 也可直接指定。保留可用的 `source_id/activity_label`。标签可用 `label/answer/answerKey/golden_answers/answer_text`，多个值均须指向同一结尾。原始数字 0–3，若有可核实的 1–4 来源说明，首次启动前明确用 `--index-base 1`。严禁试两次择优。材料只有不可逆拼接、重复选项或无标签时停报。
- `--excluded` 依次传 MMLU、ARC、OpenBookQA 三个独立的完整测试 JSONL，用于排重和计数。只读题面和选项字段用于建键。正式排重还支持嵌套 `question.stem/choices`、选项 text 字段、两项及以上的数组、已有 `text` 规范题键清单（上下文后逐行列排序结尾）。需核实来源与完整性，程序核三份内容不同，不会从文件名推断 ARC 版本。
- 核实 HellaSwag 始终只做过目录清点时，`--inventory-only` 指向原清点产物 `inventory.json`，需要 `meta.run=claim-cert-b1-inventory`、完整 root 清单中的 hellaswag 和 train.jsonl 及足够的目录字节数。这个选项表示运行者已经核过历史。若存在任何训练、判分或模型采样，改用 `--history 旧题.jsonl`，多份重复该参数。可直接提供旧题原始记录，格式同排重键，保留 source_id 和上下文，允许把有曝光风险的整批题都列入。无法核实、缺历史清单或仅有不可回查的编号时停止。
- `MODEL` 指向完整 Qwen2.5-7B-Instruct 目录，含权重、配置、分词器与聊天模板。程序核 qwen2、隐藏维 3584、28 层和 safetensors，并计算已识别资产的内容散列。模型变体须据本地来源核对。首试要求新目录，禁止覆盖或把上次输出拼入新批。

## 3. 一次执行

确认上项通过，暂停四卡保活训练，核 GPU 空闲。先设置实际 `DATA`、`MODEL`、`INVENTORY`，以及指向尚不存在目录的 `OUT`。下例适用于已确认仅清点的记录，日志与运行目录留在厂内。模型和所有数据都由本地文件加载。

```bash
bash scripts/run_neighbor_pilot.sh --run \
  --train "${DATA:?}/hellaswag/train.jsonl" --index-base 0 \
  --model "${MODEL:?}" --inventory-only "${INVENTORY:?}" \
  --excluded "$DATA/mmlu/test.jsonl" "$DATA/arc/test.jsonl" "$DATA/openbookqa/test.jsonl" \
  --out "${OUT:?}"
```

默认可见卡为 0、1、2、3。若已有 CUDA_VISIBLE_DEVICES，须恰好暴露四卡。每卡取一个不重复题分片并跨阶段驻留，显存上限比例 0.92。程序按资产散列、建簇、拟合区采集及批量检查、调参区采集、小头拟合和锁定、规划采集与裁决条件检查、获准才采集裁决的顺序自动执行。生产未启动时保持资产与版本固定。进程结束核四卡释放，恢复保活。

| 阶段 | 独立题数 | 逻辑呈现 | 验收 |
|---|---:|---:|---|
| 拟合 | 4,096 | 147,456 | 四卡各另做 4 条单条核对，最大中心分差 ≤ 0.5 |
| 调参 | 512 | 18,432 | 7 个可学臂 × 2 个学习率 × 3 种子，锁 16 臂与 B |
| 规划 | 512 | 18,432 | 1,536 条题种子回传，OPEN_JUDGE 才继续 |
| 裁决 | 2,048 | 73,728 | 6,144 条题种子回传，每臂分母相同 |

规划通过时总计 258,048 次逻辑呈现，前提不足止于 184,320 次。各臂每题每种子只消费四次，共用相同排列的物理前向，物理数与逻辑数之差为复用。退出 0 表示完成协议流程，具体去向读 metrics 的 decision。规划 PREMISE_FAILED 正常收束。裁决可能为 PREMISE_FAILED、HARM、UNDERPOWERED、PRIORITY、INCONCLUSIVE。U 为高干扰、B 错且真项至少一行胜出的交集，机会线 0.02。优先继续还要求功效达 0.80、主差和去方向差均正、高干扰层优势达标。测量或机会不确定标记须随结果回传。

## 4. 回传和恢复

每次先报提交号、退出码、末个阶段、用时、输入核对与 GPU 释放情况。回传所有已完成的 `return_plan/` 和 `return_judge/`，异常另回 `return_stop/`。各目录完整保留 `index.json` 和全部 `part-*.txt`，按索引顺序原字节拼接，核对每块及整体字节和 SHA-256，再按 base64、gzip 解码为 JSON。每块最多 80 KiB。分块内容勿加入换行或改写空格。

- 包内含版本、资产、划分与题键摘要、四卡抽核、成本、事件、配置择优及权重散列。逐题行含匿名簇键、种子、三池各行排列与按内容编号重排的四中心分、前二、方向偏移、高干扰标记、金标和各臂选择、得分及翻转。指标含分子分母、配对区间、分层与功效，分层臂数组按正确、本法改对、本法改错计数。
- 原题、模型、选择器权重 `heads-*.pt`、逐卡原始四分数 `阶段-卡号.jsonl`、本地日志留厂。异常在 `failure.log` 查原因，回传包仅放定位和日志摘要，必要时另附脱敏诊断。若不支持功率读取，记录采样缺失。
- 退出 1 表示运行错误，2 表示命令参数错误。旧目录拒绝启动，既有文件保留。参数错误、目录无法创建或硬中断可能来不及打包，此时回传脱敏终端错误及已有完整包。先核实原因，保留原目录及已完成分片。技术故障修复后按原冻结版本和相同资产，从全新目录整轮重启。已得研究结论的批次按协议收束。
