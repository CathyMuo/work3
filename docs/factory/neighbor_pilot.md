# HellaSwag 相邻干扰校正首试 · 厂内离线指南

**12 月 31 日 · #106 已完成，当前只补核记录。** 运行提交 `03d640376e16f03aa68f205875e60333c1aeb61d`。规划 `OPEN_JUDGE`，裁决 `INCONCLUSIVE`。本法相对锁定对照多答对 2/6,144，相对去方向消融少答对 14/6,144，高干扰层净少 17/1,563。首试到此结束。保持保活和检索运行，以下补核完成即停。 [判定依据](../../research/DECISION_LOG.md#2026-12-31--相邻干扰首试复核)

## 本轮只核旧记录

在仓库根目录执行第一条命令。可直接在原来的独立检出中查看新指南，保留本地修改、暂存和实验输出。

```bash
git status --short --branch
```

收到本轮指南发布号后，将 `GUIDE_COMMIT` 设为交接的完整 40 位发布号，获取公开 main。命令失败或发布号不同即停。核对成功后仅查看新指南，随后离线。原运行提交与指南更新提交分别核对。

```bash
git fetch --no-tags origin main &&
fetched="$(git rev-parse FETCH_HEAD)" &&
test "$fetched" = "${GUIDE_COMMIT:?}" &&
git show FETCH_HEAD:docs/factory/neighbor_pilot.md
```

在原运行检出中使用下面的默认目录，或将 `OLD_OUT` 指向那次运行目录。只读三个元数据文件，按冻结程序写盘顺序拼接原字节，与两个校验通过的回传包重建的联合摘要比对。用系统 Python 3 即可。缺文件或不匹配时先核对目录，仍有差异就停报，保留原件。

```bash
OLD_OUT="${OLD_OUT:-outputs/neighbor-pilot-01}"
python3 -I -B - "$OLD_OUT" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
parts = []
for name in ("version.json", "assets.json", "manifest.json"):
    try:
        parts.append((root / name).read_bytes())
    except OSError:
        raise SystemExit(f"缺少或无法读取 {name}")
if hashlib.sha256(b"".join(parts)).hexdigest() != "1bacb45c1abd0a42b5efa801121a71c9ac8087d17c0b16a7d1ed2f7ce3759ca1":
    raise SystemExit("元数据与本次回传不一致，请核对原运行目录")
version, assets, manifest = map(json.loads, parts)
print("运行元数据一致", version["commit"])
print("仅供厂内比对模型", assets["model"]["sha256"])
print("仅供厂内比对 ARC", assets["excluded"][1]["sha256"])
print("三集去重数", manifest["formal_unique"], "四区", manifest["split"]["counts"])
PY
```

预期退出 0，显示原运行提交、三集去重数 13,936 / 3,548 / 500 和四区 4,096 / 512 / 512 / 2,048。程序核到的是运行记录。再据当时的材料补以下三点。

1. 用原无卡输出 `assets.model.sha256` 与上面的模型摘要逐字比较。原摘要转述的尾八位有一位差异。只回一致、不同或原记录缺失。若不同，补该字段原值和当时是否切换过模型。缺原记录时注明缺失，当前重算不能代替当时的证据。
2. 对照当时的数据卡、版本清单或转换记录，确认对应的 ARC 文件是否覆盖完整 ARC-Challenge test，是否混有 Easy 等其他子集。回版本、组成、各子集原行数及覆盖依据。3,548 是规范题面去重数，单靠它无法判定划分。若混合，说明覆盖范围并保留原文件。正式答案保持封存。
3. 确认 HellaSwag train 在原清点后至首试前是否仍只有目录清点，若查出逐题接触，报范围及原记录是否可找回。

**回传到此为止。** 报原提交、元数据核对结果和上述三点，无法确认的项写明缺什么。只交脱敏结论，无需再发逐题记录、两包或本地路径。若出现资产变动、排重覆盖不足或履历冲突，标为输入有效性待复核，交回判断。禁止自行换文件重划或重跑。

### 厂内资产目录约束

模型置于运维指定的模型根目录，数据集置于该目录下的 `datasets`。由本地部署入口提供可信根目录，按解析符号链接后的真实路径核对模型、权重分片及各数据文件，越界或缺失就停报。历史清点和运行记录按原位置留存。路径规则留在厂内配置，旧 KV 本地补丁留在原检出。本次使用独立的干净检出，冻结程序未内置厂内绝对路径。

---

## 历史操作记录（第 1 至 4 节仅供追溯）

以下为 #106 原运行步骤，适用提交 `03d640376e16f03aa68f205875e60333c1aeb61d`。本轮补核到上节结束。

按[冻结协议](../../research/protocols/neighbor_pilot_v1.md)执行。版本以随本指南发布且由交接消息核验的完整 40 位提交号为准。运行时 `version.json` 记录 HEAD、代码与协议摘要、库版本。首试只训练轻量选择器，预估占用四张 H800 约 2.88 小时，实际以回传为准。

## 1. 从仓库根目录开始

第一条命令检查分支和本地改动。以下使用 Bash，任一步失败即停。两种拉取方式选一种。

```bash
git status --short --branch
```

**工作树有 KV 本地修改或本地提交时优先另检出。** 保留原目录、修改、暂存区和实验输出。选尚不存在的同级目录，以下命令从公开 main 取得独立副本。后续在新目录执行，旧资产和清点记录用绝对路径引用。

```bash
git fetch --no-tags origin main &&
git worktree add --detach ../work3-neighbor FETCH_HEAD &&
cd ../work3-neighbor
```

**当前为干净 main 且可快进时可原地拉取。**

```bash
git pull --ff-only origin main
```

核对 HEAD 与本轮交接的完整发布号一致，工作树干净。之后离线。代码与协议定版于 `0ad78a7e7895d63d3915cac86f4b1581937b9689`。第一条差异检查覆盖定版已有文件，允许此后新增的 KV 模块。第二条检查工作树与发布号。两条均应无输出、退出 0。

```bash
git rev-parse HEAD
git status --short
git diff --exit-code --diff-filter=DMRTUXB 0ad78a7e7895d63d3915cac86f4b1581937b9689 HEAD -- scripts/run_neighbor_pilot.sh work3/ research/protocols/neighbor_pilot_v1.md
git diff --exit-code HEAD -- scripts/run_neighbor_pilot.sh work3/ research/protocols/neighbor_pilot_v1.md
```

激活上次可用的本地环境。若已指定解释器，先将 `NEIGHBOR_PYTHON` 设为其绝对路径。以下两项只用标准库，预期自检通过、单测无失败。

```bash
export NEIGHBOR_PYTHON="${NEIGHBOR_PYTHON:-python3}"
bash scripts/run_neighbor_pilot.sh --selftest
"$NEIGHBOR_PYTHON" -B -m unittest discover -s tests -p 'test_neighbor_pilot*.py' -q
```

运行指纹覆盖当前 `work3/*.py`、本案启动脚本和协议，包含后来新增的 KV 文件。第 2 节输出和运行包中的 `code_sha256` 应为 `ef4a03d9c72c08bd762cfa4bef30507079a5a8ca313256857d19777d841a9806`，`protocol_sha256` 应为 `c0c27a008779bbd37fe2293f668186d323c3c09682e504678008ea834add896f`。与发布身份不符时先查检出与本地差异。

## 2. 核对资产与历史

反馈 #69 仅列出下表的目录和文件名，当时逐文件解析的八个数据集均在表外。四项都待现场核验。核实本地数据卡、版本和划分，正式测试集只取题面、选项和可用来源键，保持答案封存。

| #69 文件线索（相对 `DATA`） | 本次用途与待核项 |
| --- | --- |
| `hellaswag/train.jsonl` | 训练集四个原序结尾、唯一标签和起点，来源键与接触史 |
| `mmlu/test.jsonl` | 完整测试集排重，去重题数用于功效情景 |
| `arc/test.jsonl` | 核实为完整 ARC-Challenge 测试划分，目录名不足以区分版本 |
| `openbookqa/test.jsonl` | 完整 OpenBookQA 测试划分排重 |

- `DATA` 指向已存 FlashRAG 数据根目录。训练文件 `hellaswag/train.jsonl`，每行 JSON 对象。支持顶层或 metadata 中的 `ctx/context/question`、`endings/choices/options` 四项数组或 A–D 键字典，另接受按 A–D 标注的 label/text 选项对象。结尾已渲染在 question 时须为协议规定的可逆四行。原始 HellaSwag 训练 JSONL 也可直接指定。保留可用的 `source_id/activity_label`。标签可用 `label/answer/answerKey/golden_answers/answer_text`，多个值均须指向同一结尾。原始数字 0–3，若有可核实的 1–4 来源说明，首次启动前明确用 `--index-base 1`。严禁试两次择优。材料只有不可逆拼接、重复选项或无标签时停报。
- `--excluded` 依次传 MMLU、ARC、OpenBookQA 三个独立的完整测试 JSONL，用于排重和计数。只读题面和选项字段用于建键。正式排重还支持嵌套 `question.stem/choices`、选项 text 字段、两项及以上的数组、已有 `text` 规范题键清单（上下文后逐行列排序结尾）。需核实来源与完整性，程序核三份内容不同，不会从文件名推断 ARC 版本。
- 核实 HellaSwag 始终只做过目录清点时，`--inventory-only` 指向原清点产物 `inventory.json`，需要 `meta.run=claim-cert-b1-inventory`、完整 root 清单中的 hellaswag 和 train.jsonl 及足够的目录字节数。这个选项表示运行者已经核过历史。若存在任何训练、判分或模型采样，改用 `--history 旧题.jsonl`，多份重复该参数。可直接提供旧题原始记录，格式同排重键，保留 source_id 和上下文，允许把有曝光风险的整批题都列入。无法核实、缺历史清单或仅有不可回查的编号时停止。
- `MODEL` 指向完整 Qwen2.5-7B-Instruct 目录，含权重、配置、分词器与聊天模板。程序核 qwen2、隐藏维 3584、28 层和 safetensors，并计算已识别资产的内容散列。模型变体须据本地来源核对。首试要求新目录，禁止覆盖或把上次输出拼入新批。

### 先做 CPU 检查

原清点文件在当时的 `$WIKI_RSI_ROOT/claim-cert-b1-inventory/inventory.json`，默认从**旧检出**的 `outputs/wiki_rsi/` 下找。原件 83,407 字节，SHA-256 为 `bb37cda8cc42fcc2ef4cd6b68aaeef627653f49d96ebbf153b73b6f5524f5f2b`。若只留了原 `return_bundle.txt`，将 `BUNDLE` 设为该包路径，`RESTORE` 设为全新目录，用下例恢复。核对 `inventory.json` 两项校验均为 `ok`，摘要与原件一致。重新清点只能反映当前目录。 [历史清点指南](claim_cert_b1_inventory.md)

```bash
mkdir -m 700 "${RESTORE:?}" &&
"$NEIGHBOR_PYTHON" -B -m work3.claim_cert_diag --unpack "${BUNDLE:?}" --out "$RESTORE" &&
sha256sum "$RESTORE/inventory.json"
```

沿用 #105 已运行过的本地模型与解释器前先核身份。按厂内存放要求在同一 Bash 中设定 `DATA`、`MODEL`、`INVENTORY`。从原包恢复时设 `INVENTORY="$RESTORE/inventory.json"`。实际文件在别处时改对应路径。官方 0 基、经确认仅清点的情况用下例。确有历史逐题曝光时，将 `--inventory-only "${INVENTORY:?}"` 换为一个或多个 `--history 旧题.jsonl`。

```bash
unset neighbor_checked
neighbor_assets=(
  --train "${DATA:?}/hellaswag/train.jsonl" --index-base 0
  --model "${MODEL:?}" --inventory-only "${INVENTORY:?}"
  --excluded "$DATA/mmlu/test.jsonl" "$DATA/arc/test.jsonl" "$DATA/openbookqa/test.jsonl"
)
CUDA_VISIBLE_DEVICES= PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" \
  "$NEIGHBOR_PYTHON" -B - "${neighbor_assets[@]}" <<'PY' && neighbor_checked=1
import argparse
import json
from importlib.metadata import version
from pathlib import Path

from work3.neighbor_pilot import SIZES, prepare
from work3.pilot_common import _identity

parser = argparse.ArgumentParser(description="相邻干扰首试无卡资产检查")
parser.add_argument("--train", type=Path, required=True)
parser.add_argument("--model", type=Path, required=True)
parser.add_argument("--index-base", type=int, choices=(0, 1), default=0)
parser.add_argument("--excluded", type=Path, nargs=3, required=True)
history = parser.add_mutually_exclusive_group(required=True)
history.add_argument("--inventory-only", type=Path)
history.add_argument("--history", type=Path, action="append")

class Report:
    def stage(self, name):
        print(name, flush=True)

    def write(self, name, value):
        print(name, json.dumps(value, ensure_ascii=False), flush=True)

args = parser.parse_args()
report = Report()
report.write("version", _identity("neighbor"))
report.write("packages", {name: version(name) for name in ("torch", "transformers", "safetensors")})
splits, _ = prepare(report, args)
counts = {name: len(rows) for name, rows in splits.items()}
keys = {row["key"] for rows in splits.values() for row in rows}
if counts != dict(zip(("fit", "tune", "plan", "judge"), SIZES)) or len(keys) != sum(SIZES):
    raise ValueError("四区计数异常或代表题重复")
report.write("selected", counts)
print("CPU 资产与划分检查通过")
PY
```

此处调用冻结的 `prepare()`，只查包版本、模型结构、资产摘要、训练标签、排重和划分。运行者另核权重分片、分词器、聊天模板、CUDA 环境及数据来源。正式三集同簇全排，旧题簇限拟合和调参。可用簇至少 7,168 个，其中新簇至少 2,560 个。检查 `manifest.split`、`formal_unique`、缺来源键数、标签起点和四区摘要，末行应为 `CPU 资产与划分检查通过`，退出 0。无卡检查不写运行包。

**任一缺项、身份或履历存疑、划分不足时保持保活，停在此处。** 最小回传为发布号、失败步骤、缺项名称及版本或划分、脱敏报错。若已输出 `missing` 一并回传，`excluded` 的索引 0/1/2 依次对应 MMLU、ARC、OpenBookQA。结构异常只补字段名、类型、选项数及标签起点依据。簇不足补合规簇和新簇计数。履历缺失说明旧清单、原包或旧题键能否找回。保留原件，排障后重新无卡检查。

## 3. 一次执行

第 2 节核实通过后，暂停四卡保活训练，确认 4×H800 空闲。复用同一 Bash、解释器、目录和参数，`OUT` 选尚不存在的运行目录。换终端、改参数或更换资产时重新做第 2 节。脚本会重新调用 `prepare()`，回传时对照无卡摘要。

```bash
OUT=outputs/neighbor-pilot-01
test "${neighbor_checked:-0}" = 1 &&
bash scripts/run_neighbor_pilot.sh --run "${neighbor_assets[@]}" --out "${OUT:?}"
```

默认可见卡为 0、1、2、3。若已有 `CUDA_VISIBLE_DEVICES`，须恰好暴露四卡。每卡独立分片并跨阶段驻留，显存上限比例 0.92，HF SDPA、bf16，每批至多 1,024 条、填充后 131,072 词元。首批自带四卡逐条核对。七个可学臂只训练 CPU 小头，种子 17、29、43。进程结束记录退出码，核四卡释放，恢复保活。

| 阶段 | 独立题数 | 逻辑呈现 | 验收 |
|---|---:|---:|---|
| 拟合 | 4,096 | 147,456 | 四卡各另做 4 条单条核对，最大中心分差 ≤ 0.5 |
| 调参 | 512 | 18,432 | 7 个可学臂 × 2 个学习率 × 3 种子，锁 16 臂与 B |
| 规划 | 512 | 18,432 | 1,536 条题种子回传，OPEN_JUDGE 才继续 |
| 裁决 | 2,048 | 73,728 | 6,144 条题种子回传，每臂分母相同 |

规划结束累计 184,320 次逻辑呈现，含裁决共 258,048 次。每臂每题每种子消费四次呈现，相同排列复用物理前向，另计 16 条单条核对。退出 0 后看 `plan_metrics.json` 和实际生成的 `judge_metrics.json` 的 `decision`。

- 规划前锁定最强对照 B 和去方向消融 A。U 为高干扰、B 错且平衡池真项至少一行胜出的交集，占全部题种子的比例。规划区按协议计算的单侧 95% 上界 `u.upper_gate` < 0.02 即 `PREMISE_FAILED`，只回规划包。否则 `OPEN_JUDGE`，同一进程自动进入独立裁决。
- 裁决独立重算，依次判机会前提不足、主差单侧上界低于零（`HARM`）、主检验情景功效低于 0.80（`UNDERPOWERED`）。余下须 U 点估计至少 0.02、相对 B 和 A 的均差均严格为正、高低层均有样本且高层相对 A 收益为正并高于低层，才为 `PRIORITY`，否则 `INCONCLUSIVE`。只有 `PRIORITY` 进入正式方案评估，正式实验另议、另冻。测量翻转和机会不确定标记随包复核。

## 4. 回传和恢复

先报无卡结论、版本、数据划分与历史依据、四区计数和摘要。四卡执行后补交发布号、退出码、末个阶段、用时、GPU 释放及保活恢复情况，并附所有已完成的 `return_plan/`、`return_judge/`。异常另回 `return_stop/`。各目录完整保留 `index.json` 和全部 `part-*.txt`，按索引顺序原字节拼接，核对每块及整体字节和 SHA-256，再按 base64、gzip 解码为 JSON。每块最多 80 KiB。分块内容勿加入换行或改写空格。

- 包内含版本、资产、划分与题键摘要、四卡抽核、成本、事件、配置择优及权重散列。逐题行含匿名簇键、种子、三池各行排列与按内容编号重排的四中心分、前二、方向偏移、高干扰标记、金标和各臂选择、得分及翻转。指标含分子分母、配对区间、分层与功效，分层臂数组按正确、本法改对、本法改错计数。
- 原题、模型、选择器权重 `heads-*.pt`、逐卡原始四分数 `阶段-卡号.jsonl`、本地日志留厂。异常在 `failure.log` 查原因，回传包仅放定位和日志摘要，必要时另附脱敏诊断。若不支持功率读取，记录采样缺失。
- 退出 1 表示运行错误，2 表示命令参数错误。旧目录拒绝启动，既有文件保留。参数错误、目录无法创建或硬中断可能来不及打包，此时回传脱敏终端错误及已有完整包。先核实原因，保留原目录及已完成分片。技术故障修复后按原冻结版本和相同资产，从全新目录整轮重启。已得研究结论的批次按协议收束。
