# 固定候选池集合交换首试 · 厂内运行

**2026-12-31 排期。** 本案暂缓。共享 KV 已收束，厂内先核相邻干扰首试资产与划分。 [相邻干扰指南](neighbor_pilot.md)

按[协议 v1](../../research/protocols/exchange_pilot_v1.md)使用四张 H800，冻结两套模型，只训练小选择器。目标为 TriviaQA train 的五段可见命中。四卡首试预估 3.74 小时，实耗待回传。

## 更新与离线检查

第一条命令在公开仓库根目录执行。核对 HEAD 与本版发布交接单的完整 40 位提交号，确认代码、协议及脚本干净。正式发布号由发布时的核验给出。拉取完成后离线操作。

```bash
git pull --ff-only origin main
git rev-parse HEAD
git status --short
bash -n scripts/run_exchange_pilot.sh
bash scripts/run_exchange_pilot.sh --help
bash scripts/run_exchange_pilot.sh --selftest
python3 -B -m unittest discover -s tests -p 'test_exchange_pilot*.py' -q
```

代码与协议定版于 `0ad78a7e7895d63d3915cac86f4b1581937b9689`。拉取后，HEAD 应与交接消息的公开发布号一致。下面的命令可复核定版时已有的脚本、实现和协议字节。

```bash
git diff --exit-code --diff-filter=DMRTUXB 0ad78a7e7895d63d3915cac86f4b1581937b9689 HEAD -- scripts/run_exchange_pilot.sh work3/ research/protocols/exchange_pilot_v1.md
```

无参数也只跑 CPU 自检。应显示 `exchange_pilot_v1 CPU 自检通过`，目标单测全部通过。脚本支持在其他工作目录用绝对路径启动，相对资产路径基于启动目录。解释器默认 python3，可指定已有环境的 `EXCHANGE_PYTHON` 绝对路径。运行需已有 PyTorch CUDA、NumPy、Transformers、vLLM 和对应分词器依赖。

## 原件核对

| 参数 | 已有材料 |
|---|---|
| `--data-root` | FlashRAG 根目录。需 `triviaqa/{train,dev,test}.jsonl`、`web_questions/test.jsonl`、`curatedtrec/test.jsonl`、`nq/{train,test}.jsonl`、`hotpotqa/{train,dev}.jsonl` |
| `--model` | Qwen2.5-7B-Instruct 完整本地目录，含权重、分词器与配置。核 qwen2、宽 3,584、28 层、EOS 151645 |
| `--e5` | E5-base-v2 本地目录，核 bert、宽 768、12 层，与建库版本一致 |
| `--index` | 原始 wiki-18 FAISS 内积 Flat 文件，头标 IxFI、21,015,324 行、768 维、fp32。程序直接只读映射 |
| `--corpus` | 与索引逐行同序的 wiki-18 JSONL，id 和 contents，正文沿用标题换行格式 |
| `--out` | 全新目录，至少为索引偏移、向量分片、原文、权重和日志预留数 GB 空间 |

程序按已登记散列核八份文件。TriviaQA train 78,785 行，每行有唯一字符串 id、非空 question、非空字符串答案数组 golden_answers。dev 8,837 行、test 11,313 行，WebQuestions test 2,032 行。CuratedTREC 的完整官方测试转换文件需核对厂内数据说明与分割，运行记录其散列。所有排重输入只取 question。历史 NQ、HotpotQA 用完整母集核对。额外接触过的训练题按原始逐行 JSON 的 question 传 `--history`，多份重复该选项。缺历史依据、缺排重数据、仅有无法还原的旧键或模型身份不明时停报。无需重建 DGR 洗牌，不读取其封存评测。模型架构相同仍需按资产登记核对来源和版本。

## 四卡首试

暂停四卡保活训练，核对四张 H800 可独占。若已有常驻检索服务占卡，先按现场授权安排释放并记录，脚本不管理服务。默认卡号 0、1、2、3，已设置 CUDA_VISIBLE_DEVICES 时应为四张不同且空闲的卡。下列命令逐项输入原件路径。示例适用于除已登记历史外未做过其他逐题实验的批次。

```bash
read -r -p 'FlashRAG 根目录 ' DATA
read -r -p 'Qwen2.5-7B-Instruct 目录 ' MODEL
read -r -p 'E5-base-v2 目录 ' E5
read -r -p 'wiki-18 内积 Flat 文件 ' INDEX
read -r -p 'wiki-18 JSONL 文件 ' CORPUS
read -r -p '新运行目录 ' OUT
bash scripts/run_exchange_pilot.sh --run \
  --data-root "${DATA:?}" --model "${MODEL:?}" --e5 "${E5:?}" \
  --index "${INDEX:?}" --corpus "${CORPUS:?}" --out "${OUT:?}"
rc=$?
printf '首试退出码 %s\n' "$rc"
```

一次命令自动依次建簇、采集、拟合、调参锁定、规划与有条件的裁决。每阶段打印题数和累计秒数。结束或异常后确认进程退出，按现场流程恢复检索与保活，记录四卡状态。

| 阶段 | 应有规模和验收 |
|---|---|
| 拟合 | 4,096 题，每题只查一次前 20 段。拟合区先核 E5 单条与批量，文本复算与存储向量内积误差 ≤0.001。每种子五折、全拟合点式头、四个交换头各两组及两个列表配置 |
| 调参 | 512 题，1,536 题种子。锁定 7 臂、各配置与 B。三个种子 17、29、43 共 33 个留厂模型文件 |
| 规划 | 512 题，1,536 题种子，累计 5,120 次检索。U 单侧上界低于 0.02 则 PREMISE_FAILED 正常收束，OPEN_JUDGE 才开裁决 |
| 裁决 | 2,048 题，6,144 题种子，累计 7,168 次检索。短答 18,432 个逻辑请求，另有 12 次拟合题短答抽核，记录实际前向、去重、输入和输出词元 |

技术停止优先。裁决见 metrics.decision，顺序为 PREMISE_FAILED、HARM、UNDERPOWERED、PRIORITY、INCONCLUSIVE。优先继续要求主检验情景功效至少 0.80、U 至少 0.02、相对 B 和直接三类头均正、全漏层救回与唯一命中损失达标，且相对 B 的 EM 双侧 95% 上端非负。任一测量不确定标记需随结果独立复核。

## 回传与恢复

- 每次回传完整提交号、退出码、末阶段、三类资产核对结果、四卡是否释放及实耗。阶段包按实际产出回传 `return_plan/`、`return_judge/`、`return_stop/`。每个目录保留 `index.json` 与全部 `part-*.txt` 原字节。每块最多 80 KiB。核每块长度与 SHA-256，按索引顺序拼接，核总字节及 SHA-256，再做 base64 解码、gzip 解压、JSON 解析。
- 正常包含 version、inputs、manifest、events、check、selection、cost、metrics、rows。按题行号从 0 起，候选位置 0–19。初始包、各臂五段、最佳候选及其条件概率、实际删增、三种命中掩码、EM、F1、正反翻转与配对差可复算。分组每臂三元计数依次为正确、方法改对、方法改错。功率和显存有阶段快照，缺采样记空值。
- 本地留存 `*-卡号.npz`、检索原文与读者 JSONL、`*.pt`、题干、日志和语料偏移。包内仅回传摘要、匿名逐题字段和散列。异常另核 `failure.log`，回传错误分类、代码定位、日志散列及必要的脱敏终端原因，不发送本地路径、题文、模型或全量日志。
- 退出 0 为协议正常终态，退出 1 查技术错误，退出 2 查命令。重复目录拒绝运行且旧包受保护。硬中断、参数错误或目录未建成时可能无包，保留现场和已完成的分片、索引与阶段文件。技术故障修复后用相同资产和冻结条件换新目录从头运行，禁止覆盖或拼接旧结果。已有科学终态按协议收束。
