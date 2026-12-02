# HoVer 数据（第三方，CC BY-SA 4.0）

本目录的两个数据文件来自 HoVer 数据集，按 [知识共享 署名—相同方式共享 4.0 国际许可协议（CC BY-SA 4.0）](https://creativecommons.org/licenses/by-sa/4.0/) 再分发。

## 署名

- **数据集**：HoVer（many-hop fact extraction and claim verification）。
- **作者与出处**：Yichen Jiang、Shikha Bordia、Zheng Zhong、Charles Dognin、Maneesh Singh、Mohit Bansal，*HoVer: A Dataset for Many-Hop Fact Extraction And Claim Verification*，Findings of EMNLP 2020。
- **项目主页**：<https://hover-nlp.github.io/>
- **来源仓库与固定提交**：<https://github.com/hover-nlp/hover>，提交 `39b84697f196308f398a251a7aea9b82ae0f0562`，路径 `data/hover/`。
- **许可**：数据集按 CC BY-SA 4.0 发布（见项目主页与数据集卡片）。

## 文件

| 文件 | 字节 | SHA-256 |
| --- | --- | --- |
| `hover_train_release_v1.1.json` | 9,205,582 | `1f1cd57abd616fa00c70bdc575ce77c16fc6cf1a6cffd5ff87c208030a336bb6` |
| `hover_dev_release_v1.1.json` | 2,153,439 | `67c14858f2d7fcdb96b6fe3d538ffcd6f76e3ba594aa2c0cd4359f601101e89d` |

- **未作任何改动**：文件名与字节都与来源仓库上述提交里的文件相同，没有重排、截取、改写或重新编码。
- **没有收入**：同一目录下的 `hover_test_release_v1.1.json`（只有论断、没有标签，本项目不用）。

## 许可的范围

- 这两个文件，以及任何人由它们改编出来再分发的数据，适用 CC BY-SA 4.0：再分发时须保留上面的署名，注明是否作过改动，并以相同许可共享。
- CC BY-SA 4.0 只适用于本目录的这两个数据文件。本仓库其余的代码与文档不因此适用 CC BY-SA 4.0；仓库目前没有为它们附许可文件。来源仓库的代码按其自己的许可发布，那份许可针对的是代码，不是数据。
- 本说明文件本身是署名与出处记录，不改变上述任何许可。

## 本项目怎么用

只作补检索发证第二个实验 `claim_cert_b1_v1` 的备选测试台：论断取 `claim`，键取 `uid`，标签取 `label`（`SUPPORTED` 记真，`NOT_SUPPORTED` 记假），划分按 `hpqa_id` 分组；读法见 [冻结协议](../../research/protocols/claim_cert_b1.md) 的修订 3。清点入口 `scripts/run_claim_cert_b1_inventory.sh --dataset-dir` 默认读本目录。
