# 中文 NMR 结构解析评测（nmr-llm-chn）

用中文提示词把核磁共振（NMR）谱图数据交给大语言模型，要求模型给出化合物中英文名称与 SMILES 结构，
再用名称匹配、规范化 SMILES 相等、Tanimoto 相似度三条判据自动判分。

- 数据来源与原始代码参考：[ATOMSLab/LLM-NMR](https://github.com/ATOMSLab/LLM-NMR)
- 许可：[MIT](LICENSE)

## 项目概览

| 项目 | 内容 |
| --- | --- |
| 任务 | 由 NMR 谱峰数据推断分子结构，输出化合物中文名、英文名与 SMILES |
| 题目数量 | 115 题（Easy 53 / Medium 38 / Hard 24） |
| 谱种 | 氢谱 ¹H NMR、碳谱 ¹³C NMR、氢碳联合谱 |
| 实验条件 | 有分子式、无分子式两种输入条件 |
| 评测单元 | 115 题 × 3 谱种 × 2 条件 = **690 个样本** |
| 参评模型 | 9 个国产大模型，外加 1 个「MiniMax 组合方案」 |
| 已产出结果 | `results/` 下 161 份结果 CSV（含未进入图表的 3 个模型） |
| 图表 | `figures/` 下 16 张统计图与 `figures/data/` 下 16 份分层数据 CSV |
| 运行环境 | Python 3.10 及以上；依赖见 [requirements.txt](requirements.txt) |
| 许可 | MIT（见 [LICENSE](LICENSE)） |

## 主要结果

### 完整六条件下的总体正确率

「完整六条件」指该模型跑满了氢谱 / 碳谱 / 联合谱 × 有 / 无分子式的全部 690 个样本，按全部样本合并计算正确率。

| 模型 / 组合方案 | 判对 / 题量 | 总体正确率 |
| --- | --- | --- |
| DeepSeek-V4-Pro | 571 / 690 | **82.75%** |
| Qwen3.6-Plus | 535 / 690 | 77.54% |
| MiMo-V2.5-Pro | 483 / 690 | 70.00% |
| Doubao-Seed-2.0-Pro | 467 / 690 | 67.68% |
| Kimi-K2.5 | 275 / 690 | 39.86% |
| MiniMax 组合方案 | 206 / 690 | 29.86% |

![完整六条件下的模型 / 组合方案总体正确率](figures/word_fig1_overall.png)

### 分谱种、分条件的正确率（9 个模型）

单元格为「判对题数 / 该条件题量」；`–` 表示该模型在联合谱上未跑。

| 模型 | 氢谱·有 | 碳谱·有 | 联合谱·有 | 氢谱·无 | 碳谱·无 | 联合谱·无 |
| --- | --- | --- | --- | --- | --- | --- |
| DeepSeek-V4-Pro | 107/115 | 104/115 | 111/115 | 75/115 | 71/115 | 103/115 |
| Qwen3.6-Plus | 107/115 | 103/115 | 108/115 | 71/115 | 61/115 | 85/115 |
| MiMo-V2.5-Pro | 102/115 | 92/115 | 103/115 | 63/115 | 45/115 | 78/115 |
| Doubao-Seed-2.0-Pro | 95/115 | 86/115 | 110/115 | 57/115 | 42/115 | 77/115 |
| Kimi-K2.5 | 63/115 | 57/115 | 72/115 | 23/115 | 19/115 | 41/115 |
| 混元 hy3-preview | 37/91 | 40/115 | 59/115 | 14/115 | 11/115 | 21/115 |
| MiMo-V2-Flash | 38/115 | 29/115 | – | 13/115 | 8/115 | – |
| Qwen-Max | 21/115 | 19/115 | – | 5/115 | 3/115 | – |
| MiniMax 组合方案 | 23/115 | 23/115 | 91/115 | 12/115 | 12/115 | 45/115 |

![九个模型在六种条件下的正确率热图](figures/word_fig2_heatmap.png)

要点：

- 同一模型「有分子式」普遍明显高于「无分子式」，联合谱的提升幅度最大。
- DeepSeek-V4-Pro 在六条件全跑完的模型中综合最高；Doubao-Seed-2.0-Pro 的联合谱·有分子式达到 110/115。
- 「MiniMax 组合方案」不是单独训练的模型：氢谱、碳谱取 `minimax-m2.1-highspeed`，联合谱取 `minimax-m2.7`，
  按谱种拼成一条序列，用来代表同一厂商在完整六条件下的最佳可用水平。
- 混元 hy3-preview 的「氢谱·有分子式·困难」当时未跑完，该条件只收录 91 题（判对 37 题），故按 91 计算。

## 目录结构

```text
code/
├── datasets/                      题目谱峰数据（JSON）
│   ├── hnmr/{easy,medium,hard}.json
│   └── cnmr/{easy,medium,hard}.json
├── answers/                       标准答案（CSV）
│   └── {easy,medium,hard}.csv
├── results/                       已跑完的模型输出（161 份 CSV）
│   ├── hnmr/<难度>/<模型目录>/{with,without}_formula.csv
│   ├── cnmr/<难度>/<模型目录>/{with,without}_formula.csv
│   └── combine/<难度>/<模型目录>/{with,without}_formula.csv
├── figures/                       统计图（由 plot.py 生成）
│   ├── word_fig1_overall.png      报告图 1：六条件总体正确率
│   ├── word_fig2_heatmap.png      报告图 2：九模型 × 六条件热图
│   ├── word_fig3_difficulty.png   报告图 3：不同难度下的表现
│   ├── word_fig4_paired.png       报告图 4：有 / 无分子式对比
│   ├── ppt_hnmr_with_formula.png  等 6 张：各谱种分难度柱图
│   ├── ppt_{easy,medium,hard}_{with,without}_formula.png  6 张：各难度三谱种折线图
│   └── data/<同名>.csv            每张图对应的分层数据
├── helper.py                      数据格式化、答案抽取、判分与结果落盘
├── llms.py                        九家厂商的 OpenAI 兼容接口调用
├── prompts.py                     中文提示词模板
├── run_and_grade.py               单谱（氢谱 / 碳谱）评测入口
├── run_combined_and_grade.py      氢碳联合谱评测入口
├── plot.py                        从 results/ 重新计算并绘制全部统计图
├── requirements.txt               依赖清单
├── .env.example                   环境变量模板（复制为 .env 后填入密钥）
├── .gitignore                     Git 忽略规则
├── LICENSE                        MIT 许可证
└── README.md
```

## 数据流

```text
datasets/{hnmr,cnmr}/<难度>.json   题目谱峰数据（formula / nmr_challenge_id / peaks）
answers/<难度>.csv                 标准答案（NMR_Challenge_ID / Formula / True names / SMILES）
        │
        ├─ json_extractor()        读 JSON
        ├─ token_formater()        谱峰 → 文本块（有分子式时额外带 Formula 与氢个数）
        ├─ 选择提示词模板          见「提示词与判分」
        ├─ call_cloud_model()      调用厂商接口，返回原文
        ├─ clean_model_response()  去掉多余空白与首尾噪声
        ├─ extract_answer()        抽取中文名 / 英文名 / SMILES
        ├─ verdict_calculation()   名称匹配、规范化 SMILES、Tanimoto > 0.99 三条取或
        └─ persist_results()       每处理一题就整份覆写结果 CSV，中途中断不丢已完成的题
                │
                └─ results/<谱种>/<难度>/<模型目录>/{with,without}_formula.csv
                        │
                        └─ plot.py → figures/*.png + figures/data/*.csv
```

## 数据集与答案键

题量固定为 Easy 53 / Medium 38 / Hard 24，单谱 115 题；联合谱按 `nmr_challenge_id` 取氢谱与碳谱的交集，
三档难度同样各 115 题，因此「完整六条件」是 115 × 6 = 690 个样本。

题目 JSON（`datasets/hnmr|cnmr/<难度>.json`）是数组，每个元素形如：

```json
{
  "formula": "C4H8O2",
  "nmr_challenge_id": 56,
  "peaks": [
    {"name": "A (s)", "shift": 2.07, "range": [2.08, 2.05], "hydrogens": 3,
     "integral": 3.0, "class": "s", "j_values": [], "method": "Sum"}
  ]
}
```

- `peaks[].hydrogens` 只在「有分子式」条件下进入提示词，避免泄露可用于反推结构的信息。
- `shift` 单位 ppm；`class` 为峰形（s / d / t / q / m 等），`j_values` 为耦合常数。

答案 CSV（`answers/<难度>.csv`）列为 `NMR_Challenge_ID,Formula,True names,SMILES`，
其中 `True names` 是中文名与英文名，判断名称时任一命中即算名称匹配。

## 提示词与判分

### 提示词模板

只有 4 个模板，选择规则写在两个 runner 的构造函数里：

| 场景 | 模板函数 | 说明 |
| --- | --- | --- |
| 碳谱 + Easy | `cnmr_easy_prompt` | 碳谱入门题专用模板 |
| 碳谱 + Medium | `cnmr_medium_prompt` | 碳谱中等题专用模板 |
| 其余单谱场景 | `base_prompt` | 氢谱全部难度、碳谱 Hard 使用通用模板 |
| 氢碳联合谱 | `combined_hnmr_cnmr_strict_prompt` | 同时给出氢谱与碳谱，要求严格按格式作答 |

所有请求都带同一个 `system_prompt`（要求以固定格式输出中英文名称与 SMILES）。

### 判分规则

三条判据任一满足即判对：

1. 名称匹配：对中英文名做归一化后与标准答案比较；
2. 结构匹配：用 RDKit 解析并规范化 SMILES 后与标准 SMILES 相等；
3. 相似度匹配：Morgan 指纹 Tanimoto 相似度 > 0.99。

判分只依赖 RDKit，不调用任何在线服务。

### 结果字段

| 字段 | 含义 |
| --- | --- |
| `Correct` | 1 判对、0 判错、空字符串表示该题未能正常作答（解析失败 / 请求失败） |
| `NameMatch` / `SmilesMatch` / `TanimotoPass` | 三条判据各自的取值（0/1） |
| `Similarity` | 预测结构相对标准结构的 Tanimoto 相似度 |
| `ParseStatus` | `strict_block`（严格格式解析成功）、`loose_recovery`（宽松兜底解析成功）、`parse_failure`、`request_failed`、`timeout_failed` |
| `ErrorType` | 空串表示判对；其余为 `request_failure`、`timeout_failure`、`parse_failure`、`correct_name_wrong_smiles`、`correct_smiles_wrong_name`、`wrong_answer`、`invalid_or_missing_structure` |
| `ScoredInDenominator` | 该题是否计入分母：1 计入、0 不计入 |

## 快速开始

```bash
pip install -r requirements.txt

# 复制环境变量模板后填入自己的密钥
cp .env.example .env
```

`.env` 已被 [.gitignore](.gitignore) 忽略，不会进入版本库。

### 单谱评测（氢谱 / 碳谱）

```bash
# 氢谱 + Easy + 有分子式
python run_and_grade.py \
  --difficulty easy --nmr hnmr \
  --model_series deepseek --model_name deepseek-v4-pro \
  --with_formula

# 碳谱 + Medium + 无分子式
python run_and_grade.py \
  --difficulty medium --nmr cnmr \
  --model_series qwen --model_name qwen3.6-plus
```

`--nmr both` 会在同一条命令里依次跑氢谱与碳谱。

### 联合谱评测

```bash
# 先只检查题目配对是否正确，不调用模型
python run_combined_and_grade.py --difficulty easy \
  --model_series minimax --model_name minimax-m2.7 \
  --with_formula --dry_run

# 正式评测
python run_combined_and_grade.py --difficulty easy \
  --model_series minimax --model_name minimax-m2.7 \
  --with_formula
```

`--dry_run` 会打印 `Matched <n> samples by nmr_challenge_id` 与第一条样本的提示词，确认无误后再去掉它。

### 复现图表

```bash
python plot.py
```

从 `results/` 重新统计并覆盖 `figures/` 下的 16 张 PNG 与 `figures/data/` 下的 16 份 CSV，同时在终端打印结果汇总表。

## 命令行参数

两个入口共享的常用参数：

| 参数 | 说明 |
| --- | --- |
| `--difficulty` | `easy` / `medium` / `hard`，必填 |
| `--model_series` | 厂商渠道标识，见「模型渠道」 |
| `--model_name` | 发给厂商的模型 id，也是结果目录名（`/` 会被替换成 `-`） |
| `--temperature` | 采样温度，默认 0.0 |
| `--with_formula` | 在提示词中附上分子式 |
| `--max_try_times` | 单题最大尝试次数，默认 5 |
| `--limit N` | 只跑前 N 题；结果文件名自动加 `_limitN` |
| `--result_suffix` | 结果文件名追加后缀，用于区分重跑版本 |
| `--only_ids_file` | 只重跑文件里列出的 ID；此参数不会自动改文件名，需自己配 `--result_suffix` |

`run_and_grade.py` 额外有 `--nmr {hnmr,cnmr,both}`（必填）；
`run_combined_and_grade.py` 额外有 `--request_timeout_seconds`（单次请求墙钟上限，默认 1800）、
`--dry_run`、`--stop_on_account_overdue`。

## 输出格式

结果路径规则：

```text
results/<谱种>/<难度>/<模型名>/<with_formula|without_formula>[_limitN][_后缀].csv
```

单谱结果 CSV 的列为：

```text
Id, Formula, Answer, Smile, Prediction-chn, Prediction-eng, Smile-LLM, Similarity,
Correct, NameMatch, SmilesMatch, TanimotoPass, ParseStatus, ErrorType,
ScoredInDenominator, Response
```

联合谱结果在此基础上多 `HNMRPeakCount`、`CNMRPeakCount` 两列（记录该题氢谱、碳谱的峰数）。

本目录里 161 份结果 CSV 存在三种表头形式，读取时需注意：

- 157 份为上述 16 / 18 列格式；
- `results/cnmr/{easy,medium}/deepseek-chat/with_formula.csv` 是更早的 10 列格式，
  没有判分明细列，只有 `Similarity` 与 `Correct`；
- `results/cnmr/hard/deepseek-v4-pro/{with,without}_formula.csv` 是后来补跑的文件，
  额外带 `SourceFile`、`SourceMTime`、`FailureCategory` 三列用于追溯，不影响判分列。

多数文件带 UTF-8 BOM（`results/` 中 38 份，基本是联合谱结果），读取时建议用 `encoding="utf-8-sig"`；
`figures/data/` 下 16 份 CSV 同样带 BOM。

## 模型渠道

`--model_series` 对应九家厂商的 OpenAI 兼容接口，密钥从 `.env` 读取：

| `model_series` | 环境变量 | 特殊处理 |
| --- | --- | --- |
| `deepseek` | `DEEPSEEK_KEY` | 流式返回 |
| `bigmodel` | `BIGMODEL_KEY` | — |
| `qwen` | `QWEN_API_KEY` | — |
| `aliyun-coding` | `ALIYUN_CODING_API_KEY` | — |
| `xiaomi` | `XIAOMI_API_KEY` | — |
| `doubao` | `DOUBAO_API_KEY` | — |
| `kimi`（或 `moonshot`） | `KIMI_API_KEY`（或 `MOONSHOT_API_KEY`） | 不传 temperature / top_p，并设置 `thinking: {"type": "disabled"}` |
| `tencent`（或 `hunyuan`） | `TENCENT_HUNYUAN_API_KEY`（或 `HUNYUAN_API_KEY`） | — |
| `minimax` | `MINIMAX_API_KEY` | 流式返回，`max_completion_tokens` 设为 65536 |

所有请求的连接超时为 30 秒，读超时上限 600 秒；超过即抛 `LLMTimeoutError`。

## 图表复现


`plot.py` 只读 `results/` 下的 CSV，按与答辩材料相同的版式、相同的数据重新绘制 16 张图，
`figures/data/*.csv` 是每张图背后的数据：

| 文件 |  内容 |
| --- |  --- |
| `word_fig1_overall.png` | 六条件总体正确率条形图 |
| `word_fig2_heatmap.png` |  9 模型 × 6 条件热图 |
| `word_fig3_difficulty.png` |  6 个子图，各模型在 Easy / Medium / Hard 上的表现 |
| `word_fig4_paired.png` |  3 个面板，有 / 无分子式成对条形图 |
| `ppt_hnmr_with_formula.png` 等 4 张 |  单一谱种、单一分子式条件，9 模型 × 3 难度柱图 |
| `ppt_combine_with_formula.png` 等 2 张 |  联合谱条件下，7 模型 × 3 难度柱图 |
| `ppt_easy_with_formula.png` 等 6 张 |  固定难度与分子式条件，三谱种曲线对比 |

用 `python plot.py` 可一键重新生成这 16 张图与 16 份数据 CSV：

![各难度下三谱种对比示例](figures/ppt_medium_without_formula.png)

`figures/data/*.csv` 与图片同名，列为：

```text
figure,spectrum,formula,level,model,correct,total,accuracy
```

- `figure` 是图名，`spectrum` 为 `hnmr` / `cnmr` / `combine`，`formula` 为 `with` / `without`，
  `level` 为 `easy` / `medium` / `hard`，聚合口径的行取 `全部`；
- `correct` 为判对题数，`total` 为该条件题量，`accuracy` 为百分数（保留两位小数）。

统计口径：判对数 = 结果 CSV 中 `Correct` 为真的行数，题量 = 该条件的总行数。

## 已知限制

- **失败题的口径不完全一致**：单谱评测里 5 次请求都失败时记 `Correct=''`、`ScoredInDenominator=0`（不计入分母）；
  联合谱评测里超时记 `Correct=0`、`ScoredInDenominator=1`（计入分母并算错）。跨谱种比较时需留意这一差异。
- **样本不齐**：混元 hy3-preview 缺「氢谱·有分子式·困难」，该条件只有 91 题、判对 37 题，图中留空并标注。
- **三个模型未进入图表**：`glm-5.1`（氢谱 6 份、碳谱 3 份）、`mimo-v2-pro`（碳谱 1 份）、
  `deepseek-chat`（碳谱 2 份，早期 10 列格式）覆盖条件不全，只保留原始结果，未参与作图。
- **组合方案是拼接序列**：MiniMax 组合方案取不同版本模型按谱种拼成，不对应单一模型，比较时应单独说明。
- **绘图依赖**：`plot.py` 需要 matplotlib；若环境里 numpy 与 matplotlib 的 ABI 不匹配（常见于混装多个 numpy 版本），
  绘图会在渲染阶段崩溃，请使用干净的虚拟环境。

## 数据来源与许可

- 数据集与代码来源：<https://github.com/ATOMSLab/LLM-NMR>

- 本项目在其基础上做了裁剪与重排：只保留实际使用的谱种与判分通路、把判分逻辑合并进 `helper.py`、
  修正中文回答块的抽取正则、把路径改为相对路径、新增 `plot.py` 出图脚本，并附带全部结果与图表。
- 本仓库以 MIT 许可发布，见 [LICENSE](LICENSE)。
