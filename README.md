# 邮爱 · 基于 BERT 的中文评论情感分析系统

> **雏雁计划项目** —— "邮爱"（A review-driven sentiment analysis system）

基于 `bert-base-chinese` 微调的 **10 类细粒度情感分析系统**。针对微博等社交平台的海量用户评论，自动识别评论中的情感倾向，并通过饼图、柱状图、词云、置信度分布等可视化报告，把晦涩的数据转化为直观的决策依据。

## 项目简介

在数字化时代，海量网络评论的管理是平台方与内容创作者的共同痛点：一方面，具备成熟情感分析能力的平台凤毛麟角，大量中小平台缺乏技术支撑；另一方面，技术与应用脱节，普通创作者难以享受技术红利。

本项目采用 **"预训练 + 微调"** 的迁移学习范式，基于先进的 BERT 预训练模型，针对社交评论"短文本"的特点进行局部优化，训练出 10 类情感分类器。系统致力于：

- 🎨 **赋能内容创作**：为个体创作者提供数据反馈，优化创作方向
- 🛡️ **辅助平台治理**：实时监管评论环境，及时发现并遏制负面情绪蔓延
- 🤝 **普惠化 NLP**：将情感分析能力普及到缺乏技术支持的中小平台和个体创作者

### 核心特性

| 特性 | 说明 |
|------|------|
| 🎯 10 类细粒度分类 | 欣赏赞誉 / 希望乐观 / 关怀共情 / 自我满足 / 理性分析 / 不满批评 / 消极情绪 / 攻击倾向 / 极端负面 / 其他无关 |
| 🧠 迁移学习 | `bert-base-chinese` + 全参微调，适配短文本评论 |
| 📊 一键可视化 | 自动生成 Excel 报告、交互式饼图、柱状图、词云、置信度分布图 |
| 📚 专属语料库 | 2558 条微博评论（MediaCrawler 爬取 + 团队人工精标） |

## 技术架构

```mermaid
flowchart TD
    A[MediaCrawler 爬虫<br/>抓取微博热点评论] --> B[人工标注<br/>text + label 0-9]
    B --> C[data.csv<br/>2558 条评论]
    C --> D[数据预处理<br/>标签校验 · 修复]
    D --> E[划分数据集<br/>训练 70% / 验证 15% / 测试 15%]

    F[bert-base-chinese<br/>预训练模型] --> G[BERT 微调<br/>BertForSequenceClassification]
    E --> G
    G --> H[训练 3 epochs<br/>batch=8 · lr=2e-5 · max_len=128]

    H --> I[保存模型<br/>bert_sentiment_model_10class]
    H --> J[模型推理<br/>softmax 置信度]
    J --> K[可视化报告]
    K --> K1[Excel 分析报告]
    K --> K2[情感分布饼图<br/>交互式 HTML]
    K --> K3[情感分布柱状图]
    K --> K4[正面评论词云图]
    K --> K5[置信度分布图]
```

## 快速开始

### 环境要求

- Python 3.8+
- 建议使用 GPU（CUDA）；无 GPU 时自动回退 CPU（速度较慢）
- Windows / Linux 均可

### 安装依赖

```bash
pip install -r requirements.txt
```

若未使用 `requirements.txt`，也可直接安装：

```bash
pip install torch pandas numpy transformers scikit-learn matplotlib plotly wordcloud jieba openpyxl huggingface_hub
```

### 下载预训练模型

脚本从本地加载 `bert-base-chinese`（不联网下载），需要先手动准备：

```bash
# 方式一：HuggingFace 命令行下载
huggingface-cli download bert-base-chinese --local-dir pretrained_models/bert-base-chinese

# 方式二：手动下载（国内推荐 hf-mirror）
#   https://hf-mirror.com/bert-base-chinese
```

下载后目录结构应为：

```
pretrained_models/
└── bert-base-chinese/
    ├── config.json
    ├── vocab.txt
    ├── tokenizer_config.json
    └── model.safetensors
```

### 运行训练

```bash
python 整合版（本地）.py
```

运行后按提示选择是否先修复数据标签（建议选 `y`），程序将自动完成：

1. 校验模型文件与数据完整性
2. 加载数据并划分训练 / 验证 / 测试集
3. 微调 BERT（3 个 epoch）
4. 保存模型到 `bert_sentiment_model_10class/`
5. 测试推理并生成全部可视化报告

> 所有路径已按项目根目录相对化，无需手动修改代码；在仓库根目录直接运行即可。

### 使用训练好的模型做推理

```python
from transformers import BertTokenizer, BertForSequenceClassification
import torch

tokenizer = BertTokenizer.from_pretrained('bert_sentiment_model_10class', local_files_only=True)
model = BertForSequenceClassification.from_pretrained('bert_sentiment_model_10class', local_files_only=True)
model.eval()

text = "这家服务太差了，等了一个小时还没到！"
inputs = tokenizer(text, return_tensors='pt', truncation=True, max_length=128)
with torch.no_grad():
    outputs = model(**inputs)
pred = torch.argmax(outputs.logits, dim=-1).item()
print(f"情感类别 ID: {pred}")
```

## 效果展示

以下为模型在测试集上的分析报告截图。

### 情感分布饼图

![情感分布饼图](assets/pie_chart.png)

### 正面评论词云图

![正面评论词云图](assets/wordcloud.png)

> 完整交互式报告见 `情感分布饼图.html`（可生成），Excel 报告含预测结果、置信度及低置信度复核工作表。

## 10 个情感类别（数据标签）

| 标签 ID | 类别 | 标签 ID | 类别 |
|:---:|:---:|:---:|:---:|
| 0 | 欣赏赞誉 | 5 | 不满批评 |
| 1 | 希望乐观 | 6 | 消极情绪 |
| 2 | 关怀共情 | 7 | 攻击倾向 |
| 3 | 自我满足 | 8 | 极端负面 |
| 4 | 理性分析 | 9 | 其他无关 |

`data.csv` 格式：`text`（评论原文）+ `label`（0-9 整数标签），UTF-8 编码。

## 当前训练效果

| 指标 | 训练集 | 验证集 |
|:---:|:---:|:---:|
| 损失 | 1.1544 | 1.8439 |
| 准确率 | 0.6138 | 0.3828 |

> 准确率仍有提升空间，主要制约因素是数据量不足。后续将通过持续扩充标注数据、引入辅助标注与半监督学习来改善。

## 项目结构

```
bert/
├── 整合版（本地）.py              # 主程序：数据检查 → 训练 → 推理 → 可视化报告
├── check.py                      # 数据检查小工具（检查缺失标签）
├── data.csv                      # 训练数据（text / label 两列，2558 条微博评论）
├── requirements.txt              # Python 依赖
├── pretrained_models/            # bert-base-chinese 预训练模型（.gitignore 已忽略）
├── bert_sentiment_model_10class/ # 训练好的 10 分类模型（权重已忽略）
├── assets/                       # README 展示图片
└── 废稿图片/                      # 历史废稿与中间产物（已忽略）
```

## 使用训练好的完整模型（可选）

模型权重（约 400MB）超出 GitHub 单文件 100MB 限制，未随仓库上传。如需直接使用训练好的完整模型，可上传到 HuggingFace Hub：

```bash
huggingface-cli login           # 输入 HuggingFace token
huggingface-cli upload 你的用户名/youai-bert-sentiment-10class bert_sentiment_model_10class/
```

之后即可在线加载：

```python
from transformers import BertTokenizer, BertForSequenceClassification
tokenizer = BertTokenizer.from_pretrained("你的用户名/youai-bert-sentiment-10class")
model = BertForSequenceClassification.from_pretrained("你的用户名/youai-bert-sentiment-10class")
```

## 注意事项

- 模型权重文件（`*.safetensors`，约 400MB）已被 `.gitignore` 忽略，不会上传 Git
- Windows 环境下 `DataLoader.num_workers` 已设为 0，规避多进程问题
- 中文字体使用微软雅黑 / 黑体，若词云显示异常请检查系统字体

## 后续改进方向

- 扩充数据集规模，解决准确率瓶颈
- 引入辅助标注模型，支持半监督 / 无监督学习，降低人工标注成本
- 对接多社交平台，开发网页版 / 软件版系统
