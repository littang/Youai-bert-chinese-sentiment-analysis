# 邮爱 · 基于 BERT 的中文评论情感分析系统（10 分类）

> **雏雁计划项目** —— "邮爱"(A review-driven sentiment analysis system)
> 基于 `bert-base-chinese` 微调，对微博等社交平台用户评论进行 **10 类细粒度情感分类**，并通过可视化报告直观呈现评论情感分布。

## 项目背景

本项目前身定位于"基于用户发布消息的心理健康状态评估系统"，经论证后聚焦至**评论情感倾向分析**：相较于深层心理状态，用户在评论中表达的情感更加明确、可量化。系统致力于：

- **赋能内容创作**：为个体创作者提供数据反馈，优化创作方向
- **辅助平台治理**：实时监管评论环境，及时发现并遏制负面情绪蔓延
- **普惠化 NLP**：将情感分析能力普及到缺乏技术支持的中小平台和个体创作者

## 功能特性

- 🎯 **10 类细粒度情感分类**：欣赏赞誉、希望乐观、关怀共情、自我满足、理性分析、不满批评、消极情绪、攻击倾向、极端负面、其他无关
- 🧠 **迁移学习**：采用"预训练 + 微调"范式，基于 `bert-base-chinese`，针对评论"短文本"特点优化训练轮次、学习率等参数
- 📊 **自动可视化报告**：
  - Excel 分析报告（含低置信度样本复核工作表）
  - Plotly 交互式情感分布饼图（HTML）
  - 情感分布柱状图
  - 正面评论词云图（jieba 分词）
  - 预测置信度分布图
- 📚 **专属语料库**：2558 条微博评论（MediaCrawler 爬取 + 人工精标）

## 项目结构

```
bert/
├── 整合版（本地）.py              # 主程序：数据检查 → 训练 → 推理 → 可视化报告
├── check.py                      # 数据检查小工具（检查缺失标签）
├── data.csv                      # 训练数据（text / label 两列，2558 条微博评论）
├── pretrained_models/            # bert-base-chinese 预训练模型（.gitignore 已忽略）
├── bert_sentiment_model_10class/ # 训练好的 10 分类模型（权重已忽略）
└── 废稿图片/                      # 历史废稿与中间产物（已忽略）
```

## 当前训练效果

| 指标 | 训练集 | 验证集 |
|:---:|:---:|:---:|
| 损失 | 1.1544 | 1.8439 |
| 准确率 | 0.6138 | 0.3828 |

> 准确率偏低、验证损失明显高于训练损失，主要制约因素是数据量不足。后续方向是持续扩充标注数据、尝试辅助标注与半监督学习。

## 环境依赖

```bash
pip install torch pandas numpy transformers scikit-learn matplotlib plotly wordcloud jieba openpyxl
```

Python 3.8+，Windows / Linux 均可（脚本已针对 Windows 优化 `DataLoader.num_workers=0`）。

## 从零复现（完整步骤）

### 1. 克隆仓库

```bash
git clone https://github.com/你的用户名/Youai-bert-chinese-sentiment-analysis.git
cd Youai-bert-chinese-sentiment-analysis
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

> 仓库未附带 `requirements.txt` 时，直接用上方"环境依赖"中的命令安装即可。

### 3. 下载预训练模型

脚本从本地加载 `bert-base-chinese`（不支持在线下载），需要先手动下载到本地：

```bash
# 方式一：HuggingFace 下载（国内建议用 hf-mirror）
pip install huggingface_hub
huggingface-cli download bert-base-chinese --local-dir pretrained_models/bert-base-chinese

# 方式二：直接访问 hf-mirror.com 手动下载
#   https://hf-mirror.com/bert-base-chinese
#   需要文件：config.json、vocab.txt、tokenizer_config.json、model.safetensors
```

下载后确保目录结构为：

```
pretrained_models/
└── bert-base-chinese/
    ├── config.json
    ├── vocab.txt
    ├── tokenizer_config.json
    └── model.safetensors
```

### 4. 修改路径配置

打开 `整合版（本地）.py`，修改 `Config` 类中的路径（默认是作者本机绝对路径）：

```python
LOCAL_MODEL_PATH = r'pretrained_models/bert-base-chinese'   # 预训练模型路径
DATA_PATH        = r'data.csv'                               # 数据路径
SAVE_PATH        = r'bert_sentiment_model_10class'           # 模型保存路径
```

> 脚本支持相对路径，确保在项目根目录下运行即可。

### 5. 开始训练

```bash
python 整合版（本地）.py
```

运行后按提示选择是否先修复数据标签（建议选 `y`），随后自动完成：

1. 检查模型文件完整性
2. 加载数据（`text` / `label` 两列）
3. 分层抽样划分训练集 / 验证集 / 测试集（70% / 15% / 15%）
4. 加载 BERT 模型，固定 10 个输出类别
5. 训练 3 个 epoch（batch_size=8，学习率 2e-5，max_length=128）
6. 保存模型到 `bert_sentiment_model_10class/`
7. 测试推理并生成全部可视化报告（Excel / 饼图 / 柱状图 / 词云 / 置信度分布）

### 6. 使用训练好的模型做推理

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
```

### 7.（可选）用训练好的完整模型，而非重新训练

模型权重（约 400MB）超出 GitHub 单文件 100MB 限制，未随仓库上传。如需直接使用训练好的模型，可：

```bash
pip install huggingface_hub
huggingface-cli login   # 输入你的 HuggingFace token
huggingface-cli upload 你的用户名/youai-bert-sentiment-10class bert_sentiment_model_10class/
```

然后在代码中直接加载：

```python
from transformers import BertTokenizer, BertForSequenceClassification
tokenizer = BertTokenizer.from_pretrained("你的用户名/youai-bert-sentiment-10class")
model = BertForSequenceClassification.from_pretrained("你的用户名/youai-bert-sentiment-10class")
```

## 10 个情感类别（数据标签）

| 标签 ID | 类别 | 标签 ID | 类别 |
|:---:|:---:|:---:|:---:|
| 0 | 欣赏赞誉 | 5 | 不满批评 |
| 1 | 希望乐观 | 6 | 消极情绪 |
| 2 | 关怀共情 | 7 | 攻击倾向 |
| 3 | 自我满足 | 8 | 极端负面 |
| 4 | 理性分析 | 9 | 其他无关 |

`data.csv` 格式：`text`（评论原文）+ `label`（0-9 整数标签），UTF-8 编码。

## 数据获取与标注（本项目实践）

- 使用本地部署的爬虫工具 **MediaCrawler**，紧扣时事热点筛选情感色彩鲜明的微博评论
- 采用"少而精"的数据采集策略 + 团队成员人工精标，保证数据纯净度与代表性
- 最终积累 2558 条核心数据

## 注意事项

- 模型权重文件（`*.safetensors`，约 400MB）不适合上传 Git，已被 `.gitignore` 忽略
- Windows 环境下 `DataLoader` 的 `num_workers` 已设为 0 以规避多进程问题
- 中文字体使用微软雅黑 / 黑体，若词云显示异常请检查系统字体
- 训练设备：优先使用 GPU（`CUDA`），无 GPU 时自动回退 CPU（速度较慢）

## 后续改进方向

- 扩充数据集规模，解决准确率瓶颈
- 引入辅助标注模型，支持半监督 / 无监督学习，降低人工标注成本
- 对接多社交平台，开发网页版 / 软件版系统
