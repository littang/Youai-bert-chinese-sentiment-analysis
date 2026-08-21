# 邮爱 · BERT 中文情感分析（10 分类）

基于 `bert-base-chinese` 微调的 **10 类中文评论情感分析模型**，用于对外卖平台"邮爱"的用户评论进行情感分类与可视化分析。

## 功能特性

- 🎯 **10 类细粒度情感分类**：欣赏赞誉、希望乐观、关怀共情、自我满足、理性分析、不满批评、消极情绪、攻击倾向、极端负面、其他无关
- 🧠 **BERT 微调**：使用 `bert-base-chinese` 预训练模型 + 全参微调，分层抽样划分训练 / 验证 / 测试集
- 📊 **自动可视化报告**：
  - Excel 分析报告（含低置信度样本复核工作表）
  - Plotly 交互式情感分布饼图（HTML）
  - 情感分布柱状图
  - 正面评论词云图（jieba 分词）
  - 预测置信度分布图

## 项目结构

```
bert/
├── 整合版（本地）.py              # 主程序：训练 + 推理 + 可视化报告
├── check.py                      # 数据检查小工具
├── data.csv                      # 训练数据（text / label 两列，约 2500 条评论）
├── pretrained_models/            # 预训练模型目录（.gitignore 已忽略）
├── bert_sentiment_model_10class/ # 训练好的 10 分类模型（权重已忽略）
└── 废稿图片/                      # 历史废稿与中间产物（已忽略）
```

## 环境依赖

```bash
pip install torch pandas numpy transformers scikit-learn matplotlib plotly wordcloud jieba openpyxl
```

## 使用方法

### 1. 准备预训练模型

下载 `bert-base-chinese` 到 `pretrained_models/bert-base-chinese` 目录（含 `config.json`、`vocab.txt`、`model.safetensors` 等），可从 [hf-mirror.com](https://hf-mirror.com/bert-base-chinese) 获取。

### 2. 准备数据

`data.csv` 需包含两列：

| text | label |
|------|-------|
| 好评内容 | 0 |
| 差评内容 | 5 |

> 标签范围 0-9，对应上方的 10 个情感类别。若标签超出范围，程序会提示修复。

### 3. 修改配置

在 `整合版（本地）.py` 的 `Config` 类中修改：

```python
LOCAL_MODEL_PATH = r'你的bert-base-chinese路径'
DATA_PATH        = r'你的data.csv路径'
SAVE_PATH        = r'模型保存路径'
```

### 4. 训练

```bash
python 整合版（本地）.py
```

运行后按提示选择是否先修复数据标签（建议选 `y`），随后自动完成训练、保存模型并生成全部可视化报告。

## 10 个情感类别

| 标签 ID | 类别 | 标签 ID | 类别 |
|:---:|:---:|:---:|:---:|
| 0 | 欣赏赞誉 | 5 | 不满批评 |
| 1 | 希望乐观 | 6 | 消极情绪 |
| 2 | 关怀共情 | 7 | 攻击倾向 |
| 3 | 自我满足 | 8 | 极端负面 |
| 4 | 理性分析 | 9 | 其他无关 |

## 注意事项

- 模型权重文件（`*.safetensors`，约 400MB）不适合上传 Git，已被 `.gitignore` 忽略
- Windows 环境下 `DataLoader` 的 `num_workers` 已设为 0 以规避多进程问题
- 中文字体使用微软雅黑 / 黑体，若词云显示异常请检查系统字体
