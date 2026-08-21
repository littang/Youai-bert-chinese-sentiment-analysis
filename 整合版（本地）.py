import torch
import pandas as pd
import numpy as np
import os
import ssl
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import BertForSequenceClassification, BertTokenizer
from sklearn.model_selection import train_test_split
import warnings
import matplotlib

matplotlib.use('Agg')  # 使用非交互式后端，避免显示问题
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
#解决字体问题

warnings.filterwarnings('ignore')


# ==================== 配置 ====================
import os

# 项目根目录（脚本所在目录）
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


class Config:
    # 使用本地模型（相对项目根目录）
    LOCAL_MODEL_PATH = os.path.join(BASE_DIR, 'pretrained_models', 'bert-base-chinese')

    # 固定设置为10个类别
    NUM_LABELS = 10  # 固定为10个类别

    # 检查模型文件是否存在
    @staticmethod
    def check_model_files():
        """检查必要的模型文件是否存在"""
        required_files = [
            'config.json',
            'vocab.txt',
            'tokenizer_config.json'
        ]

        # 检查权重文件（safetensors 或 pytorch_model.bin）
        weight_files = ['model.safetensors', 'pytorch_model.bin']
        has_weight = False

        print("检查模型文件...")
        for file in weight_files:
            weight_path = os.path.join(Config.LOCAL_MODEL_PATH, file)
            if os.path.exists(weight_path):
                print(f"✓ 找到权重文件: {file}")
                has_weight = True
                break

        if not has_weight:
            print("✗ 错误: 未找到模型权重文件")
            print(f"请确保以下文件之一存在于 {Config.LOCAL_MODEL_PATH}:")
            for file in weight_files:
                print(f"  - {file}")
            return False

        # 检查其他必要文件
        all_good = True
        for file in required_files:
            file_path = os.path.join(Config.LOCAL_MODEL_PATH, file)
            if os.path.exists(file_path):
                print(f"✓ 找到文件: {file}")
            else:
                print(f"✗ 缺少文件: {file}")
                all_good = False

        return all_good

    # 其他配置
    DATA_PATH = os.path.join(BASE_DIR, 'data.csv')
    SAVE_PATH = os.path.join(BASE_DIR, 'bert_sentiment_model_10class')
    BATCH_SIZE = 8  # 如果内存不足，可以减小批大小
    MAX_LENGTH = 128
    EPOCHS = 3
    LEARNING_RATE = 2e-5
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    @staticmethod
    def print_config():
        print("配置信息:")
        print(f"  设备: {Config.DEVICE}")
        print(f"  类别数: {Config.NUM_LABELS}")
        print(f"  批次大小: {Config.BATCH_SIZE}")
        print(f"  最大长度: {Config.MAX_LENGTH}")
        print(f"  训练轮数: {Config.EPOCHS}")
        print(f"  学习率: {Config.LEARNING_RATE}")
        print(f"  保存路径: {Config.SAVE_PATH}")


# ==================== 数据集类 ====================
class SimpleDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

        # 验证标签范围
        unique_labels = np.unique(labels)
        print(f"数据集标签范围: {labels.min()} 到 {labels.max()}")
        print(f"唯一标签数: {len(unique_labels)}")

        # 检查是否有超出范围的标签
        if labels.max() >= Config.NUM_LABELS or labels.min() < 0:
            print(f"警告: 发现超出范围的标签")
            print(f"  允许范围: 0 到 {Config.NUM_LABELS - 1}")
            print(f"  实际范围: {labels.min()} 到 {labels.max()}")

            # 自动重新映射标签
            print("正在重新映射标签...")
            self.labels = self._remap_labels(labels)

    def _remap_labels(self, labels):
        """重新映射标签到0-9范围"""
        # 找到所有唯一标签
        unique_labels = np.unique(labels)

        if len(unique_labels) > Config.NUM_LABELS:
            print(f"错误: 数据中有 {len(unique_labels)} 个唯一标签，但模型只支持 {Config.NUM_LABELS} 个类别")
            print(f"请修改 Config.NUM_LABELS 或清理数据")
            return labels

        # 创建映射
        label_mapping = {}
        for i, label in enumerate(sorted(unique_labels)):
            label_mapping[label] = i

        print(f"标签映射: {label_mapping}")

        # 应用映射
        remapped_labels = np.array([label_mapping[l] for l in labels])

        print(f"重新映射后范围: {remapped_labels.min()} 到 {remapped_labels.max()}")
        return remapped_labels

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = int(self.labels[idx])  # 确保是整数

        # 再次验证标签
        if label >= Config.NUM_LABELS or label < 0:
            print(f"错误: 标签 {label} 超出范围 (0-{Config.NUM_LABELS - 1})")
            label = 0  # 设置为默认值

        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_len,
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }


# ==================== 主程序 ====================
def main():
    print("=" * 60)
    print("BERT情感分析训练程序 (10个类别)")
    print("=" * 60)

    Config.print_config()

    # 1. 检查模型文件
    print("\n[1/6] 检查模型文件...")
    if not Config.check_model_files():
        print("\n请先下载模型文件到以下目录:")
        print(Config.LOCAL_MODEL_PATH)
        print("\n可以从以下地址手动下载:")
        print("https://hf-mirror.com/bert-base-chinese")
        return

    # 2. 加载数据
    print("\n[2/6] 加载数据...")
    try:
        if not os.path.exists(Config.DATA_PATH):
            print(f"数据文件不存在: {Config.DATA_PATH}")
            print("请创建CSV文件，包含'text'和'label'两列")
            return

        df = pd.read_csv(Config.DATA_PATH)
        print(f"数据加载成功，共 {len(df)} 条记录")

        if 'text' not in df.columns or 'label' not in df.columns:
            print("错误: CSV文件必须包含 'text' 和 'label' 两列")
            return

        print(f"标签分布:\n{df['label'].value_counts().sort_index()}")

        # 检查数据中的实际标签数量
        actual_num_labels = len(df['label'].unique())
        print(f"数据中实际有 {actual_num_labels} 个类别")

        if actual_num_labels > Config.NUM_LABELS:
            print(f"警告: 数据中有 {actual_num_labels} 个类别，但模型配置为 {Config.NUM_LABELS} 个类别")
            print("可能会在训练时出现错误")

        # 确保标签是整数
        df['label'] = df['label'].astype(int)

    except Exception as e:
        print(f"数据加载失败: {e}")
        return

    # 3. 划分数据集
    print("\n[3/6] 划分数据集...")
    try:
        # 使用分层抽样确保每个类别都有样本
        train_df, temp_df = train_test_split(
            df,
            test_size=0.3,
            random_state=42,
            stratify=df['label']
        )
        val_df, test_df = train_test_split(
            temp_df,
            test_size=0.5,
            random_state=42,
            stratify=temp_df['label']
        )

        print(f"训练集: {len(train_df)} 条")
        print(f"验证集: {len(val_df)} 条")
        print(f"测试集: {len(test_df)} 条")

    except ValueError as e:
        print(f"分层抽样失败: {e}")
        print("尝试不使用分层抽样...")
        # 如果不支持分层抽样，使用普通划分
        train_df, temp_df = train_test_split(df, test_size=0.3, random_state=42)
        val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42)

        print(f"训练集: {len(train_df)} 条")
        print(f"验证集: {len(val_df)} 条")
        print(f"测试集: {len(test_df)} 条")

    # 4. 加载tokenizer和模型
    print("\n[4/6] 加载BERT模型...")
    try:
        # 加载tokenizer
        tokenizer = BertTokenizer.from_pretrained(
            Config.LOCAL_MODEL_PATH,
            local_files_only=True
        )
        print("✓ Tokenizer加载成功")

        # 加载模型，明确指定10个类别
        print(f"初始化模型，输出类别数: {Config.NUM_LABELS}")
        model = BertForSequenceClassification.from_pretrained(
            Config.LOCAL_MODEL_PATH,
            num_labels=Config.NUM_LABELS,  # 关键修改：固定为10
            local_files_only=True,
            ignore_mismatched_sizes=True  # 忽略可能的尺寸不匹配
        )
        model.to(Config.DEVICE)
        print("✓ 模型加载成功")

        # 验证模型配置
        print(f"模型实际配置的num_labels: {model.config.num_labels}")
        print(f"分类器输出维度: {model.classifier.out_features}")

    except Exception as e:
        print(f"模型加载失败: {e}")
        return

    # 5. 创建数据加载器
    print("\n[5/6] 准备数据加载器...")
    try:
        train_dataset = SimpleDataset(
            train_df['text'].values,
            train_df['label'].values,
            tokenizer,
            Config.MAX_LENGTH
        )

        val_dataset = SimpleDataset(
            val_df['text'].values,
            val_df['label'].values,
            tokenizer,
            Config.MAX_LENGTH
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=Config.BATCH_SIZE,
            shuffle=True,
            num_workers=0  # Windows设为0避免问题
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=Config.BATCH_SIZE,
            shuffle=False,
            num_workers=0
        )

        print("✓ 数据加载器创建成功")

    except Exception as e:
        print(f"数据加载器创建失败: {e}")
        return

    # 6. 训练模型
    print("\n[6/6] 开始训练...")
    optimizer = AdamW(model.parameters(), lr=Config.LEARNING_RATE)

    for epoch in range(Config.EPOCHS):
        print(f"\n--- Epoch {epoch + 1}/{Config.EPOCHS} ---")

        # 训练模式
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0

        for batch_idx, batch in enumerate(train_loader):
            # 移到GPU
            input_ids = batch['input_ids'].to(Config.DEVICE)
            attention_mask = batch['attention_mask'].to(Config.DEVICE)
            labels = batch['labels'].to(Config.DEVICE)

            # 验证标签范围
            if labels.max() >= Config.NUM_LABELS:
                print(f"警告: 批次 {batch_idx} 发现越界标签 {labels.max()}")
                continue

            # 前向传播
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )

            loss = outputs.loss
            train_loss += loss.item()

            # 计算训练准确率
            predictions = torch.argmax(outputs.logits, dim=1)
            train_correct += (predictions == labels).sum().item()
            train_total += labels.size(0)

            # 反向传播
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            # 显示进度
            if (batch_idx + 1) % 10 == 0:
                batch_acc = (predictions == labels).sum().item() / labels.size(0)
                print(f'  批次 {batch_idx + 1}/{len(train_loader)}, '
                      f'损失: {loss.item():.4f}, '
                      f'准确率: {batch_acc:.4f}')

        # 计算训练统计
        avg_train_loss = train_loss / len(train_loader)
        train_accuracy = train_correct / train_total if train_total > 0 else 0

        # 验证
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch['input_ids'].to(Config.DEVICE)
                attention_mask = batch['attention_mask'].to(Config.DEVICE)
                labels = batch['labels'].to(Config.DEVICE)

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )

                val_loss += outputs.loss.item()
                predictions = torch.argmax(outputs.logits, dim=1)
                val_correct += (predictions == labels).sum().item()
                val_total += labels.size(0)

        avg_val_loss = val_loss / len(val_loader) if len(val_loader) > 0 else 0
        val_accuracy = val_correct / val_total if val_total > 0 else 0

        print(f"训练损失: {avg_train_loss:.4f}, 准确率: {train_accuracy:.4f}")
        print(f"验证损失: {avg_val_loss:.4f}, 准确率: {val_accuracy:.4f}")

    # 7. 保存模型
    print("\n保存训练好的模型...")
    os.makedirs(Config.SAVE_PATH, exist_ok=True)
    model.save_pretrained(Config.SAVE_PATH)
    tokenizer.save_pretrained(Config.SAVE_PATH)

    print("\n" + "=" * 60)
    print("训练完成！")
    print(f"模型已保存到: {Config.SAVE_PATH}")
    print("=" * 60)

    # 8. 测试推理并生成可视化报告
    print("\n测试推理功能并生成可视化报告...")
    generate_visualization_report(model, tokenizer, test_df)


def generate_visualization_report(model, tokenizer, test_df):
    """生成可视化报告，保存所有图表到当前文件夹"""

    # 准备一批待分析的评论（使用测试集数据）
    if len(test_df) > 100:
        sample_df = test_df.sample(n=100, random_state=42)
    else:
        sample_df = test_df

    comments = sample_df['text'].tolist()
    true_labels = sample_df['label'].tolist()

    print(f"使用 {len(comments)} 条评论进行分析...")

    results = []
    model.eval()

    # 批量预测并收集结果
    for i, text in enumerate(comments):
        inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=Config.MAX_LENGTH)
        inputs = {k: v.to(Config.DEVICE) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
            confidence, predicted = torch.max(probs, dim=-1)

            # 把结果存下来：原文、预测类别ID、置信度、真实标签
            results.append({
                "原文": text,
                "情感类别": predicted.item(),
                "真实标签": true_labels[i],
                "置信度": confidence.item()
            })

    # 转为 Pandas 表格
    df_results = pd.DataFrame(results)

    # 映射类别ID到具体名称（0-9对应10个类别）
    label_map = {
        0: '欣赏赞誉',
        1: '希望乐观',
        2: '关怀共情',
        3: '自我满足',
        4: '理性分析',
        5: '不满批评',
        6: '消极情绪',
        7: '攻击倾向',
        8: '极端负面',
        9: '其他无关'
    }
    df_results['情感标签'] = df_results['情感类别'].map(label_map)

    # ========== 1. 保存Excel报告 ==========
    excel_filename = "邮爱_情感分析报告.xlsx"
    df_results.to_excel(excel_filename, index=False)
    print(f"✅ Excel报告已保存: {os.path.abspath(excel_filename)}")

    # ========== 2. 生成并保存Plotly饼图 ==========
    try:
        import plotly.express as px

        # 统计各情感的数量
        sentiment_counts = df_results['情感标签'].value_counts().reset_index()
        sentiment_counts.columns = ['情感', '数量']

        # 绘制饼图
        fig_pie = px.pie(
            sentiment_counts,
            values='数量',
            names='情感',
            title='📊 用户评论情感分布概览',
            hole=0.4,
            color_discrete_sequence=px.colors.qualitative.Pastel
        )

        # 保存为HTML文件（交互式）
        pie_html_filename = "情感分布饼图.html"
        fig_pie.write_html(pie_html_filename)
        print(f"✅ 交互式饼图已保存: {os.path.abspath(pie_html_filename)}")

    except ImportError:
        print("⚠️ 未安装plotly，跳过饼图生成")
        print("   安装命令: pip install plotly")

    # ========== 3. 生成并保存柱状图（matplotlib）==========
    try:
        plt.figure(figsize=(12, 6))
        sentiment_counts_plot = df_results['情感标签'].value_counts()
        bars = plt.bar(sentiment_counts_plot.index, sentiment_counts_plot.values, color='skyblue', edgecolor='navy')
        plt.title('用户评论情感分布统计', fontsize=16, fontweight='bold')
        plt.xlabel('情感类别', fontsize=12)
        plt.ylabel('评论数量', fontsize=12)
        plt.xticks(rotation=45, ha='right')

        # 在柱子上添加数值标签
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width() / 2., height,
                     f'{int(height)}',
                     ha='center', va='bottom', fontsize=10)

        plt.tight_layout()
        bar_filename = "情感分布柱状图.png"
        plt.savefig(bar_filename, dpi=300, bbox_inches='tight')
        print(f"✅ 柱状图已保存: {os.path.abspath(bar_filename)}")
        plt.close()

    except Exception as e:
        print(f"⚠️ 柱状图生成失败: {e}")

    # ========== 4. 生成并保存词云图 ==========
    try:
        from wordcloud import WordCloud
        import jieba  # 中文分词库

        # 提取正面评论（欣赏赞誉类别）
        positive_texts = " ".join(df_results[df_results['情感标签'] == '欣赏赞誉']['原文'].astype(str))

        if len(positive_texts) > 10:  # 确保有内容
            # 中文分词
            cut_text = " ".join(jieba.cut(positive_texts))

            # 尝试使用常见中文字体
            font_paths = [
                'msyh.ttc',  # 微软雅黑
                'simhei.ttf',  # 黑体
                'simsun.ttc',  # 宋体
                'C:/Windows/Fonts/msyh.ttc',  # Windows完整路径
                'C:/Windows/Fonts/simhei.ttf',
            ]

            font_path = None
            for fp in font_paths:
                if os.path.exists(fp):
                    font_path = fp
                    break

            if font_path is None:
                print("⚠️ 未找到中文字体，词云可能显示异常")
                font_path = None

            # 生成词云
            wc = WordCloud(
                font_path=font_path,
                background_color='white',
                max_words=100,
                width=1200,
                height=800,
                collocations=False
            ).generate(cut_text)

            plt.figure(figsize=(15, 10))
            plt.imshow(wc, interpolation='bilinear')
            plt.axis('off')
            plt.title("用户都在夸什么？（欣赏赞誉类评论词云）", fontsize=16, fontweight='bold')

            wordcloud_filename = "正面评论词云图.png"
            plt.savefig(wordcloud_filename, dpi=300, bbox_inches='tight')
            print(f"✅ 词云图已保存: {os.path.abspath(wordcloud_filename)}")
            plt.close()
        else:
            print("⚠️ 正面评论样本不足，跳过词云生成")

    except ImportError:
        print("⚠️ 未安装wordcloud或jieba，跳过词云生成")
        print("   安装命令: pip install wordcloud jieba")
    except Exception as e:
        print(f"⚠️ 词云图生成失败: {e}")

    # ========== 5. 生成置信度分布图 ==========
    try:
        plt.figure(figsize=(10, 6))
        plt.hist(df_results['置信度'], bins=20, color='lightgreen', edgecolor='black', alpha=0.7)
        plt.title('模型预测置信度分布', fontsize=16, fontweight='bold')
        plt.xlabel('置信度', fontsize=12)
        plt.ylabel('样本数量', fontsize=12)
        plt.axvline(x=0.6, color='red', linestyle='--', label='低置信度阈值(0.6)')
        plt.legend()

        conf_filename = "置信度分布图.png"
        plt.savefig(conf_filename, dpi=300, bbox_inches='tight')
        print(f"✅ 置信度分布图已保存: {os.path.abspath(conf_filename)}")
        plt.close()

    except Exception as e:
        print(f"⚠️ 置信度分布图生成失败: {e}")

    # ========== 6. 输出低置信度样本 ==========
    low_confidence = df_results[df_results['置信度'] < 0.6]
    print(f"\n⚠️ 发现 {len(low_confidence)} 条低置信度评论（<0.6），建议人工复核")

    if len(low_confidence) > 0:
        # 保存低置信度样本到单独的工作表
        with pd.ExcelWriter(excel_filename, engine='openpyxl', mode='a') as writer:
            low_confidence.to_excel(writer, sheet_name='低置信度样本', index=False)
        print(f"   已添加到Excel的'低置信度样本'工作表")

    print("\n" + "=" * 60)
    print("📁 所有文件已保存到当前目录:")
    print(f"   {os.getcwd()}")
    print("=" * 60)


# ==================== 单独的数据修复函数 ====================
def fix_data_labels():
    """修复数据标签，确保在0-9范围内"""
    print("数据标签修复工具")
    print("=" * 60)

    data_path = Config.DATA_PATH

    if not os.path.exists(data_path):
        print(f"文件不存在: {data_path}")
        return

    try:
        df = pd.read_csv(data_path)
        print(f"加载数据: {len(df)} 条记录")

        if 'label' not in df.columns:
            print("错误: 没有'label'列")
            return

        # 原始标签统计
        original_labels = sorted(df['label'].unique())
        print(f"原始标签: {original_labels}")
        print(f"原始标签数: {len(original_labels)}")

        # 如果标签数超过10，进行截断或合并
        if len(original_labels) > Config.NUM_LABELS:
            print(f"警告: 标签数({len(original_labels)})超过{Config.NUM_LABELS}")
            print("将进行标签重新映射...")

            # 方法1: 将多出的标签合并到其他类别
            # 这里简单地将超过9的标签映射到0-9
            df['label'] = df['label'].apply(lambda x: x % Config.NUM_LABELS)

        # 确保标签是0-9的整数
        df['label'] = df['label'].astype(int)
        df['label'] = df['label'].apply(lambda x: max(0, min(x, Config.NUM_LABELS - 1)))

        # 保存修复后的数据
        fixed_path = data_path.replace('.csv', '_fixed_10class.csv')
        df.to_csv(fixed_path, index=False, encoding='utf-8')

        print(f"\n修复完成！")
        print(f"修复后标签范围: {df['label'].min()} 到 {df['label'].max()}")
        print(f"保存到: {fixed_path}")

        # 更新配置使用修复后的数据
        Config.DATA_PATH = fixed_path
        print(f"已更新数据路径为: {Config.DATA_PATH}")

    except Exception as e:
        print(f"数据修复失败: {e}")


if __name__ == "__main__":
    # 设置SSL环境
    ssl._create_default_https_context = ssl._create_unverified_context
    os.environ['REQUESTS_CA_BUNDLE'] = ''

    # 可选：修复数据标签
    fix_choice = input("是否先修复数据标签？(y/n): ").strip().lower()
    if fix_choice == 'y':
        fix_data_labels()

    # 训练模型（main函数会训练并保存模型）
    main()

    # 训练完成后，直接生成可视化报告（无需再次加载模型，因为 main() 已经训练并保存了模型）
    print("\n" + "=" * 60)
    print("训练完成，正在生成可视化报告...")
    print("=" * 60)

    # 加载训练好的模型和 tokenizer
    MODEL_PATH = os.path.join(BASE_DIR, 'bert_sentiment_model_10class')
    if not os.path.exists(MODEL_PATH):
        print(f"错误：模型保存失败，找不到 {MODEL_PATH}")
        exit(1)

    tokenizer = BertTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    model = BertForSequenceClassification.from_pretrained(MODEL_PATH, local_files_only=True)
    model.to(Config.DEVICE)
    print("✓ 模型加载成功")

    # 加载测试数据（使用 Config.DATA_PATH，已被修复函数更新）
    df = pd.read_csv(Config.DATA_PATH)
    from sklearn.model_selection import train_test_split
    train_df, temp_df = train_test_split(df, test_size=0.3, random_state=42)
    val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42)

    # 生成可视化报告
    generate_visualization_report(model, tokenizer, test_df)