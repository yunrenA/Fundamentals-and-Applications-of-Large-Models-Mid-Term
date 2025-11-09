# Transformer 机器翻译项目

基于 Transformer 架构的英德机器翻译系统，使用 PyTorch 实现，在 IWSLT2017 (en-de) 数据集上进行训练和评估。
---

## 项目结构

```
homework/
├── README.md                   # 项目文档
├── environment.yml             # Conda 环境配置文件
├── train.py                    # 训练脚本
├── test_bleu.py               # 测试脚本
├── src/                       # 源代码目录
│   ├── __init__.py
│   ├── __pycache__/
│   └── model/
│       ├── __init__.py
│       ├── __pycache__/
│       └── transformer.py     # Transformer 模型实现
└── results/                   # 实验结果保存目录
    ├── No posion encoding/    # 无位置编码实验结果
    │   ├── bleu_curve.png
    │   ├── loss_curve.png
    │   ├── ppl_curve.png
    │   ├── test_results.txt
    │   └── transformer_model_best_bleu.pt
    ├── Sine position encoding/  # 正弦位置编码实验结果
    │   ├── bleu_curve.png
    │   ├── loss_curve.png
    │   ├── ppl_curve.png
    │   ├── test_results.txt
    │   └── transformer_model_best_bleu.pt
    └── Rope/                  # RoPE 位置编码实验结果
        ├── bleu_curve.png
        ├── loss_curve.png
        ├── ppl_curve.png
        ├── test_results.txt
        └── transformer_model_best_bleu.pt
```

---

## 环境配置

### 方法 1: 使用 Conda（推荐）

```bash
# 创建并激活环境
conda env create -f environment.yml
conda activate LLM

# 下载 Spacy 语言模型（必需）
python -m spacy download en_core_web_sm
python -m spacy download de_core_news_sm
```


### 主要依赖项

- Python 3.10
- PyTorch 2.9.0
- datasets 2.16.1 (Hugging Face)
- spacy 3.8.8
- sacrebleu 2.5.1
- matplotlib 3.10.7

---

## 数据集

本项目使用 **IWSLT2017 英德翻译数据集**，该数据集会通过 Hugging Face Datasets 自动下载。

- **训练集**: 约 206k 句对
- **验证集**: 约 888 句对
- **测试集**: 约 1,568 句对
- **语言方向**: 英语 → 德语

---

## 模型架构

本项目实现了标准的 Transformer 架构，包含以下核心组件：

### 基础架构
- **编码器-解码器结构**: 各包含 2 层
- **多头注意力机制**: 4 个注意力头
- **前馈网络**: 隐藏层维度 512
- **模型维度 (d_model)**: 128
- **Dropout**: 0.1

### 位置编码选项
1. **正弦位置编码** (默认): 标准的 Transformer 位置编码
2. **RoPE (旋转位置编码)**: 相对位置编码，适用于长序列
3. **无位置编码**: 用于消融实验

### 关键特性
- **梯度裁剪**: 防止梯度爆炸 (max_norm=1.0)
- **学习率预热**: 2000 步 warmup
- **Top-5 模型保存**: 自动保存 BLEU 分数最高的 5 个检查点
- **词表大小**: 
  - 源语言 (英语): ~8k tokens
  - 目标语言 (德语): ~14k tokens

---

## 使用方法

### 训练模型

#### 基础训练（使用 RoPE）

```bash
python train.py
```

#### 自定义配置

编辑 `train.py` 中的 `config` 字典：

```python
config = {
    "d_model": 128,           # 模型维度
    "h": 4,                   # 注意力头数
    "d_ff": 512,              # 前馈网络维度
    "num_layers": 2,          # 编码器/解码器层数
    "dropout": 0.1,           # Dropout 概率
    "batch_size": 64,         # 批大小
    "lr": 3e-4,               # 学习率
    "num_epochs": 30,         # 训练轮数
    "grad_clip": 1.0,         # 梯度裁剪阈值
    "model_save_path": "./transformer_model.pt"  # 模型保存路径
}
```

修改模型初始化参数：

```python
model = Transformer(
    src_vocab_size=SRC_VOCAB_SIZE,
    tgt_vocab_size=TGT_VOCAB_SIZE,
    d_model=config["d_model"],
    h=config["h"],
    d_ff=config["d_ff"],
    dropout=config["dropout"],
    num_layers=config["num_layers"],
    use_rope=True,  # 使用 RoPE: True, 使用正弦编码: False
    disable_positional_encoding=False  # 禁用所有位置编码: True
).to(device)
```

#### 训练输出

训练过程中会显示：
```
--- Epoch 1/30 ---
  [训练] Epoch 平均损失: 4.2345, 耗时: 180.23s
  [验证] Epoch 平均损失: 3.8765, 困惑度(PPL): 48.34, BLEU: 5.36
  [保存] New top-5 model saved: results/model_epoch_1_bleu_5.36.pt
```

训练完成后会生成：
- `results/loss_curve.png` - 损失曲线
- `results/bleu_curve.png` - BLEU 分数曲线
- `results/ppl_curve.png` - 困惑度曲线
- `transformer_model_best_bleu.pt` - 最佳模型

---

### 测试模型

#### 基础测试

```bash
python test_bleu.py --checkpoint results/transformer_model_best_bleu.pt
```

#### 完整参数说明

```bash
python test_bleu.py \
    --checkpoint <模型路径> \
    --batch_size 32 \
    --d_model 128 \
    --h 4 \
    --d_ff 512 \
    --num_layers 2 \
    --dropout 0.1 \
    --use_rope \                          # 如果模型使用了 RoPE
    --disable_positional_encoding \       # 如果模型禁用了位置编码
    --num_examples 10 \                   # 展示的翻译示例数量
    --save_results test_results.txt       # 结果保存文件
```

#### 测试输出示例

```
测试集 BLEU 分数: 19.98
================================================================================

示例 1:
  [英文原文 (EN)]: Thank you very much for your attention.
  [模型生成 (DE)]: Vielen Dank für Ihre Aufmerksamkeit.
  [参考答案 (DE)]: Vielen herzlichen Dank für Ihre Aufmerksamkeit.
--------------------------------------------------------------------------------
示例 2:
  [英文原文 (EN)]: This is a test sentence.
  [模型生成 (DE)]: Das ist ein Testsatz.
  [参考答案 (DE)]: Dies ist ein Testsatz.
--------------------------------------------------------------------------------
...

结果已保存到: test_results.txt
```

---

## 模型结果



### 保存的检查点

训练过程中自动保存的 Top-5 模型：

```
results/
├── model_epoch_6_bleu_19.98.pt   # 最佳模型
├── model_epoch_5_bleu_19.47.pt
├── model_epoch_7_bleu_19.66.pt
├── model_epoch_9_bleu_19.12.pt
└── model_epoch_4_bleu_19.68.pt
```

---

## 实验对比

### 位置编码方式对比

项目中进行了不同位置编码方式的对比实验：

#### 1. 正弦位置编码 (Sine Position Encoding)

```python
use_rope=False
disable_positional_encoding=False
```

结果位于 `results/Sine position encoding/`

- **BLEU 分数**: 查看 `test_results.txt`
- **训练曲线**: `loss_curve.png`, `bleu_curve.png`, `ppl_curve.png`

#### 2. 无位置编码 (No Position Encoding)

```python
use_rope=False
disable_positional_encoding=True
```

结果位于 `results/No posion encoding/`

- **BLEU 分数**: 查看 `test_results.txt`
- **训练曲线**: `loss_curve.png`, `bleu_curve.png`, `ppl_curve.png`

#### 3. RoPE (Rotary Position Embedding) - 默认配置

```python
use_rope=True
disable_positional_encoding=False
```

结果位于 `results/` 根目录

### 查看实验结果

```bash
# 查看正弦位置编码结果
cat "results/Sine position encoding/test_results.txt"

# 查看无位置编码结果
cat "results/No posion encoding/test_results.txt"

# 查看训练曲线（使用图片查看器）
xdg-open results/Sine\ position\ encoding/bleu_curve.png
xdg-open results/No\ posion\ encoding/bleu_curve.png
```

