# Lab2：命名实体识别（NER）

本项目使用三种模型完成中文与英文的命名实体识别（NER）任务：

1. **HMM（隐马尔可夫模型）** — 纯 NumPy 实现
2. **CRF（条件随机场）** — 基于 python-crfsuite，手写特征模板
3. **Transformer+CRF / BERT+CRF** — PyTorch 实现，CRF 层手写

## 目录结构

```
AI-H-PJ2/
├── HMM/                           # 隐马尔可夫模型
│   ├── util.py                    # 数据加载、词表构建、结果保存
│   ├── hmm.py                     # HMM 类：fit / predict / Viterbi 解码
│   ├── main.py                    # 训练入口（切换语言与路径）
│   ├── inference.py               # 独立推理脚本（加载 .npz 模型）
│   └── model/                     # 训练后的模型权重目录
├── CRF/                           # 条件随机场（手写特征）
│   ├── util.py                    # 数据加载、词表构建、结果保存
│   ├── CRF.py                     # word2features / CRFModel 类（fit / predict）
│   ├── main.py                    # 训练入口（可调 c1/c2/max_iter）
│   ├── inference.py               # 独立推理脚本（加载 .crfsuite 模型）
│   └── model/                     # 训练后的模型权重目录
├── Transformer-CRF/               # Transformer + CRF / BERT + CRF
│   ├── util.py                    # 数据加载、词表构建、验证集构建
│   ├── model.py                   # PositionalEncoding / TransformerCRF / BertCRF
│   ├── main.py                    # 训练入口（USE_BERT 开关切换模型）
│   ├── inference.py               # 独立推理脚本（加载 .pt 模型）
│   └── model/                     # 训练后的模型权重目录
├── NER/                           # 数据集与评测
│   ├── Chinese/                   # 中文数据集（train / validation / test）
│   ├── English/                   # 英文数据集（train / validation / test）
│   ├── result/                    # 各模型预测结果
│   ├── example_data/              # 评估示例
│   ├── check.py                   # 排除 "O" 标签后的实体级别评估
│   └── template_for_crf.utf8      # CRF 特征模板
├── count_O.py                     # 统计数据集中 "O" 标签占比的工具
└── lab2.md                        # 完整实验报告
```

## 环境配置

### HMM（仅需 NumPy）

- Python 3.8+
- NumPy

### CRF

额外安装：

```bash
pip install python-crfsuite scikit-learn
```

### Transformer-CRF / BERT-CRF

需要 PyTorch 和 HuggingFace Transformers：

```bash
pip install torch transformers scikit-learn
```

### 一键安装全部

```bash
pip install numpy python-crfsuite torch transformers scikit-learn
```

## 数据集

NER 数据为 CoNLL 格式（每行 `token  tag`，句间空行分隔），已置于 `NER/` 目录下：

```
NER/
├── Chinese/
│   ├── train.txt         # 中文训练集
│   ├── validation.txt    # 中文验证集
│   ├── test.txt          # 中文测试集（无标签）
│   └── tag.txt           # 中文标签列表（33 种，BMESO 标注）
├── English/
│   ├── train.txt         # 英文训练集
│   ├── validation.txt    # 英文验证集
│   ├── test.txt          # 英文测试集（无标签）
│   └── tag.txt           # 英文标签列表（9 种，BIO 标注）
└── template_for_crf.utf8 # CRF 特征模板（python-crfsuite 用）
```

## 运行方式

### 1. HMM

```bash
cd HMM

# 训练并预测（修改 main.py 顶部的 MODE 切换中文/英文）
python main.py

# 使用已保存模型进行推理
python inference.py
```

### 2. CRF

```bash
cd CRF

# 训练并预测（可在 main.py 中调整 c1、c2、max_iter）
python main.py

# 使用已保存模型进行推理
python inference.py
```

### 3. Transformer+CRF / BERT+CRF

```bash
cd Transformer-CRF

# Transformer+CRF：在 main.py 中设置 USE_BERT=0
# BERT+CRF：在 main.py 中设置 USE_BERT=1
python main.py

# 使用已保存模型进行推理
python inference.py
```

### 统计 O 标签占比

```bash
python count_O.py
```

### 实体级别评估（排除 O 标签）

```bash
cd NER
python check.py
```

## 最佳实验参数

以下为各模型通过调参实验得到的最优配置。

### HMM

| 参数 | 最优值 |
|------|--------|
| Laplace 平滑系数 | 1.0 |
| 中文 micro avg F1 | 0.9094 |
| 英文 micro avg F1 | 0.9346 |

### CRF

| 参数 | 中文最优 | 英文最优 |
|------|---------|---------|
| c1（L1 正则化） | **0.01** | 0.05 |
| c2（L2 正则化） | 0.05 | 0.05 |
| max_iter | 200 | 200 |
| micro avg F1 | **0.9641** | **0.9753** |

> 中文在 c1∈[0.01, 0.1]、c2∈[0.05, 0.1]、max_iter∈[100, 200] 范围内均表现稳定；英文对参数不敏感，多个配置均可达到 F1≈0.9753。

### Transformer+CRF

| 参数 | 中文推荐 | 英文推荐 |
|------|---------|---------|
| D_MODEL | 64~128 | 256 |
| NHEAD | 8 | 8 |
| NUM_LAYERS | 2 | 2 |
| DIM_FEEDFORWARD | 256 | 256 |
| DROPOUT | **0.3** | **0** |
| BATCH_SIZE | **16** | **16** |
| LR | **5e-3** | 1e-3 |
| EPOCHS | 50 | 20 |
| 最优 micro avg F1 | **0.9587** | **0.9568** |

> 随机种子对英文影响较大（seed=24/2026 明显优于 seed=42），中文对种子不敏感。

### BERT+CRF

| 参数 | 中文最优 | 英文最优 |
|------|---------|---------|
| 预训练模型 | bert-base-chinese | bert-base-cased |
| BATCH_SIZE | 32 | 32 |
| EPOCHS | 5 | 10 |
| LR | 2e-5 | 2e-5 |
| MAX_LEN | 256 | 256 |
| micro avg F1 | **0.9793** | **0.9911** |

> BERT 微调极为高效，仅需 2~5 轮即可接近最优；学习率不应超过 1e-4 以免破坏预训练权重。

## 各文件功能说明

### HMM/ — 隐马尔可夫模型

| 文件 | 功能 |
|------|------|
| `util.py` | `load_dataset()` 读取 CoNLL 格式数据；`build_vocab()` 构建词表（`<UNK>` 索引 0）；`save_result()` 保存预测结果；硬编码中英文标签集（TAG_CHN / TAG_ENG） |
| `hmm.py` | `HMM` 类：`fit()` 通过频率统计+归一化得到 π、A、B 参数（Laplace 平滑），`predict()` 批量调用 `predict_one()` 执行 Viterbi 解码 |
| `main.py` | 程序入口：加载数据 → 训练 → 预测 → 输出 F1 → 保存结果。通过顶部 MODE 切换中英文 |
| `inference.py` | 独立推理：加载 `HMM/model/` 中已保存的 `.npz` + `_vocab.txt` 进行预测 |

### CRF/ — 条件随机场（手写特征）

| 文件 | 功能 |
|------|------|
| `util.py` | 数据加载、词表构建、标签集定义，与 HMM 共用相同的工具函数 |
| `CRF.py` | `word2features()` 提取窗口特征（±2 窗口内的词、Bigram、字符级特征、位置标记）；`CRFModel` 类：`fit()` 调用 `pycrfsuite.Trainer` 训练，`predict()` 调用 `tagger.tag()` 进行 Viterbi 解码 |
| `main.py` | 程序入口，可调超参数：`c1`（L1 正则化系数）、`c2`（L2 正则化系数）、`max_iter`（L-BFGS 最大迭代次数） |
| `inference.py` | 独立推理：加载 `CRF/model/` 中已保存的 `.crfsuite` 模型文件进行预测 |

### Transformer-CRF/ — Transformer/BERT + CRF

| 文件 | 功能 |
|------|------|
| `util.py` | 数据加载与预处理，构建词表（PAD=0, UNK=1），为 Transformer/BERT 准备 batch 数据 |
| `model.py` | `PositionalEncoding`：正弦位置编码；`TransformerCRF`：Embedding → TransformerEncoder → Linear → CRF（CRF 层手写，包含 forward 算法和 Viterbi 解码）；`BertCRF`：BERT → Dropout → Linear → CRF，支持子词对齐 |
| `main.py` | 程序入口：`USE_BERT=1` 切换 BERT+CRF，`USE_BERT=0` 切换 Transformer+CRF。支持 Adam + StepLR 学习率调度 + Early Stopping |
| `inference.py` | 独立推理：加载 `Transformer-CRF/model/` 中已保存的 `.pt` + `_config.json` 进行预测 |

### NER/ — 数据集与评测

| 路径 | 功能 |
|------|------|
| `Chinese/train.txt` | 中文训练集（CoNLL 格式） |
| `Chinese/validation.txt` | 中文验证集 |
| `Chinese/test.txt` | 中文测试集（无标签，用于最终预测） |
| `English/train.txt` | 英文训练集（CoNLL 格式） |
| `English/validation.txt` | 英文验证集 |
| `English/test.txt` | 英文测试集（无标签，用于最终预测） |
| `result/` | 各模型在验证集和测试集上的预测结果 |
| `check.py` | 排除 "O" 标签后计算实体的 precision / recall / F1，衡量模型对实体的识别能力 |
| `template_for_crf.utf8` | python-crfsuite 的特征模板文件 |

## 技术要点

### HMM

- 有监督的 MLE 训练：直接对训练集进行频率统计 + 归一化得到 π、A、B 矩阵
- Laplace 平滑（系数 1.0）处理未见词
- 对数空间存储与计算，避免 Viterbi 解码时浮点数下溢

### CRF

- 基于 python-crfsuite（L-BFGS 优化，L1 + L2 正则化）
- 四类手写特征：Unigram（窗口词）、Bigram（相邻词对）、字符级（词长/大小写/前后缀）、位置标记（BOS/EOS）
- 开启 feature.possible_transitions / states 防止数据稀疏导致解码失败

### Transformer+CRF / BERT+CRF

- CRF 层手写：forward 算法计算配分函数 log Z(X)，Viterbi 解码求最优路径
- Transformer 模式：随机初始化，从零训练
- BERT 模式：加载预训练权重，全参数微调；支持子词→原词标签对齐
- 训练策略：Adam 优化器 + StepLR 学习率衰减 + 梯度裁剪 + Early Stopping（best F1）
