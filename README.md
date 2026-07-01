# 25-26春人工智能（H）项目合集

本仓库包含复旦大学25-26春人工智能（H）的两个项目，涵盖神经网络基础和实体命名识别。

## 项目列表

| 项目 | 任务 | 核心模型 | 框架 |
|------|------|---------|------|
| [AI-H-PJ1](./AI-H-PJ1/) | 神经网络回归与图像分类 | MLP / CNN | NumPy / PyTorch |
| [AI-H-PJ2](./AI-H-PJ2/) | 命名实体识别（NER） | HMM / CRF / Transformer-CRF / BERT-CRF | NumPy / python-crfsuite / PyTorch |

## 项目简介

### [AI-H-PJ1](./AI-H-PJ1/) — 神经网络回归与图像分类

- **MLP 拟合 y = sin(x)**：纯 NumPy 从零实现全连接神经网络，包括前向/反向传播、激活函数、损失函数、参数初始化、L2 正则化、学习率衰减及早停机制。系统对比了深度、宽度、激活函数、学习率和正则化强度对拟合精度的影响。
- **MLP 手写汉字分类**：将 MLP 框架扩展至 12 类手写汉字图像分类（28×28 灰度图），引入 Softmax + 交叉熵、动量梯度下降、数据增强、Dropout 等技巧，通过 5-Fold 交叉验证评估泛化性能。
- **CNN 手写汉字分类**：使用 PyTorch 构建多个 CNN 架构（SimpleCNN → ImprovedCNN → DeeperCNN），加入 BatchNorm、Dropout、数据增强与学习率衰减，系统对比不同结构与超参数的分类效果。

### [AI-H-PJ2](./AI-H-PJ2/) — 命名实体识别（NER）

- **HMM**：纯 NumPy 实现隐马尔可夫模型，通过频率统计 + Laplace 平滑估计参数，Viterbi 算法解码最优标签序列。
- **CRF**：基于 python-crfsuite 的条件随机场，手写四类特征模板（Unigram、Bigram、字符级、位置标记），L-BFGS 优化 + L1/L2 正则化。
- **Transformer+CRF / BERT+CRF**：PyTorch 实现，CRF 解码层完全手写（forward 算法 + Viterbi），支持随机初始化的 Transformer 编码器或预训练 BERT 微调。
- 所有模型均覆盖中文（BMESO，33 种标签）和英文（BIO，9 种标签）两个数据集。

## 环境配置

各项目依赖略有不同，详见各子目录中的 README。全局最小安装：

```bash
pip install numpy matplotlib pillow python-crfsuite scikit-learn torch transformers
```

## 项目结构

```
PJ-Github/
├── AI-H-PJ1/              # 神经网络回归与图像分类
│   ├── nn_regression/      # MLP 拟合 sin(x)（纯 NumPy）
│   ├── nn_classification/  # MLP 手写汉字分类（纯 NumPy）
│   ├── cnn_classification/ # CNN 手写汉字分类（PyTorch）
│   ├── test_data/          # 测试数据集
|   ├── train/              # 训练数据集
│   ├── README.md           # 项目说明
│   └── lab1.md             # 完整实验报告
├── AI-H-PJ2/              # 命名实体识别
│   ├── HMM/                # 隐马尔可夫模型
│   ├── CRF/                # 条件随机场
│   ├── Transformer-CRF/    # Transformer / BERT + CRF
│   ├── NER/                # 数据集与评测脚本
│   ├── README.md           # 项目说明
│   └── lab2.md             # 完整实验报告
└── README.md              # 本文件
```

## 实验报告

各项目的详细实验报告（含实验目标、方法、结果和分析）以 Markdown 格式存放于对应目录下：

- AI-H-PJ1：[lab1.md](./AI-H-PJ1/lab1.md)
- AI-H-PJ2：[lab2.md](./AI-H-PJ2/lab2.md)
