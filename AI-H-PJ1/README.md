# Lab1：神经网络实验

本项目包含三个实验：

1. **MLP 拟合 y = sin(x)** — 纯 NumPy 实现
2. **MLP 手写汉字分类**（12 类）— 纯 NumPy 实现
3. **CNN 手写汉字分类**（12 类）— PyTorch 实现

## 目录结构

```
AI-H-PJ1/
├── nn_regression/              # MLP 拟合 sin(x)（纯 NumPy）
│   ├── activation.py           # 激活函数：ReLU, Sigmoid, Tanh, Linear, Softmax
│   ├── entity.py               # Layer 层类和 NeuralNetwork 网络类
│   ├── loss.py                 # 损失函数：MSELoss, CrossEntropyLoss
│   ├── util.py                 # 绘制 loss 曲线工具
│   ├── train_regression.py     # 单次训练脚本
│   ├── run_experiments.py      # 对比实验：深度/宽度/激活函数/学习率/正则化
│   └── load_and_infer.py       # 加载已保存模型进行推理
├── nn_classification/          # MLP 汉字分类（纯 NumPy）
│   ├── activation.py           # 激活函数
│   ├── entity.py               # Layer 层类和 NeuralNetwork 网络类（含 dropout、动量、早停）
│   ├── loss.py                 # 损失函数
│   ├── util.py                 # 绘制 loss 曲线工具
│   ├── train_classification_nn.py   # 基础 MLP + K-Fold 交叉验证
│   ├── train_lxt.py            # MLP + 数据增强 + 早停
│   ├── train_new.py            # 最佳 MLP 配置：深层 Tanh + 数据增强
│   ├── train_with_best_save.py      # 带最优模型自动保存的训练脚本
│   └── ensemble_inference_nn.py     # 集成推理（5 模型投票）
├── cnn_classification/         # CNN 汉字分类（PyTorch）
│   ├── cnn_model.py            # CNN 模型：SimpleCNN, ImprovedCNN, MyCNN, DeeperCNN
│   ├── cnn_data_loader.py      # 数据集加载与数据增强
│   ├── cnn_utils.py            # 最优模型保存/加载工具
│   ├── train_cnn.py            # K-Fold 交叉验证训练
│   ├── run_cnn_experiments.py  # 系统化超参数对比实验
│   └── ensemble_inference_cnn.py    # 集成推理（5 模型投票）
├── test_data/                  # 测试数据集（12 类手写汉字 BMP 图片）
└── lab1.md                     # 完整实验报告
```

## 环境配置

### nn_regression 和 nn_classification

- Python 3.8+
- NumPy
- Matplotlib
- Pillow

### cnn_classification

额外安装 PyTorch 和 torchvision。

### 一键安装

```bash
pip install numpy matplotlib pillow torch torchvision
```

## 数据集

手写汉字图片为 28×28 灰度 BMP 格式，需自行准备并按以下结构放入对应目录：

```
train/                  # 训练数据，不含在本仓库中
├── 1/                  # 第 1 类汉字 BMP 图片
├── 2/                  # 第 2 类汉字 BMP 图片
├── ...
└── 12/                 # 第 12 类汉字 BMP 图片
test_data/              # 测试数据，不含在本仓库中
├── 1/
├── 2/
├── ...
└── 12/
```

> 仓库中已保留空目录结构，添加数据后即可直接运行。

## 运行方式

### 1. MLP 拟合 sin(x)

```bash
cd nn_regression

# 运行所有对比实验（18 组）
python run_experiments.py

# 或单独训练一个模型
python train_regression.py

# 加载已保存模型并推理
python load_and_infer.py
```

### 2. MLP 汉字分类

```bash
cd nn_classification

# 基础 MLP 训练
python train_classification_nn.py

# MLP + 数据增强 + 早停（第二阶段最佳配置）
python train_new.py

# 集成推理（需要先训练并保存 5 个模型）
python ensemble_inference_nn.py
```

### 3. CNN 汉字分类

```bash
cd cnn_classification

# 运行系统化对比实验
python run_cnn_experiments.py

# 训练 DeeperCNN + 数据增强
python train_cnn.py

# 集成推理（需要先训练并保存 5 个模型）
python ensemble_inference_cnn.py
```

## 最佳实验参数

以下为各实验通过系统化对比搜索得到的最优配置。

### MLP 拟合 sin(x)

| 参数 | 最优值 |
|------|--------|
| 网络结构 | [1→128→128→1] |
| 激活函数 | ReLU |
| 学习率 | 0.01（若用 [1→64→64→1] 则 lr=0.05 最优） |
| L2 正则化 | 0（无正则化） |
| 测试 MAE | **0.000428** |

### MLP 汉字分类

| 参数 | 第一阶段最优 | 第二阶段最优 |
|------|------------|------------|
| 网络结构 | [784→128→64→64→12] | [784→256→128→64→32→12] |
| 激活函数 | Tanh | Tanh |
| 学习率 | 0.1 | 0.1 |
| batch_size | 128 | 32 |
| 学习率衰减 | 0.95 / 每 150 步 | — |
| epochs | 1500 | 800（含早停 patience=60） |
| 数据增强 | 无 | 2x（随机平移 ±3px + 高斯噪声 std=0.04） |
| 准确率 | 89.73% ± 0.52% | **95.50% ± 0.77%** |

### CNN 汉字分类（DeeperCNN）

**网络结构：**

```
输入: (1, 28, 28)

Conv1:  1→32,  k3, p1  → BN → ReLU → MaxPool(2,2)  → (32, 14, 14)
Conv2: 32→64,  k3, p1  → BN → ReLU → MaxPool(2,2)  → (64,  7,  7)
Conv3: 64→128, k3, p1  → BN → ReLU                  → (128, 7,  7)  不池化
Conv4:128→256, k3, p1  → BN → ReLU → MaxPool(2,2)  → (256, 3,  3)

Flatten: 256×3×3 = 2304

FC1: 2304 → 512  → ReLU → Dropout(0.7)
FC2:  512 → 256  → ReLU → Dropout(0.7)
FC3:  256 → 128  → ReLU → Dropout(0.7)
FC4:  128 → 12
```

**训练参数：**

| 参数 | 最优值 |
|------|--------|
| Dropout | 0.7 |
| 优化器 | Adam |
| 学习率 | 0.001 |
| batch_size | 128 |
| epochs | 50 |
| 学习率衰减 | StepLR, gamma=0.95, step=10 |
| 数据增强 | 随机旋转 ±5° + 随机平移 ±10% |
| 准确率 | **99.65%** |

## 各文件功能说明

### nn_regression/ — MLP 拟合 sin(x)

| 文件 | 功能 |
|------|------|
| `activation.py` | 激活函数基类及其派生类（ReLU, Sigmoid, Tanh, Linear, Softmax），实现 `forward()` 和 `derivative()` |
| `entity.py` | `Layer` 类：全连接层的前向/反向传播与参数更新；`NeuralNetwork` 类：完整网络的训练（支持 mini-batch、L2 正则化、学习率衰减、早停） |
| `loss.py` | `MSELoss` 用于回归任务，`CrossEntropyLoss` 用于分类任务 |
| `util.py` | 绘制训练 loss 曲线 |
| `train_regression.py` | 使用默认配置训练 sin(x) 拟合模型并保存 checkpoint |
| `run_experiments.py` | 运行 18 组对比实验，覆盖深度、宽度、激活函数、学习率、正则化 |
| `load_and_infer.py` | 加载训练好的 checkpoint 进行推理 |

### nn_classification/ — MLP 汉字分类

| 文件 | 功能 |
|------|------|
| `activation.py` | 激活函数，与 nn_regression 中相同 |
| `entity.py` | `Layer` 类：增加 dropout、动量、多种初始化方式；`NeuralNetwork` 类：增加动量梯度下降 |
| `loss.py` | 损失函数，与 nn_regression 中相同 |
| `util.py` | 绘制训练 loss 曲线 |
| `train_classification_nn.py` | 基础 MLP 分类训练（Tanh 三隐藏层 + Softmax 输出 + 5-Fold 交叉验证） |
| `train_lxt.py` | 增加数据增强（随机平移 + 高斯噪声）、分层 K-Fold、早停、L2 正则化 |
| `train_new.py` | 最佳 MLP 配置：深层 Tanh [784→256→128→64→32→12] + 数据增强 + 早停 |
| `train_with_best_save.py` | 训练脚本，自动追踪并保存历史最优模型（JSON 格式） |
| `ensemble_inference_nn.py` | 加载 5 个fold 模型，使用投票机制进行集成推理 |

### cnn_classification/ — CNN 汉字分类

| 文件 | 功能 |
|------|------|
| `cnn_model.py` | 四个 CNN 架构：`SimpleCNN`（2 层卷积）、`ImprovedCNN`（3 层卷积 + BatchNorm + Dropout）、`MyCNN`（基于实验优化）、`DeeperCNN`（4 层卷积 + 高 Dropout） |
| `cnn_data_loader.py` | `ChineseCharDataset`：从文件夹加载 BMP 图像并转为张量；`AugmentedTensorDataset`：支持动态数据增强（随机旋转 ±5° + 平移 ±10%） |
| `cnn_utils.py` | 最优模型记录管理（JSON）、模型权重保存/加载（`.pth`）、旧模型清理 |
| `train_cnn.py` | 单 epoch 训练、验证评估、K-Fold 交叉验证主循环，支持 Adam/SGD、学习率衰减、数据增强 |
| `run_cnn_experiments.py` | 多阶段系统对比实验：基线对比、优化器对比、训练策略优化、网络结构调整、MyCNN 测试 |
| `ensemble_inference_cnn.py` | 加载 5 个fold 的 `.pth` 模型权重，使用投票机制进行集成推理 |
