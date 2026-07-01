import torch
import torch.nn as nn


class SimpleCNN(nn.Module):
    """
    最简单的CNN架构
    
    网络结构：
    输入: (batch_size, 1, 28, 28) - 灰度图像
    
    卷积层1: 1 -> 16 通道，3x3卷积核
    池化层1: 2x2最大池化 -> 图像尺寸减半 (28x28 -> 14x14)
    
    卷积层2: 16 -> 32 通道，3x3卷积核  
    池化层2: 2x2最大池化 -> 图像尺寸再减半 (14x14 -> 7x7)
    
    展平: 32*7*7 = 1568 维向量
    全连接层1: 1568 -> 128
    全连接层2: 128 -> 12 (输出12个类别的分数)
    """
    
    def __init__(self, num_classes=12):
        super(SimpleCNN, self).__init__()
        
        # 第一个卷积块
        self.conv1 = nn.Conv2d(
            in_channels=1,      # 输入通道数：灰度图像只有1个通道
            out_channels=16,    # 输出通道数：使用16个卷积核，提取16种特征
            kernel_size=3,      # 卷积核大小：3x3
            stride=1,           # 步长：每次移动1个像素
            padding=1           # 填充：保持图像尺寸不变（28x28 -> 28x28）
        )
        self.relu1 = nn.ReLU()  # 激活函数：引入非线性
        self.pool1 = nn.MaxPool2d(
            kernel_size=2,      # 池化窗口大小：2x2
            stride=2            # 步长：2，图像尺寸减半（28x28 -> 14x14）
        )
        
        # 第二个卷积块
        self.conv2 = nn.Conv2d(
            in_channels=16,     # 输入：上一层的16个通道
            out_channels=32,    # 输出：32个通道
            kernel_size=3,
            stride=1,
            padding=1           # 14x14 -> 14x14
        )
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(
            kernel_size=2,
            stride=2            # 14x14 -> 7x7
        )
        
        #  分类部分（全连接层）
        # 计算展平后的维度：32通道 * 7高 * 7宽 = 1568
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(128, num_classes)
        
    def forward(self, x):
        """
        前向传播
        参数:
            x: (batch_size, 1, 28, 28) 输入图像
        返回:
            out: (batch_size, num_classes) 每个类别的得分
        """
        # 第一个卷积块
        x = self.conv1(x)       # (batch, 1, 28, 28) -> (batch, 16, 28, 28)
        x = self.relu1(x)       # 激活
        x = self.pool1(x)       # (batch, 16, 28, 28) -> (batch, 16, 14, 14)
        
        # 第二个卷积块
        x = self.conv2(x)       # (batch, 16, 14, 14) -> (batch, 32, 14, 14)
        x = self.relu2(x)       # 激活
        x = self.pool2(x)       # (batch, 32, 14, 14) -> (batch, 32, 7, 7)
        
        # 展平：将3D特征图转为1D向量
        x = x.view(x.size(0), -1)  # (batch, 32, 7, 7) -> (batch, 1568)
        
        # 全连接层
        x = self.fc1(x)         # (batch, 1568) -> (batch, 128)
        x = self.relu3(x)       # 激活
        x = self.fc2(x)         # (batch, 128) -> (batch, 12)
        
        return x


class ImprovedCNN(nn.Module):
    """
    改进版CNN - 添加了BatchNorm和Dropout
    
    改进点：
    1. BatchNorm：加速训练，稳定梯度
    2. Dropout：防止过拟合
    3. 更深的网络：3个卷积块
    """
    
    def __init__(self, num_classes=12, dropout_rate=0.5):
        super(ImprovedCNN, self).__init__()
        
        # 卷积块1: 1 -> 32 通道
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)  # BatchNorm：归一化，加速收敛
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2, 2)  # 28x28 -> 14x14
        
        # 卷积块2: 32 -> 64 通道
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2, 2)  # 14x14 -> 7x7
        
        # 卷积块3: 64 -> 128 通道
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(2, 2)  # 7x7 -> 3x3
        
        # 全连接层
        self.fc1 = nn.Linear(128 * 3 * 3, 256)
        self.relu4 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout_rate)  # Dropout：随机丢弃神经元，防止过拟合
        
        self.fc2 = nn.Linear(256, 128)
        self.relu5 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout_rate)
        
        self.fc3 = nn.Linear(128, num_classes)
        
    def forward(self, x):
        # 卷积块1
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.pool1(x)
        
        # 卷积块2
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu2(x)
        x = self.pool2(x)
        
        # 卷积块3
        x = self.conv3(x)
        x = self.bn3(x)
        x = self.relu3(x)
        x = self.pool3(x)
        
        # 展平
        x = x.view(x.size(0), -1)
        
        # 全连接层
        x = self.fc1(x)
        x = self.relu4(x)
        x = self.dropout1(x)
        
        x = self.fc2(x)
        x = self.relu5(x)
        x = self.dropout2(x)
        
        x = self.fc3(x)
        
        return x


class MyCNN(nn.Module):
    """
    我的最佳CNN配置
    基于实验结果优化的模型
    
    根据你的实验，99%准确率的最佳配置
    可以随时更新这个类来保存你找到的最佳架构
    """
    
    def __init__(self, num_classes=12, dropout_rate=0.7):
        super(MyCNN, self).__init__()
        
        # 卷积块1: 1 -> 32 通道
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2, 2)  # 28x28 -> 14x14
        
        # 卷积块2: 32 -> 64 通道
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2, 2)  # 14x14 -> 7x7
        
        # 卷积块3: 64 -> 128 通道
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(2, 2)  # 7x7 -> 3x3
        
        # 全连接层
        self.fc1 = nn.Linear(128 * 3 * 3, 256)
        self.relu4 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout_rate)
        
        self.fc2 = nn.Linear(256, 128)
        self.relu5 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout_rate)
        
        self.fc3 = nn.Linear(128, num_classes)
        
    def forward(self, x):
        # 卷积块1
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.pool1(x)
        
        # 卷积块2
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu2(x)
        x = self.pool2(x)
        
        # 卷积块3
        x = self.conv3(x)
        x = self.bn3(x)
        x = self.relu3(x)
        x = self.pool3(x)
        
        # 展平
        x = x.view(x.size(0), -1)
        
        # 全连接层
        x = self.fc1(x)
        x = self.relu4(x)
        x = self.dropout1(x)
        
        x = self.fc2(x)
        x = self.relu5(x)
        x = self.dropout2(x)
        
        x = self.fc3(x)
        
        return x


class DeeperCNN(nn.Module):
    """
    更深的CNN - 4层卷积网络
    
    目标：通过增加网络深度来冲击99.7%准确率
    架构：1 -> 32 -> 64 -> 128 -> 256（4层卷积）
    
    特点：
    1. 4个卷积块，逐层增加通道数
    2. 每层使用BatchNorm稳定训练
    3. 高Dropout率（0.7）防止过拟合
    4. 更深的特征提取能力
    """
    
    def __init__(self, num_classes=12, dropout_rate=0.7):
        super(DeeperCNN, self).__init__()
        
        # 卷积块1: 1 -> 32 通道
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2, 2)  # 28x28 -> 14x14
        
        # 卷积块2: 32 -> 64 通道
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2, 2)  # 14x14 -> 7x7
        
        # 卷积块3: 64 -> 128 通道
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.relu3 = nn.ReLU()
        # 不池化，保持7x7（避免特征图太小）
        
        # 卷积块4: 128 -> 256 通道
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        self.relu4 = nn.ReLU()
        self.pool4 = nn.MaxPool2d(2, 2)  # 7x7 -> 3x3
        
        # 全连接层（256 * 3 * 3 = 2304）
        self.fc1 = nn.Linear(256 * 3 * 3, 512)  # 更宽的FC层
        self.relu5 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout_rate)
        
        self.fc2 = nn.Linear(512, 256)
        self.relu6 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout_rate)
        
        self.fc3 = nn.Linear(256, 128)
        self.relu7 = nn.ReLU()
        self.dropout3 = nn.Dropout(dropout_rate)
        
        self.fc4 = nn.Linear(128, num_classes)
        
    def forward(self, x):
        # 卷积块1
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.pool1(x)
        
        # 卷积块2
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu2(x)
        x = self.pool2(x)
        
        # 卷积块3
        x = self.conv3(x)
        x = self.bn3(x)
        x = self.relu3(x)
        # 不池化
        
        # 卷积块4
        x = self.conv4(x)
        x = self.bn4(x)
        x = self.relu4(x)
        x = self.pool4(x)
        
        # 展平
        x = x.view(x.size(0), -1)
        
        # 全连接层
        x = self.fc1(x)
        x = self.relu5(x)
        x = self.dropout1(x)
        
        x = self.fc2(x)
        x = self.relu6(x)
        x = self.dropout2(x)
        
        x = self.fc3(x)
        x = self.relu7(x)
        x = self.dropout3(x)
        
        x = self.fc4(x)
        
        return x


# # ================================================================
# #  LeNet-5
# #  论文：LeCun et al., "Gradient-Based Learning Applied to
# #        Document Recognition", 1998
# #
# #  原始输入：32x32 灰度图（MNIST用的是28x28，padding补到32x32）
# #  原始结构：C1→S2→C3→S4→C5→F6→Output
# #
# #  本实现改动：
# #  - 直接接受 28x28 输入（padding=2 补为 32x32）
# #  - 激活函数改用 ReLU（原版用 tanh/sigmoid）
# #  - 输出改为 12 类
# # ================================================================
# class LeNet5(nn.Module):
#     """
#     LeNet-5 经典实现
    
#     网络结构（输入 28x28，padding后等效32x32）:
    
#     C1: Conv(1→6, 5x5)  + ReLU  →  (6, 28, 28)
#     S2: AvgPool(2x2)             →  (6, 14, 14)
#     C3: Conv(6→16, 5x5) + ReLU  →  (16, 10, 10)
#     S4: AvgPool(2x2)             →  (16, 5, 5)
#     C5: Conv(16→120, 5x5)+ ReLU →  (120, 1, 1)
#     F6: Linear(120→84)  + ReLU  →  84
#     Out:Linear(84→12)            →  12
#     """

#     def __init__(self, num_classes=12):
#         super(LeNet5, self).__init__()

#         # -------- 特征提取 --------
#         # C1: padding=2 使 28x28 → 32x32 等效，再卷积回 28x28
#         self.conv1 = nn.Conv2d(
#             in_channels=1,
#             out_channels=6,
#             kernel_size=5,
#             stride=1,
#             padding=2          # 28+4=32 → 卷积后 (32-5+1)=28
#         )
#         self.relu1 = nn.ReLU()

#         # S2: 平均池化 28x28 → 14x14
#         self.pool1 = nn.AvgPool2d(kernel_size=2, stride=2)

#         # C3: 14x14 → 10x10
#         self.conv2 = nn.Conv2d(
#             in_channels=6,
#             out_channels=16,
#             kernel_size=5,
#             stride=1,
#             padding=0          # (14-5+1)=10
#         )
#         self.relu2 = nn.ReLU()

#         # S4: 平均池化 10x10 → 5x5
#         self.pool2 = nn.AvgPool2d(kernel_size=2, stride=2)

#         # C5: 5x5 → 1x1（等效全连接）
#         self.conv3 = nn.Conv2d(
#             in_channels=16,
#             out_channels=120,
#             kernel_size=5,
#             stride=1,
#             padding=0          # (5-5+1)=1
#         )
#         self.relu3 = nn.ReLU()

#         # -------- 分类器 --------
#         # F6
#         self.fc1 = nn.Linear(120, 84)
#         self.relu4 = nn.ReLU()

#         # Output
#         self.fc2 = nn.Linear(84, num_classes)

#     def forward(self, x):
#         # (B,1,28,28)
#         x = self.relu1(self.conv1(x))   # → (B,6,28,28)
#         x = self.pool1(x)               # → (B,6,14,14)

#         x = self.relu2(self.conv2(x))   # → (B,16,10,10)
#         x = self.pool2(x)               # → (B,16,5,5)

#         x = self.relu3(self.conv3(x))   # → (B,120,1,1)

#         x = x.view(x.size(0), -1)       # → (B,120)

#         x = self.relu4(self.fc1(x))     # → (B,84)
#         x = self.fc2(x)                 # → (B,12)
#         return x


# # ================================================================
# #  AlexNet-Mini
# #  论文：Krizhevsky et al., "ImageNet Classification with Deep
# #        Convolutional Neural Networks", 2012
# #
# #  原始输入：224x224 RGB 图，5层卷积 + 3层全连接
# #  本实现改动（适配28x28灰度图）：
# #  - 输入通道 3→1
# #  - 缩小卷积核和stride，避免特征图过早缩为0
# #  - 保留LRN（原版Local Response Normalization）
# #  - 保留Dropout
# #  - 输出改为 12 类
# # ================================================================
# class AlexNetMini(nn.Module):
#     """
#     AlexNet 缩小版（适配 28x28 灰度输入）
    
#     原版结构映射（括号内为本版尺寸变化）：
    
#     Conv1: 96核, 11x11, s=4  →  本版: 32核, 3x3, s=1, p=1  (28→28)
#     Pool1: 3x3, s=2          →  本版: 2x2, s=2             (28→14)
#     LRN1
    
#     Conv2: 256核, 5x5, p=2   →  本版: 64核, 3x3, p=1       (14→14)
#     Pool2: 3x3, s=2          →  本版: 2x2, s=2             (14→7)
#     LRN2
    
#     Conv3: 384核, 3x3, p=1   →  本版: 128核, 3x3, p=1      (7→7)
#     Conv4: 384核, 3x3, p=1   →  本版: 128核, 3x3, p=1      (7→7)
#     Conv5: 256核, 3x3, p=1   →  本版: 64核,  3x3, p=1      (7→7)
#     Pool5: 3x3, s=2          →  本版: 2x2, s=2  (注意: 7→3) (7→3)
    
#     FC6: 4096  →  本版: 512
#     FC7: 4096  →  本版: 256
#     FC8: 1000  →  本版: num_classes
#     """

#     def __init__(self, num_classes=12, dropout_rate=0.5):
#         super(AlexNetMini, self).__init__()

#         # -------- 特征提取 --------
#         # Block 1
#         self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1)
#         self.relu1 = nn.ReLU()
#         self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)        # 28→14
#         # LRN：局部响应归一化（原版标志性结构，现在一般用BN代替，这里保留体现原版）
#         self.lrn1  = nn.LocalResponseNorm(size=5, alpha=1e-4, beta=0.75, k=2.0)

#         # Block 2
#         self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
#         self.relu2 = nn.ReLU()
#         self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)        # 14→7
#         self.lrn2  = nn.LocalResponseNorm(size=5, alpha=1e-4, beta=0.75, k=2.0)

#         # Block 3（连续3个卷积，中间无池化——与原版一致）
#         self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
#         self.relu3 = nn.ReLU()

#         self.conv4 = nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1)
#         self.relu4 = nn.ReLU()

#         self.conv5 = nn.Conv2d(128, 64, kernel_size=3, stride=1, padding=1)
#         self.relu5 = nn.ReLU()
#         self.pool5 = nn.MaxPool2d(kernel_size=2, stride=2)        # 7→3

#         # -------- 分类器（原版用AdaptiveAvgPool做自适应，这里固定3x3）--------
#         # 64 * 3 * 3 = 576
#         self.fc1     = nn.Linear(64 * 3 * 3, 512)
#         self.relu6   = nn.ReLU()
#         self.drop1   = nn.Dropout(p=dropout_rate)

#         self.fc2     = nn.Linear(512, 256)
#         self.relu7   = nn.ReLU()
#         self.drop2   = nn.Dropout(p=dropout_rate)

#         self.fc3     = nn.Linear(256, num_classes)

#         # 权重初始化（AlexNet原版用高斯初始化）
#         self._initialize_weights()

#     def _initialize_weights(self):
#         for m in self.modules():
#             if isinstance(m, nn.Conv2d):
#                 nn.init.normal_(m.weight, mean=0, std=0.01)
#                 if m.bias is not None:
#                     nn.init.constant_(m.bias, 0)
#             elif isinstance(m, nn.Linear):
#                 nn.init.normal_(m.weight, mean=0, std=0.01)
#                 nn.init.constant_(m.bias, 0)

#     def forward(self, x):
#         # Block 1
#         x = self.relu1(self.conv1(x))   # → (B,32,28,28)
#         x = self.pool1(x)               # → (B,32,14,14)
#         x = self.lrn1(x)

#         # Block 2
#         x = self.relu2(self.conv2(x))   # → (B,64,14,14)
#         x = self.pool2(x)               # → (B,64,7,7)
#         x = self.lrn2(x)

#         # Block 3
#         x = self.relu3(self.conv3(x))   # → (B,128,7,7)
#         x = self.relu4(self.conv4(x))   # → (B,128,7,7)
#         x = self.relu5(self.conv5(x))   # → (B,64,7,7)
#         x = self.pool5(x)               # → (B,64,3,3)

#         x = x.view(x.size(0), -1)       # → (B,576)

#         x = self.drop1(self.relu6(self.fc1(x)))  # → (B,512)
#         x = self.drop2(self.relu7(self.fc2(x)))  # → (B,256)
#         x = self.fc3(x)                          # → (B,12)
#         return x



# ==================== 模型测试代码 ====================
if __name__ == "__main__":
    # 测试SimpleCNN
    print("=" * 60)
    print("测试 SimpleCNN")
    print("=" * 60)
    
    model = SimpleCNN(num_classes=12)
    print(model)
    print("\n模型参数数量:", sum(p.numel() for p in model.parameters()))
    
    # 创建随机输入测试
    batch_size = 4
    test_input = torch.randn(batch_size, 1, 28, 28)
    print(f"\n输入形状: {test_input.shape}")
    
    output = model(test_input)
    print(f"输出形状: {output.shape}")
    print(f"输出示例（第一个样本的12个类别得分）:\n{output[0]}")
    
    # 测试ImprovedCNN
    print("\n" + "=" * 60)
    print("测试 ImprovedCNN")
    print("=" * 60)
    
    model2 = ImprovedCNN(num_classes=12)
    print(model2)
    print("\n模型参数数量:", sum(p.numel() for p in model2.parameters()))
    
    output2 = model2(test_input)
    print(f"\n输出形状: {output2.shape}")



