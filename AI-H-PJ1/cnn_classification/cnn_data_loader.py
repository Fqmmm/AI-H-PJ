"""
CNN数据加载器
教学版：对比MLP的数据加载方式，理解区别
"""
import numpy as np
import os
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms


class ChineseCharDataset(Dataset):
    """
    手写汉字数据集
    
    与MLP版本的区别：
    - MLP: 返回展平的 (784,) 向量
    - CNN: 返回保持2D结构的 (1, 28, 28) 张量
    """
    
    def __init__(self, data_dir, n_classes=12, transform=None):
        """
        参数:
            data_dir: 数据根目录
            n_classes: 类别数量
            transform: 数据增强变换（可选）
        """
        self.data_dir = data_dir
        self.n_classes = n_classes
        self.transform = transform
        
        # 加载所有图像路径和标签
        self.image_paths = []
        self.labels = []
        
        for class_idx in range(1, n_classes + 1):
            class_dir = os.path.join(data_dir, str(class_idx))
            if not os.path.exists(class_dir):
                print(f"警告: 文件夹 {class_dir} 不存在")
                continue
            
            for filename in os.listdir(class_dir):
                if filename.endswith('.bmp'):
                    img_path = os.path.join(class_dir, filename)
                    self.image_paths.append(img_path)
                    self.labels.append(class_idx - 1)  # 类别从0开始
        
        print(f"数据集加载完成: {len(self.image_paths)} 张图片, {n_classes} 个类别")
        
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        """
        获取单个样本
        
        返回:
            image: (1, 28, 28) 的张量，值域[0, 1]
            label: 类别标签（0-11）
        """
        # 读取图像
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('L')  # 转为灰度图
        
        # 应用数据增强（如果有）
        if self.transform:
            image = self.transform(image)
        else:
            # 默认变换：转为张量 + 归一化
            image = transforms.ToTensor()(image)  # (1, 28, 28)，自动归一化到[0,1]
        
        label = self.labels[idx]
        
        return image, label


def get_basic_transforms():
    """
    基础数据变换：仅归一化
    """
    return transforms.Compose([
        transforms.ToTensor(),  # 转为张量，归一化到[0, 1]
    ])


def get_augmented_transforms():
    """
    数据增强变换：增加训练集多样性
    
    包括：
    - 随机旋转 ±5度（保守策略，避免过度变形）
    - 随机平移 ±10%
    - 转为张量并归一化
    """
    return transforms.Compose([
        transforms.RandomRotation(5),  # 随机旋转±5度（修改为更保守）
        transforms.RandomAffine(
            degrees=0,              # 不额外旋转
            translate=(0.1, 0.1),   # 随机平移±10%
        ),
        transforms.ToTensor(),  # 归一化
    ])


def load_dataset_for_kfold(data_dir, n_classes=12, use_augmentation=False):
    """
    加载完整数据集用于K-fold交叉验证
    
    参数:
        data_dir: 数据目录
        n_classes: 类别数
        use_augmentation: 是否使用数据增强（仅训练集）
    
    返回:
        X: numpy数组 (n_samples, 1, 28, 28)
        y: numpy数组 (n_samples,)
    """
    # 不使用数据增强，加载原始数据
    transform = get_basic_transforms()
    dataset = ChineseCharDataset(data_dir, n_classes, transform=transform)
    
    # 转为numpy数组（方便K-fold划分）
    X_list = []
    y_list = []
    
    for i in range(len(dataset)):
        image, label = dataset[i]
        X_list.append(image.numpy())  # (1, 28, 28)
        y_list.append(label)
    
    X = np.array(X_list)  # (n_samples, 1, 28, 28)
    y = np.array(y_list)  # (n_samples,)
    
    print(f"完整数据集形状: X={X.shape}, y={y.shape}")
    
    return X, y


class AugmentedTensorDataset(torch.utils.data.Dataset):
    """
    支持数据增强的TensorDataset
    在每次__getitem__时动态应用数据增强
    """
    def __init__(self, X_tensor, y_tensor, use_augmentation=False):
        self.X = X_tensor
        self.y = y_tensor
        self.use_augmentation = use_augmentation
        
        if use_augmentation:
            # 数据增强变换（不包括ToTensor，因为已经是tensor）
            self.aug_transform = transforms.Compose([
                transforms.ToPILImage(),  # 先转回PIL
                transforms.RandomRotation(5),  # 旋转±5度
                transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),  # 平移±10%
                transforms.ToTensor(),  # 再转回tensor
            ])
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        x = self.X[idx]
        y = self.y[idx]
        
        if self.use_augmentation:
            # 动态应用数据增强
            x = self.aug_transform(x)
        
        return x, y


def create_dataloader(X, y, batch_size=128, shuffle=True, use_augmentation=False):
    """
    从numpy数组创建DataLoader
    
    参数:
        X: (n_samples, 1, 28, 28)
        y: (n_samples,)
        batch_size: 批次大小
        shuffle: 是否打乱
        use_augmentation: 是否使用数据增强（仅训练时使用）
    
    返回:
        DataLoader对象
    """
    # 转为torch张量
    X_tensor = torch.from_numpy(X).float()
    y_tensor = torch.from_numpy(y).long()
    
    # 创建支持数据增强的Dataset
    dataset = AugmentedTensorDataset(X_tensor, y_tensor, use_augmentation=use_augmentation)
    
    # 创建DataLoader
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0  # Windows下建议设为0
    )
    
    return dataloader


# ==================== 测试代码 ====================
if __name__ == "__main__":
    print("=" * 60)
    print("测试数据加载")
    print("=" * 60)
    
    data_dir = r"..\train"  # 相对路径：上级目录的train文件夹
    n_classes = 12
    
    # 测试1: 使用Dataset直接加载
    print("\n[测试1] 使用Dataset直接加载")
    dataset = ChineseCharDataset(data_dir, n_classes, transform=get_basic_transforms())
    
    print(f"数据集大小: {len(dataset)}")
    print(f"第一个样本:")
    image, label = dataset[0]
    print(f"  图像形状: {image.shape}")  # 应该是 (1, 28, 28)
    print(f"  标签: {label}")
    print(f"  像素值范围: [{image.min():.3f}, {image.max():.3f}]")
    
    # 测试2: K-fold数据加载
    print("\n[测试2] K-fold数据加载")
    X_all, y_all = load_dataset_for_kfold(data_dir, n_classes)
    
    print(f"X_all形状: {X_all.shape}")  # (n_samples, 1, 28, 28)
    print(f"y_all形状: {y_all.shape}")  # (n_samples,)
    print(f"类别分布:")
    for i in range(n_classes):
        count = np.sum(y_all == i)
        print(f"  类别 {i}: {count} 张")
    
    # 测试3: DataLoader
    print("\n[测试3] 创建DataLoader")
    dataloader = create_dataloader(X_all, y_all, batch_size=32, shuffle=True)
    
    print(f"批次数量: {len(dataloader)}")
    
    # 遍历一个批次
    for batch_idx, (images, labels) in enumerate(dataloader):
        print(f"\n第 {batch_idx + 1} 个批次:")
        print(f"  images.shape: {images.shape}")  # (batch_size, 1, 28, 28)
        print(f"  labels.shape: {labels.shape}")  # (batch_size,)
        print(f"  labels内容: {labels[:10]}")      # 前10个标签
        
        if batch_idx == 2:  # 只测试前3个批次
            break
    
    # 测试4: 数据增强
    print("\n[测试4] 数据增强效果")
    augmented_dataset = ChineseCharDataset(
        data_dir, n_classes, 
        transform=get_augmented_transforms()
    )
    
    # 多次读取同一张图片，查看增强效果
    print("同一张图片的3次增强结果:")
    for i in range(3):
        image, label = augmented_dataset[0]
        print(f"  第{i+1}次: 形状={image.shape}, 像素均值={image.mean():.3f}")
