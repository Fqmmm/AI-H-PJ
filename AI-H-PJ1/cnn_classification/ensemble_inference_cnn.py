"""
CNN集成推理脚本 - 加载5个最优模型并使用投票机制进行预测
适合面试展示，包含详细注释和结果分析
"""

import numpy as np
import os
from pathlib import Path
from PIL import Image
import torch
import torchvision.transforms as transforms
from cnn_model import DeeperCNN


def load_single_model(model_path, device):
    """
    加载单个CNN模型的权重

    Args:
        model_path: .pth模型文件路径
        device: torch设备（cpu/cuda）

    Returns:
        DeeperCNN模型（已加载权重，eval模式）
    """
    model = DeeperCNN(num_classes=12, dropout_rate=0.7)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    return model


def load_ensemble_models(models_dir='cnn_best_models', device=None):
    """
    加载所有5个最优模型

    Args:
        models_dir: 模型文件夹路径
        device: torch设备

    Returns:
        模型列表
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    models = []
    model_files = sorted([f for f in os.listdir(models_dir) if f.endswith('.pth')])

    print(f"正在加载 {len(model_files)} 个模型（设备: {device}）...")
    for model_file in model_files:
        model_path = os.path.join(models_dir, model_file)
        model = load_single_model(model_path, device)
        models.append(model)
        print(f"  [OK] 已加载: {model_file}")

    return models, device


def load_test_data(test_dir):
    """
    加载测试集数据

    Args:
        test_dir: 测试集根目录，包含12个类别子文件夹（命名为1-12）

    Returns:
        X: numpy数组 (n_samples, 1, 28, 28)
        y: numpy数组 (n_samples,)
        class_names: 类别名称列表
    """
    test_path = Path(test_dir)
    transform = transforms.ToTensor()  # 转为张量并归一化到[0,1]

    X_list = []
    y_list = []
    class_names = []

    print(f"\n加载测试集: {test_dir}")
    print("-" * 60)

    for class_idx in range(1, 13):
        class_dir = test_path / str(class_idx)

        if not class_dir.exists():
            print(f"警告: 文件夹 {class_dir} 不存在")
            continue

        class_names.append(str(class_idx))

        image_files = (list(class_dir.glob("*.bmp"))
                       + list(class_dir.glob("*.jpg"))
                       + list(class_dir.glob("*.png")))

        for img_file in image_files:
            img = Image.open(img_file).convert('L')
            img = img.resize((28, 28))
            img_tensor = transform(img)  # (1, 28, 28)
            X_list.append(img_tensor.numpy())
            y_list.append(class_idx - 1)

        print(f"  类别 {class_idx:2d}: {len(image_files):4d} 张图片")

    X = np.array(X_list)  # (n_samples, 1, 28, 28)
    y = np.array(y_list)

    print("-" * 60)
    print(f"测试集总计: {len(X)} 张图片")

    return X, y, class_names


@torch.no_grad()
def ensemble_predict(models, X, device, batch_size=256):
    """
    集成预测 - 使用投票机制

    Args:
        models: 模型列表（5个模型）
        X: numpy数组 (n_samples, 1, 28, 28)
        device: torch设备
        batch_size: 推理批次大小

    Returns:
        final_predictions: (n_samples,) 投票后的预测结果
        all_predictions: (n_models, n_samples) 每个模型的预测
    """
    n_samples = len(X)
    n_models = len(models)
    X_tensor = torch.from_numpy(X).float().to(device)

    all_predictions = np.zeros((n_models, n_samples), dtype=int)

    for i, model in enumerate(models):
        preds = []
        for start in range(0, n_samples, batch_size):
            batch = X_tensor[start:start + batch_size]
            output = model(batch)
            preds.append(output.argmax(dim=1).cpu().numpy())
        all_predictions[i] = np.concatenate(preds)

    # 投票：对每个样本，选择出现最多的类别
    final_predictions = np.zeros(n_samples, dtype=int)
    for j in range(n_samples):
        votes = np.bincount(all_predictions[:, j], minlength=12)
        final_predictions[j] = np.argmax(votes)

    return final_predictions, all_predictions


def evaluate_ensemble(models, X, y, class_names, device):
    """
    评估集成模型性能

    Args:
        models: 模型列表
        X: 特征数组
        y: 真实标签
        class_names: 类别名称
        device: torch设备

    Returns:
        准确率
    """
    print("\n" + "=" * 80)
    print("开始集成推理（5模型投票机制）")
    print("=" * 80)

    predictions, all_predictions = ensemble_predict(models, X, device)

    # 总体准确率
    accuracy = np.mean(predictions == y)

    # 各类别准确率
    print("\n各类别准确率:")
    print("-" * 60)
    for class_idx in range(12):
        mask = (y == class_idx)
        if np.sum(mask) > 0:
            class_acc = np.mean(predictions[mask] == y[mask])
            print(f"  类别 {class_idx + 1:2d} ({class_names[class_idx]:4s}): "
                  f"{class_acc:.4f} ({class_acc * 100:.2f}%)  "
                  f"[{np.sum(mask)} 张图片]")

    print("-" * 60)
    print(f"\n{'=' * 80}")
    print(f"集成模型总体准确率: {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"{'=' * 80}")

    # 单模型对比
    print("\n单模型性能对比:")
    print("-" * 60)
    single_accs = []
    for i in range(len(models)):
        single_acc = np.mean(all_predictions[i] == y)
        single_accs.append(single_acc)
        print(f"  模型 {i + 1} (fold{i}): {single_acc:.4f} ({single_acc * 100:.2f}%)")

    avg_single = np.mean(single_accs)
    improvement = accuracy - avg_single
    print("-" * 60)
    print(f"  单模型平均: {avg_single:.4f} ({avg_single * 100:.2f}%)")
    print(f"  集成提升:   +{improvement:.4f} (+{improvement * 100:.2f}%)")

    return accuracy


def main():
    """
    主函数 - 修改这里的路径来指定测试集位置
    """
    # ========== 配置区域 ==========
    TEST_DIR = r"..\test_data"          # 测试集路径
    MODELS_DIR = r"cnn_best_models"  # 模型文件夹
    # ==============================

    print("=" * 80)
    print("手写汉字识别 - CNN集成推理系统")
    print("=" * 80)

    # 1. 加载5个最优模型
    models, device = load_ensemble_models(MODELS_DIR)

    # 2. 加载测试集
    X_test, y_test, class_names = load_test_data(TEST_DIR)

    # 3. 集成推理并评估
    accuracy = evaluate_ensemble(models, X_test, y_test, class_names, device)

    print(f"\n实验完成！最终准确率: {accuracy * 100:.2f}%")

    return accuracy


if __name__ == "__main__":
    main()
