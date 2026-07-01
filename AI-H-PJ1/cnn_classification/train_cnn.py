import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import time
from datetime import datetime

from cnn_model import SimpleCNN, ImprovedCNN, DeeperCNN
from cnn_data_loader import load_dataset_for_kfold, create_dataloader
from cnn_utils import (load_best_record, save_best_record, 
                       save_all_fold_models, save_best_model_summary)


def train_one_epoch(model: nn.Module, dataloader, criterion, optimizer, device):
    """
    训练一个epoch
    
    参数:
        model: 神经网络模型
        dataloader: 数据加载器
        criterion: 损失函数
        optimizer: 优化器
        device: 设备（CPU或GPU）
    
    返回:
        avg_loss: 平均损失
    """
    model.train()  # 设置为训练模式（启用Dropout、BatchNorm等）
    total_loss = 0.0
    
    for images, labels in dataloader:
        # 将数据移到设备上
        images = images.to(device)
        labels = labels.to(device)
        
        # 前向传播
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # 反向传播
        optimizer.zero_grad()  # 清空梯度
        loss.backward()        # 计算梯度
        optimizer.step()       # 更新参数
        
        total_loss += loss.item()
    
    avg_loss = total_loss / len(dataloader)
    return avg_loss


def evaluate(model, dataloader, criterion, device):
    """
    评估模型
    
    返回:
        accuracy: 准确率
        avg_loss: 平均损失
    """
    model.eval()  # 设置为评估模式（禁用Dropout等）
    total_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():  # 不计算梯度，节省内存和计算
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            
            # 计算准确率
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    accuracy = correct / total
    avg_loss = total_loss / len(dataloader)
    
    return accuracy, avg_loss


def train_model(model, train_loader, val_loader, criterion, optimizer, 
                epochs, device, print_every=10, lr_scheduler=None):
    """
    训练模型（单个fold）
    
    参数:
        lr_scheduler: 学习率调度器（可选）
    
    返回:
        train_losses: 训练损失列表
        val_accuracies: 验证准确率列表
    """
    train_losses = []
    val_accuracies = []
    
    for epoch in range(epochs):
        # 训练
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        train_losses.append(train_loss)
        
        # 验证
        val_acc, val_loss = evaluate(model, val_loader, criterion, device)
        val_accuracies.append(val_acc)
        
        # 学习率衰减
        if lr_scheduler is not None:
            lr_scheduler.step()
        
        # 打印进度
        if (epoch + 1) % print_every == 0:
            current_lr = optimizer.param_groups[0]['lr']
            print(f"  Epoch [{epoch+1}/{epochs}] "
                  f"Train Loss: {train_loss:.4f}, "
                  f"Val Acc: {val_acc:.4f} ({val_acc*100:.2f}%), "
                  f"Val Loss: {val_loss:.4f}, "
                  f"LR: {current_lr:.6f}")
    
    return train_losses, val_accuracies


def k_fold_cross_validation(X, y, model_class, model_params, 
                            train_params, k=5, device='cpu', return_models=False, use_augmentation=False):
    """
    K-Fold 交叉验证 - PyTorch版
    
    参数:
        X: numpy数组 (n_samples, 1, 28, 28)
        y: numpy数组 (n_samples,)
        model_class: 模型类（如SimpleCNN）
        model_params: 模型参数字典
        train_params: 训练参数字典，包含:
            - epochs: 训练轮数
            - lr: 学习率
            - batch_size: 批次大小
            - optimizer: 优化器类型 ('adam' 或 'sgd')
            - lr_decay: 学习率衰减因子（可选）
            - lr_decay_step: 学习率衰减步长（可选）
        k: fold数量
        device: 设备
        return_models: 是否返回训练好的模型（用于保存）
        use_augmentation: 是否对训练集使用数据增强
    
    返回:
        accuracies: 各fold准确率列表
        all_train_losses: 各fold训练损失列表
        models: 训练好的模型列表（如果return_models=True）
    """
    n_samples = X.shape[0]
    fold_size = n_samples // k
    accuracies = []
    all_train_losses = []
    trained_models = []  # 保存训练好的模型
    
    print(f"\n{'='*70}")
    print(f"开始 {k}-Fold 交叉验证")
    print(f"总样本数: {n_samples}, 每个 fold 约 {fold_size} 个样本")
    print(f"设备: {device}")
    print(f"训练参数: {train_params}")
    print(f"{'='*70}\n")
    
    for fold in range(k):
        print(f"{'='*70}")
        print(f"Fold {fold + 1}/{k}")
        print(f"{'='*70}")
        
        # 划分数据
        val_start = fold * fold_size
        val_end = val_start + fold_size if fold < k - 1 else n_samples
        
        val_idx = np.arange(val_start, val_end)
        train_idx = np.concatenate([np.arange(0, val_start), np.arange(val_end, n_samples)])
        
        X_train, y_train = X[train_idx], y[train_idx]
        X_val, y_val = X[val_idx], y[val_idx]
        
        print(f"训练集: {len(train_idx)} 样本, 验证集: {len(val_idx)} 样本")
        
        # 创建DataLoader
        train_loader = create_dataloader(
            X_train, y_train, 
            batch_size=train_params['batch_size'], 
            shuffle=True,
            use_augmentation=use_augmentation  # 训练时使用数据增强
        )
        val_loader = create_dataloader(
            X_val, y_val, 
            batch_size=train_params['batch_size'], 
            shuffle=False,
            use_augmentation=False  # 验证时不使用数据增强
        )
        
        # 创建新模型
        model = model_class(**model_params).to(device)
        
        # 损失函数
        criterion = nn.CrossEntropyLoss()
        
        # 优化器
        if train_params['optimizer'] == 'adam':
            optimizer = optim.Adam(model.parameters(), lr=train_params['lr'])
        elif train_params['optimizer'] == 'sgd':
            optimizer = optim.SGD(
                model.parameters(), 
                lr=train_params['lr'],
                momentum=0.9  # SGD with momentum
            )
        else:
            raise ValueError(f"Unknown optimizer: {train_params['optimizer']}")
        
        # 学习率调度器（可选）
        lr_scheduler = None
        if 'lr_decay' in train_params and 'lr_decay_step' in train_params:
            lr_scheduler = optim.lr_scheduler.StepLR(
                optimizer,
                step_size=train_params['lr_decay_step'],
                gamma=train_params['lr_decay']
            )
        
        # 训练
        train_losses, val_accuracies = train_model(
            model, train_loader, val_loader, criterion, optimizer,
            epochs=train_params['epochs'],
            device=device,
            print_every=train_params['epochs'] // 10,  # 每10%打印一次
            lr_scheduler=lr_scheduler
        )
        
        all_train_losses.append(train_losses)
        
        # 最终验证
        final_acc, final_loss = evaluate(model, val_loader, criterion, device)
        accuracies.append(final_acc)
        
        # 保存模型（如果需要）
        if return_models:
            trained_models.append(model)
        
        print(f"\nFold {fold + 1} 最终验证准确率: {final_acc:.4f} ({final_acc*100:.2f}%)")
        print(f"Fold {fold + 1} 最终验证损失: {final_loss:.4f}\n")
    
    # 汇总结果
    mean_acc = np.mean(accuracies)
    std_acc = np.std(accuracies)
    
    print(f"\n{'='*70}")
    print(f"{k}-Fold 交叉验证结果:")
    print(f"各 Fold 准确率: {[f'{acc:.4f}' for acc in accuracies]}")
    print(f"平均准确率: {mean_acc:.4f} ± {std_acc:.4f} ({mean_acc*100:.2f}% ± {std_acc*100:.2f}%)")
    print(f"{'='*70}\n")
    
    if return_models:
        return accuracies, all_train_losses, trained_models
    return accuracies, all_train_losses


def save_experiment_log(experiment_name, config, accuracies, log_file="cnn_实验记录.txt"):
    """
    保存实验记录到文件
    """
    mean_acc = np.mean(accuracies)
    std_acc = np.std(accuracies)
    
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    with open(log_file, 'a', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write(f"实验时间: {timestamp}\n")
        f.write(f"实验名称: {experiment_name}\n")
        f.write(f"配置: {config}\n")
        f.write(f"各Fold准确率: {[f'{acc:.4f}' for acc in accuracies]}\n")
        f.write(f"平均准确率: {mean_acc:.4f} ± {std_acc:.4f} ({mean_acc*100:.2f}% ± {std_acc*100:.2f}%)\n")
        f.write("=" * 80 + "\n\n")
    
    print(f"实验记录已保存到: {log_file}")


# ==================== 主程序 ====================
if __name__ == "__main__":
    # 设置随机种子（保证可复现性）
    torch.manual_seed(43)
    np.random.seed(42)
    
    # 设备选择
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 加载数据
    print("\n正在加载手写汉字数据集...")
    data_dir = r"..\train"  # 相对路径：上级目录的train文件夹
    n_classes = 12
    
    X_all, y_all = load_dataset_for_kfold(data_dir, n_classes)
    
    # 随机打乱
    shuffle_idx = np.random.permutation(X_all.shape[0])
    X_all = X_all[shuffle_idx]
    y_all = y_all[shuffle_idx]
    
    print(f"数据加载完成: {X_all.shape[0]} 张图片")
    
    # ==================== 实验3: DeeperCNN + 数据增强 ====================
    print("\n" + "="*80)
    print("实验3: DeeperCNN (4层卷积) + 数据增强")
    print("目标：冲击99.7%")
    print("="*80)
    
    model_params = {
        'num_classes': n_classes,
        'dropout_rate': 0.7  # 保持最佳dropout
    }
    
    train_params = {
        'epochs': 50,  # 保持50 epochs
        'lr': 0.001,
        'batch_size': 128,
        'optimizer': 'adam',
        'lr_decay': 0.95,  # 保持实验1的学习率策略
        'lr_decay_step': 10
    }
    
    accuracies, losses, models = k_fold_cross_validation(
        X_all, y_all,
        model_class=DeeperCNN,  # 使用更深的网络
        model_params=model_params,
        train_params=train_params,
        k=5,
        device=device,
        return_models=True,
        use_augmentation=True  # 启用数据增强
    )
    
    mean_acc = np.mean(accuracies)
    
    # 保存实验记录
    save_experiment_log(
        experiment_name="实验-DeeperCNN-数据增强-torch_seed=43, numpy_seed=42",
        config=f"DeeperCNN (4层卷积), 数据增强(旋转±5°+平移10%), torch_seed=43, numpy_seed=42, {train_params}",
        accuracies=accuracies
    )
    
    # 检查是否是新的最佳模型
    best_record = load_best_record()
    if mean_acc > best_record['best_accuracy']:
        print(f"\n🎉 发现新的最佳模型！")
        print(f"   旧记录: {best_record['best_accuracy']*100:.2f}%")
        print(f"   新记录: {mean_acc*100:.2f}%")
        
        exp_name = "实验3-DeeperCNN-数据增强, torch_seed=43, numpy_seed=42"
        
        # 保存模型（会自动清理旧模型）
        save_all_fold_models(models, exp_name, clean_old=True)
        
        config_dict = {
            'exp_name': exp_name,
            'model': 'DeeperCNN',
            'data_augmentation': 'rotation±5°+translation±10%',
            **model_params,
            **train_params
        }
        save_best_record(mean_acc, config_dict, accuracies, 'DeeperCNN')
        save_best_model_summary(config_dict, accuracies)
    else:
        print(f"\n当前准确率 {mean_acc*100:.2f}% 未超过历史最佳 {best_record['best_accuracy']*100:.2f}%")
    
    print("\n实验完成！")