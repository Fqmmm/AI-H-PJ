"""
CNN实验配置脚本
系统化测试不同超参数和网络结构
+ 自动保存最佳模型
"""
import numpy as np
import torch
from train_cnn import k_fold_cross_validation, save_experiment_log
from cnn_data_loader import load_dataset_for_kfold
from cnn_model import SimpleCNN, ImprovedCNN, MyCNN
from cnn_utils import (load_best_record, save_best_record, 
                       save_all_fold_models, save_best_model_summary)


def run_experiment(exp_name, model_class, model_params, train_params, 
                   X_all, y_all, device, log_file="cnn_实验记录.txt",
                   return_models=False):
    """
    运行单个实验
    
    参数:
        return_models: 是否返回训练好的模型（用于保存最佳模型）
    """
    print(f"\n{'='*80}")
    print(f"实验: {exp_name}")
    print(f"{'='*80}")
    
    accuracies, losses, models = k_fold_cross_validation(
        X_all, y_all,
        model_class=model_class,
        model_params=model_params,
        train_params=train_params,
        k=5,
        device=device,
        return_models=True  # 返回训练好的模型
    )
    
    save_experiment_log(
        experiment_name=exp_name,
        config=f"{model_class.__name__}, {train_params}",
        accuracies=accuracies,
        log_file=log_file
    )
    
    # 检查是否是最佳模型
    mean_acc = np.mean(accuracies)
    best_record = load_best_record()
    
    if mean_acc > best_record['best_accuracy']:
        print(f"\n🎉 发现新的最佳模型！")
        print(f"   旧记录: {best_record['best_accuracy']*100:.2f}%")
        print(f"   新记录: {mean_acc*100:.2f}%")
        
        # 保存模型权重
        save_all_fold_models(models, exp_name)
        
        # 保存记录
        config_dict = {
            "exp_name": exp_name,
            "model": model_class.__name__,
            **model_params,
            **train_params
        }
        save_best_record(mean_acc, config_dict, accuracies, model_class.__name__)
        save_best_model_summary(config_dict, accuracies)
    
    if return_models:
        return accuracies, models
    return accuracies


if __name__ == "__main__":
    # 设置随机种子
    torch.manual_seed(42)
    np.random.seed(42)
    
    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 加载数据
    print("\n正在加载数据...")
    data_dir = r"..\train"  # 相对路径：上级目录的train文件夹
    n_classes = 12
    
    X_all, y_all = load_dataset_for_kfold(data_dir, n_classes)
    shuffle_idx = np.random.permutation(X_all.shape[0])
    X_all = X_all[shuffle_idx]
    y_all = y_all[shuffle_idx]
    
    # ==================== 实验计划 ====================
    """
    实验设计思路（类似你在MLP中的方法）：
    
    阶段1: 基线测试
      - SimpleCNN + Adam优化器
      - ImprovedCNN + Adam优化器
    
    阶段2: 优化器对比
      - SGD vs Adam
      - 不同学习率
    
    阶段3: 训练策略
      - 更多epochs
      - 学习率衰减
      - 不同batch size
    
    阶段4: 网络结构
      - 调整Dropout比例
      - 调整网络深度/宽度
    """
    
    # ==================== 阶段1: 基线测试 ====================
    print("\n" + "#"*80)
    print("阶段1: 基线测试")
    print("#"*80)
    
    # 实验1.1: SimpleCNN
    run_experiment(
        exp_name="阶段1-SimpleCNN-基线",
        model_class=SimpleCNN,
        model_params={'num_classes': n_classes},
        train_params={
            'epochs': 30,
            'lr': 0.001,
            'batch_size': 128,
            'optimizer': 'adam',
        },
        X_all=X_all, y_all=y_all, device=device
    )
    
    # 实验1.2: ImprovedCNN
    run_experiment(
        exp_name="阶段1-ImprovedCNN-基线",
        model_class=ImprovedCNN,
        model_params={'num_classes': n_classes, 'dropout_rate': 0.5},
        train_params={
            'epochs': 30,
            'lr': 0.001,
            'batch_size': 128,
            'optimizer': 'adam',
        },
        X_all=X_all, y_all=y_all, device=device
    )
    
    # ==================== 阶段2: 优化器对比 ====================
    print("\n" + "#"*80)
    print("阶段2: 优化器对比")
    print("#"*80)
    
    # 实验2.1: SGD优化器
    run_experiment(
        exp_name="阶段2-SimpleCNN-SGD优化器",
        model_class=SimpleCNN,
        model_params={'num_classes': n_classes},
        train_params={
            'epochs': 30,
            'lr': 0.01,  # SGD通常需要更大的学习率
            'batch_size': 128,
            'optimizer': 'sgd',
        },
        X_all=X_all, y_all=y_all, device=device
    )
    
    # 实验2.2: 更小的学习率
    run_experiment(
        exp_name="阶段2-SimpleCNN-小学习率0.0005",
        model_class=SimpleCNN,
        model_params={'num_classes': n_classes},
        train_params={
            'epochs': 30,
            'lr': 0.0005,
            'batch_size': 128,
            'optimizer': 'adam',
        },
        X_all=X_all, y_all=y_all, device=device
    )
    
    # ==================== 阶段3: 训练策略优化 ====================
    print("\n" + "#"*80)
    print("阶段3: 训练策略优化")
    print("#"*80)
    
    # 实验3.1: 更多epochs
    run_experiment(
        exp_name="阶段3-SimpleCNN-50epochs",
        model_class=SimpleCNN,
        model_params={'num_classes': n_classes},
        train_params={
            'epochs': 50,
            'lr': 0.001,
            'batch_size': 128,
            'optimizer': 'adam',
        },
        X_all=X_all, y_all=y_all, device=device
    )
    
    # 实验3.2: 学习率衰减
    run_experiment(
        exp_name="阶段3-SimpleCNN-学习率衰减",
        model_class=SimpleCNN,
        model_params={'num_classes': n_classes},
        train_params={
            'epochs': 50,
            'lr': 0.001,
            'batch_size': 128,
            'optimizer': 'adam',
            'lr_decay': 0.9,        # 每10个epoch衰减到90%
            'lr_decay_step': 10,
        },
        X_all=X_all, y_all=y_all, device=device
    )
    
    # 实验3.3: 更大的batch size
    run_experiment(
        exp_name="阶段3-SimpleCNN-BatchSize256",
        model_class=SimpleCNN,
        model_params={'num_classes': n_classes},
        train_params={
            'epochs': 30,
            'lr': 0.001,
            'batch_size': 256,
            'optimizer': 'adam',
        },
        X_all=X_all, y_all=y_all, device=device
    )
    
    # ==================== 阶段4: 网络结构调整 ====================
    print("\n" + "#"*80)
    print("阶段4: 网络结构调整")
    print("#"*80)
    
    # 实验4.1: 降低Dropout
    run_experiment(
        exp_name="阶段4-ImprovedCNN-Dropout0.3",
        model_class=ImprovedCNN,
        model_params={'num_classes': n_classes, 'dropout_rate': 0.3},
        train_params={
            'epochs': 30,
            'lr': 0.001,
            'batch_size': 128,
            'optimizer': 'adam',
        },
        X_all=X_all, y_all=y_all, device=device
    )
    
    # 实验4.2: 提高Dropout
    run_experiment(
        exp_name="阶段4-ImprovedCNN-Dropout0.7",
        model_class=ImprovedCNN,
        model_params={'num_classes': n_classes, 'dropout_rate': 0.7},
        train_params={
            'epochs': 30,
            'lr': 0.001,
            'batch_size': 128,
            'optimizer': 'adam',
        },
        X_all=X_all, y_all=y_all, device=device
    )
    
    # ==================== 阶段5: 测试MyCNN（最佳配置） ====================
    print("\n" + "#"*80)
    print("阶段5: 测试MyCNN（我的最佳配置）")
    print("#"*80)
    
    # 实验5.1: MyCNN基础测试
    run_experiment(
        exp_name="阶段5-MyCNN-基础配置",
        model_class=MyCNN,
        model_params={'num_classes': n_classes, 'dropout_rate': 0.5},
        train_params={
            'epochs': 30,
            'lr': 0.001,
            'batch_size': 128,
            'optimizer': 'adam',
        },
        X_all=X_all, y_all=y_all, device=device
    )
    
    # 实验5.2: MyCNN + 更多epochs
    run_experiment(
        exp_name="阶段5-MyCNN-50epochs",
        model_class=MyCNN,
        model_params={'num_classes': n_classes, 'dropout_rate': 0.5},
        train_params={
            'epochs': 50,
            'lr': 0.001,
            'batch_size': 128,
            'optimizer': 'adam',
        },
        X_all=X_all, y_all=y_all, device=device
    )
    
    print("\n" + "="*80)
    print("所有实验完成！")
    print("请查看:")
    print("  - cnn_实验记录.txt (所有实验记录)")
    print("  - cnn_best_record.json (最佳模型记录)")
    print("  - cnn_best_models/ (最佳模型权重)")
    print("="*80)
    
    # 显示最终最佳记录
    from cnn_utils import load_best_record
    best = load_best_record()
    if best['best_accuracy'] > 0:
        print(f"\n🏆 当前最佳模型:")
        print(f"   准确率: {best['best_accuracy']*100:.2f}%")
        print(f"   模型: {best.get('model_name', 'Unknown')}")
        print(f"   时间: {best.get('timestamp', 'Unknown')}")

