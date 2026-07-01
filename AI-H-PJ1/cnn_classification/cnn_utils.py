"""
CNN最佳模型保存工具
类似nn_classification的实现
"""
import os
import json
import torch
from datetime import datetime


def load_best_record(record_file="cnn_best_record.json"):
    """
    加载历史最优记录
    
    返回:
        dict: 包含best_accuracy, config, timestamp, fold_accuracies
    """
    if os.path.exists(record_file):
        with open(record_file, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    return {
        "best_accuracy": 0.0,
        "config": None,
        "timestamp": None,
        "fold_accuracies": [],
        "model_name": None
    }


def save_best_record(accuracy, config, fold_accuracies, model_name, record_file="cnn_best_record.json"):
    """
    保存最优记录到JSON
    
    参数:
        accuracy: 平均准确率
        config: 实验配置字典
        fold_accuracies: 各fold准确率列表
        model_name: 模型类名
    """
    record = {
        "best_accuracy": float(accuracy),
        "config": config,
        "timestamp": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        "fold_accuracies": [float(acc) for acc in fold_accuracies],
        "model_name": model_name
    }
    
    with open(record_file, 'w', encoding='utf-8') as f:
        json.dump(record, f, indent=2, ensure_ascii=False)
    
    print(f"\n{'='*70}")
    print(f"✓ 新的最优模型！准确率: {accuracy*100:.2f}%")
    print(f"{'='*70}")


def save_model_weights(model, fold_idx, exp_name, models_dir="cnn_best_models"):
    """
    保存单个fold的模型权重
    
    参数:
        model: PyTorch模型
        fold_idx: fold索引
        exp_name: 实验名称
        models_dir: 模型保存目录
    """
    os.makedirs(models_dir, exist_ok=True)
    
    filename = f"{exp_name}_fold{fold_idx}.pth"
    filepath = os.path.join(models_dir, filename)
    
    torch.save({
        'model_state_dict': model.state_dict(),
        'fold_idx': fold_idx,
        'exp_name': exp_name,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }, filepath)
    
    return filepath


def clean_old_models(models_dir="cnn_best_models"):
    """
    清理旧的模型权重文件（.pth）
    保留最佳模型记录.txt
    
    参数:
        models_dir: 模型保存目录
    """
    if not os.path.exists(models_dir):
        return
    
    # 删除所有.pth文件
    deleted_count = 0
    for filename in os.listdir(models_dir):
        if filename.endswith('.pth'):
            filepath = os.path.join(models_dir, filename)
            try:
                os.remove(filepath)
                deleted_count += 1
            except Exception as e:
                print(f"⚠️  删除文件失败: {filename}, 错误: {e}")
    
    if deleted_count > 0:
        print(f"✓ 已清理 {deleted_count} 个旧模型文件")


def save_all_fold_models(models, exp_name, models_dir="cnn_best_models", clean_old=True):
    """
    保存所有fold的模型
    
    参数:
        models: 模型列表（5个fold）
        exp_name: 实验名称
        models_dir: 保存目录
        clean_old: 是否先清理旧模型（默认True）
    
    返回:
        list: 保存的文件路径列表
    """
    # 清理旧模型
    if clean_old:
        clean_old_models(models_dir)
    
    saved_paths = []
    
    for fold_idx, model in enumerate(models):
        filepath = save_model_weights(model, fold_idx, exp_name, models_dir)
        saved_paths.append(filepath)
    
    print(f"\n✓ 已保存 {len(models)} 个fold的模型到: {models_dir}/")
    
    return saved_paths


def load_model_weights(model, filepath):
    """
    加载模型权重
    
    参数:
        model: PyTorch模型实例
        filepath: 权重文件路径
    
    返回:
        model: 加载权重后的模型
    """
    checkpoint = torch.load(filepath)
    model.load_state_dict(checkpoint['model_state_dict'])
    return model


def save_best_model_summary(config, accuracies, models_dir="cnn_best_models"):
    """
    保存最佳模型的详细信息到文本文件
    类似nn_classification的最佳模型记录.txt
    """
    summary_file = os.path.join(models_dir, "最佳模型记录.txt")
    
    mean_acc = sum(accuracies) / len(accuracies)
    std_acc = (sum((acc - mean_acc)**2 for acc in accuracies) / len(accuracies)) ** 0.5
    
    with open(summary_file, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("CNN 最佳模型记录\n")
        f.write("=" * 80 + "\n\n")
        
        f.write(f"创建时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"平均准确率: {mean_acc:.4f} ({mean_acc*100:.2f}%)\n")
        f.write(f"标准差: ±{std_acc:.4f} (±{std_acc*100:.2f}%)\n\n")
        
        f.write("各Fold准确率:\n")
        for i, acc in enumerate(accuracies):
            f.write(f"  Fold {i+1}: {acc:.4f} ({acc*100:.2f}%)\n")
        
        f.write("\n配置:\n")
        for key, value in config.items():
            f.write(f"  {key}: {value}\n")
        
        f.write("\n模型保存位置: cnn_best_models/\n")
        f.write("=" * 80 + "\n")
    
    print(f"✓ 最佳模型摘要已保存到: {summary_file}")


# ==================== 使用示例 ====================
if __name__ == "__main__":
    # 示例1: 加载历史记录
    record = load_best_record()
    print("当前最优记录:")
    print(f"  准确率: {record['best_accuracy']*100:.2f}%")
    print(f"  配置: {record['config']}")
    
    # 示例2: 保存新记录
    # new_accuracy = 0.995
    # new_config = {"model": "ImprovedCNN", "epochs": 30, "lr": 0.001}
    # new_fold_accs = [0.993, 0.995, 0.996, 0.994, 0.997]
    # 
    # if new_accuracy > record['best_accuracy']:
    #     save_best_record(new_accuracy, new_config, new_fold_accs, "ImprovedCNN")
    #     save_best_model_summary(new_config, new_fold_accs)
