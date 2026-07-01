import numpy as np
import os
import pickle
import json
from datetime import datetime
from PIL import Image
from activation import *
from loss import CrossEntropyLoss
from entity import Layer, NeuralNetwork


def load_dataset(data_dir, n_classes=12, is_tanh=0):
    """从文件夹加载手写汉字数据集"""
    X_list = []
    y_list = []
    
    for class_idx in range(1, n_classes + 1):
        class_dir = os.path.join(data_dir, str(class_idx))
        if not os.path.exists(class_dir):
            continue
        
        for filename in os.listdir(class_dir):
            if filename.endswith('.bmp'):
                img_path = os.path.join(class_dir, filename)
                img = Image.open(img_path).convert('L')
                img_array = np.array(img).flatten()
                X_list.append(img_array)
                y_list.append(class_idx - 1)
    
    if is_tanh:
        X = np.array(X_list).T / 127.5 - 1  # (784, n_samples), 归一化到 [-1,1]
        y = np.array(y_list)            # (n_samples,)   
    else:
        X = np.array(X_list).T / 255.0  # (784, n_samples), 归一化到 [0,1]
        y = np.array(y_list)            # (n_samples,)
    
    return X, y


def load_best_record():
    """加载历史最优记录"""
    record_file = "best_model_record.json"
    if os.path.exists(record_file):
        with open(record_file, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {
        "best_accuracy": 0.0,
        "config": None,
        "timestamp": None,
        "fold_accuracies": []
    }


def save_best_record(accuracy, config, fold_accuracies):
    """保存最优记录"""
    record = {
        "best_accuracy": float(accuracy),
        "config": config,
        "timestamp": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        "fold_accuracies": [float(acc) for acc in fold_accuracies]
    }
    with open("best_model_record.json", 'w', encoding='utf-8') as f:
        json.dump(record, f, indent=2, ensure_ascii=False)
    print(f"\n✓ 最优记录已更新: {accuracy*100:.2f}%")


def save_models(models, config_name):
    """保存5个fold的模型权重"""
    models_dir = "best_models"
    os.makedirs(models_dir, exist_ok=True)
    
    for i, model in enumerate(models):
        model_data = {
            "layers": [],
            "lr": model.lr,
            "lambda_": model.lambda_
        }
        
        # 保存每一层的权重和偏置
        for layer in model.layers:
            layer_data = {
                "W": layer.W.tolist(),
                "b": layer.b.tolist(),
                "input_size": layer.input_size,
                "output_size": layer.output_size,
                "activation": layer.activation.__class__.__name__
            }
            model_data["layers"].append(layer_data)
        
        with open(f"{models_dir}/model_fold{i+1}_{config_name}.json", 'w') as f:
            json.dump(model_data, f)
    
    print(f"  [OK] 5个模型权重已保存到 {models_dir}/ 目录")


def train_and_evaluate(X, y, n_classes, config):
    """
    训练并评估模型
    config: 包含 epochs, lr, batch_size, lr_decay, lr_decay_step
    """
    n_samples = X.shape[1]
    fold_size = n_samples // 5
    accuracies = []
    models = []
    
    print(f"\n{'='*80}")
    print(f"配置: {config}")
    print(f"{'='*80}\n")
    
    for fold in range(5):
        print(f"--- Fold {fold + 1}/5 ---")
        
        val_start = fold * fold_size
        val_end = val_start + fold_size if fold < 4 else n_samples
        
        val_idx = np.arange(val_start, val_end)
        train_idx = np.concatenate([np.arange(0, val_start), np.arange(val_end, n_samples)])
        
        X_train = X[:, train_idx]
        y_train = y[train_idx]
        X_val = X[:, val_idx]
        y_val = y[val_idx]
        
        Y_train = np.zeros((n_classes, len(train_idx)))
        Y_train[y_train, np.arange(len(train_idx))] = 1
        
        # 创建网络
        net = NeuralNetwork(
            layers=[
                Layer(784, 128, Tanh()),
                Layer(128, 64, Tanh()),
                Layer(64, 64, Tanh()),
                Layer(64, n_classes, Softmax()),
            ],
            loss_func=CrossEntropyLoss(),
            lr=config["lr"],
            lambda_=config.get("lambda_", 0.0)
        )
        
        # 训练
        net.train(X_train, Y_train, 
                 epochs=config["epochs"],
                 print_every=0,
                 batch_size=config["batch_size"],
                 lr_decay=config.get("lr_decay"),
                 lr_decay_step=config.get("lr_decay_step"))
        
        # 验证
        Y_pred = net.predict(X_val)
        pred_labels = np.argmax(Y_pred, axis=0)
        accuracy = np.mean(pred_labels == y_val)
        accuracies.append(accuracy)
        models.append(net)
        
        print(f"  Fold {fold+1} 准确率: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    mean_acc = np.mean(accuracies)
    std_acc = np.std(accuracies)
    
    print(f"\n平均准确率: {mean_acc:.4f} ± {std_acc:.4f} ({mean_acc*100:.2f}% ± {std_acc*100:.2f}%)")
    
    return mean_acc, accuracies, models


def main():
    """主训练流程"""
    
    print("="*80)
    print("带最优模型自动保存的训练脚本")
    print("="*80)
    
    # 加载历史最优记录
    best_record = load_best_record()
    current_best = best_record["best_accuracy"]
    
    print(f"\n当前最优记录: {current_best*100:.2f}%")
    if best_record["config"]:
        print(f"配置: {best_record['config']}")
        print(f"时间: {best_record['timestamp']}")
    
    # 加载数据
    print("\n加载数据集...")
    data_dir = r"..\train"  # 相对路径：上级目录的train文件夹
    n_classes = 12
    is_tanh = 1
    print(f"输入归一化模式: is_tanh={is_tanh} ({'[-1,1]' if is_tanh else '[0,1]'})")
    
    X_all, y_labels = load_dataset(data_dir, n_classes, is_tanh=is_tanh)
    print(f"数据集大小: {X_all.shape[1]} 张图片")
    
    # 随机打乱
    np.random.seed(42)
    shuffle_idx = np.random.permutation(X_all.shape[1])
    X_all = X_all[:, shuffle_idx]
    y_labels = y_labels[shuffle_idx]
    
    # 定义当前实验配置
    config = {
        "name": "tanh-3layers-1500ep-lr0.1-decay0.95-step150",
        "epochs": 1500,
        "lr": 0.1,
        "batch_size": 128,
        "lr_decay": 0.95,
        "lr_decay_step": 150,
        "lambda_": 0.0
    }
    
    # 训练和评估
    mean_acc, fold_accs, models = train_and_evaluate(X_all, y_labels, n_classes, config)
    
    # 检查是否创造新纪录
    if mean_acc > current_best:
        print(f"\n{'='*80}")
        print(f"🎉 新纪录！{current_best*100:.2f}% → {mean_acc*100:.2f}%")
        print(f"{'='*80}")
        
        # 保存模型
        save_models(models, config["name"])
        
        # 更新记录
        save_best_record(mean_acc, config, fold_accs)
        
        # 记录到单独的最佳记录文件
        with open("最佳模型记录.txt", 'w', encoding='utf-8') as f:
            f.write(f"{'='*80}\n")
            f.write(f"最佳模型记录\n")
            f.write(f"{'='*80}\n\n")
            f.write(f"创建时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"平均准确率: {mean_acc:.4f} ({mean_acc*100:.2f}%)\n")
            f.write(f"标准差: ±{np.std(fold_accs):.4f} (±{np.std(fold_accs)*100:.2f}%)\n\n")
            f.write(f"各Fold准确率:\n")
            for i, acc in enumerate(fold_accs, 1):
                f.write(f"  Fold {i}: {acc:.4f} ({acc*100:.2f}%)\n")
            f.write(f"\n配置:\n")
            for key, value in config.items():
                f.write(f"  {key}: {value}\n")
            f.write(f"\n模型保存位置: best_models/\n")
            f.write(f"{'='*80}\n")
    else:
        print(f"\n未超过最优记录 ({current_best*100:.2f}%)，模型未保存")
    
    print(f"\n实验完成！")


if __name__ == "__main__":
    main()
