"""
集成推理脚本 - 加载5个最优模型并使用投票机制进行预测
适合面试展示，包含详细注释和结果分析
"""

import json
import numpy as np
import os
from pathlib import Path
from entity import Layer, NeuralNetwork
from activation import Tanh, Sigmoid, Relu, Softmax
from loss import CrossEntropyLoss


def load_single_model(model_path):
    """
    加载单个模型的权重和架构
    
    Args:
        model_path: 模型JSON文件路径
    
    Returns:
        NeuralNetwork对象（已加载权重）
    """
    with open(model_path, 'r') as f:
        model_data = json.load(f)
    
    layers = []
    activation_map = {
        'Tanh': Tanh(),
        'Sigmoid': Sigmoid(),
        'Relu': Relu(),
        'Softmax': Softmax()
    }
    
    for layer_data in model_data['layers']:
        # 创建Layer对象
        layer = Layer(
            input_size=layer_data['input_size'],
            output_size=layer_data['output_size'],
            activation=activation_map[layer_data['activation']]
        )
        # 加载权重
        layer.W = np.array(layer_data['W'])
        layer.b = np.array(layer_data['b'])
        layers.append(layer)
    
    # 创建神经网络（推理不需要训练，loss_func可以是任意的）
    net = NeuralNetwork(layers, loss_func=CrossEntropyLoss())
    return net


def load_ensemble_models(models_dir='best_models'):
    """
    加载所有5个最优模型
    
    Args:
        models_dir: 模型文件夹路径
    
    Returns:
        模型列表
    """
    models = []
    model_files = sorted([f for f in os.listdir(models_dir) if f.endswith('.json')])
    
    print(f"正在加载 {len(model_files)} 个模型...")
    for model_file in model_files:
        model_path = os.path.join(models_dir, model_file)
        model = load_single_model(model_path)
        models.append(model)
        print(f"  [OK] 已加载: {model_file}")
    
    return models


def load_test_data(test_dir):
    """
    加载测试集数据（格式与train文件夹相同）
    
    Args:
        test_dir: 测试集根目录，包含12个类别子文件夹（命名为1-12）
    
    Returns:
        X: (784, n_samples) 特征矩阵
        y: (n_samples,) 标签数组
        class_names: 类别名称列表
    """
    from PIL import Image
    
    test_path = Path(test_dir)
    
    X_list = []
    y_list = []
    class_names = []
    
    print(f"\n加载测试集: {test_dir}")
    print("-" * 60)
    
    # 按照训练时的顺序：类别1到12，标签0到11
    for class_idx in range(1, 13):
        class_dir = test_path / str(class_idx)
        
        if not class_dir.exists():
            print(f"警告: 文件夹 {class_dir} 不存在")
            continue
        
        class_name = str(class_idx)
        class_names.append(class_name)
        
        image_files = list(class_dir.glob("*.jpg")) + list(class_dir.glob("*.png")) + list(class_dir.glob("*.bmp"))
        
        for img_file in image_files:
            img = Image.open(img_file).convert('L')  # 灰度图
            img = img.resize((28, 28))  # 确保是28x28
            img_array = np.array(img).flatten() / 255.0  # 归一化到[0,1]
            
            X_list.append(img_array)
            y_list.append(class_idx - 1)  # 类别从0开始，与训练时一致
        
        print(f"  类别 {class_idx:2d}: {len(image_files):4d} 张图片")
    
    X = np.array(X_list).T  # (784, n_samples)
    y = np.array(y_list)
    
    print("-" * 60)
    print(f"测试集总计: {X.shape[1]} 张图片")
    
    return X, y, class_names


def ensemble_predict(models, X):
    """
    集成预测 - 使用投票机制
    
    Args:
        models: 模型列表（5个模型）
        X: (784, n_samples) 特征矩阵
    
    Returns:
        预测结果 (n_samples,)
    """
    n_samples = X.shape[1]
    n_models = len(models)
    
    # 存储每个模型的预测结果 (n_models, n_samples)
    all_predictions = np.zeros((n_models, n_samples), dtype=int)
    
    for i, model in enumerate(models):
        # 前向传播
        output = model.predict(X)  # (n_classes, n_samples)
        predictions = np.argmax(output, axis=0)  # (n_samples,)
        all_predictions[i] = predictions
    
    # 投票机制：对每个样本，选择出现最多的类别
    final_predictions = np.zeros(n_samples, dtype=int)
    for j in range(n_samples):
        # 统计每个类别的票数
        votes = np.bincount(all_predictions[:, j], minlength=12)
        final_predictions[j] = np.argmax(votes)
    
    return final_predictions


def evaluate_ensemble(models, X, y, class_names):
    """
    评估集成模型性能
    
    Args:
        models: 模型列表
        X: 特征矩阵
        y: 真实标签
        class_names: 类别名称
    
    Returns:
        准确率
    """
    print("\n" + "=" * 80)
    print("开始集成推理（5模型投票机制）")
    print("=" * 80)
    
    # 获取集成预测结果
    predictions = ensemble_predict(models, X)
    
    # 计算总体准确率
    accuracy = np.mean(predictions == y)
    
    # 计算每个类别的准确率
    print("\n各类别准确率:")
    print("-" * 60)
    class_accuracies = []
    for class_idx in range(12):
        mask = (y == class_idx)
        if np.sum(mask) > 0:
            class_acc = np.mean(predictions[mask] == y[mask])
            class_accuracies.append(class_acc)
            print(f"  类别 {class_idx:2d} ({class_names[class_idx]:8s}): "
                  f"{class_acc:.4f} ({class_acc*100:.2f}%)  "
                  f"[{np.sum(mask)} 张图片]")
    
    print("-" * 60)
    print(f"\n{'='*80}")
    print(f"集成模型总体准确率: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"{'='*80}")
    
    # 与单模型对比
    print("\n单模型性能对比:")
    print("-" * 60)
    for i, model in enumerate(models, 1):
        output = model.predict(X)
        single_pred = np.argmax(output, axis=0)
        single_acc = np.mean(single_pred == y)
        print(f"  模型 {i}: {single_acc:.4f} ({single_acc*100:.2f}%)")
    
    improvement = accuracy - np.mean([np.mean(np.argmax(m.predict(X), axis=0) == y) 
                                      for m in models])
    print("-" * 60)
    print(f"集成提升: +{improvement:.4f} (+{improvement*100:.2f}%)")
    
    return accuracy


def main():
    """
    主函数 - 修改这里的路径来指定测试集位置
    """
    # ========== 配置区域 ==========
    # 修改这里的路径为你的测试集路径
    TEST_DIR = r"..\test_data"  # 相对路径：上级目录的train文件夹
    MODELS_DIR = r"best_models_new"  # 当前文件夹下的best_models
    # ==============================
    
    print("=" * 80)
    print("手写汉字识别 - 集成推理系统")
    print("=" * 80)
    
    # 1. 加载5个最优模型
    models = load_ensemble_models(MODELS_DIR)
    
    # 2. 加载测试集
    X_test, y_test, class_names = load_test_data(TEST_DIR)
    
    # 3. 集成推理并评估
    accuracy = evaluate_ensemble(models, X_test, y_test, class_names)
    
    print(f"\n实验完成！最终准确率: {accuracy*100:.2f}%")
    
    return accuracy


if __name__ == "__main__":
    main()
