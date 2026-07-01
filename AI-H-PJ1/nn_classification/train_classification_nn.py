import numpy as np
import os
from PIL import Image
from activation import *
from loss import CrossEntropyLoss
from entity import Layer, NeuralNetwork
from util import plot_loss


def load_dataset(data_dir, n_classes=12, is_tanh=0):
    """
    从文件夹加载手写汉字数据集
    文件夹结构: data_dir/1/, data_dir/2/, ..., data_dir/12/
    每个子文件夹包含该类别的 BMP 图片
    """
    X_list = []
    y_list = []
    
    for class_idx in range(1, n_classes + 1):
        class_dir = os.path.join(data_dir, str(class_idx))
        if not os.path.exists(class_dir):
            print(f"警告: 文件夹 {class_dir} 不存在")
            continue
        
        for filename in os.listdir(class_dir):
            if filename.endswith('.bmp'):
                img_path = os.path.join(class_dir, filename)
                img = Image.open(img_path).convert('L')  # 转为灰度图
                img_array = np.array(img).flatten()  # 展平为一维
                X_list.append(img_array)
                y_list.append(class_idx - 1)  # 类别从 0 开始
    if is_tanh:
        X = np.array(X_list).T / 127.5 - 1  # (784, n_samples), 归一化到 [-1,1]
        y = np.array(y_list)            # (n_samples,)   
    else:
        X = np.array(X_list).T / 255.0  # (784, n_samples), 归一化到 [0,1]
        y = np.array(y_list)            # (n_samples,)
    
    return X, y


def k_fold_cross_validation(X, y, n_classes, k=5, epochs=500, lr=0.1, batch_size=128, lambda_=0.0):
    """
    K-Fold 交叉验证
    lambda_: L2正则化系数
    """
    n_samples = X.shape[1]
    fold_size = n_samples // k
    accuracies = []
    all_losses = []
    
    print(f"\n{'='*50}")
    print(f"开始 {k}-Fold 交叉验证")
    print(f"总样本数: {n_samples}, 每个 fold 约 {fold_size} 个样本")
    print(f"L2正则化系数: {lambda_}")
    print(f"{'='*50}\n")
    
    for fold in range(k):
        print(f"--- Fold {fold + 1}/{k} ---")
        
        # 划分验证集索引
        val_start = fold * fold_size
        val_end = val_start + fold_size if fold < k - 1 else n_samples
        
        # 划分数据
        val_idx = np.arange(val_start, val_end)
        train_idx = np.concatenate([np.arange(0, val_start), np.arange(val_end, n_samples)])
        
        X_train = X[:, train_idx]
        y_train = y[train_idx]
        X_val = X[:, val_idx]
        y_val = y[val_idx]
        
        # one-hot 编码
        Y_train = np.zeros((n_classes, len(train_idx)))
        Y_train[y_train, np.arange(len(train_idx))] = 1     # 花式索引，第一个数组提供行索引，第二个数组提供列索引
        
        # 创建新网络
        # net = NeuralNetwork(
        #     layers=[
        #         Layer(784, 128, Sigmoid()),
        #         Layer(128, 64, Sigmoid()),
        #         Layer(64, 64, Sigmoid()),
        #         Layer(64, n_classes, Softmax()),
        #     ],
        #     loss_func=CrossEntropyLoss(),
        #     lr=lr,
        #     lambda_=lambda_
        # )
        net = NeuralNetwork(
            layers=[
                Layer(784, 256, Tanh()),
                Layer(256, 128, Tanh()),
                Layer(128, 64, Tanh()),
                Layer(64, n_classes, Softmax()),
            ],
            loss_func=CrossEntropyLoss(),
            lr=lr,
            # momentum=0.9,
            lambda_=lambda_
        )
        
        # 训练（使用学习率衰减优化）
        losses = net.train(X_train, Y_train, epochs=epochs, print_every=epochs/10, 
                          batch_size=batch_size, lr_decay=0.95, lr_decay_step=150)
        all_losses.append(losses)
        
        # 验证
        Y_pred = net.predict(X_val)
        pred_labels = np.argmax(Y_pred, axis=0)
        accuracy = np.mean(pred_labels == y_val)
        accuracies.append(accuracy)
        print(f"Fold {fold + 1} 验证准确率: {accuracy:.4f} ({accuracy*100:.2f}%)\n")
    
    # 汇总
    mean_acc = np.mean(accuracies)
    std_acc = np.std(accuracies)
    print(f"{'='*50}")
    print(f"{k}-Fold 交叉验证结果:")
    print(f"各 Fold 准确率: {[f'{acc:.4f}' for acc in accuracies]}")
    print(f"平均准确率: {mean_acc:.4f} ± {std_acc:.4f} ({mean_acc*100:.2f}% ± {std_acc*100:.2f}%)")
    print(f"{'='*50}")
    
    return accuracies, all_losses


# 加载数据
print("加载手写汉字数据集...")
data_dir = r"..\train"  # 相对路径：上级目录的train文件夹
n_classes = 12
is_tanh = 1
print(f"输入归一化模式: is_tanh={is_tanh} ({'[-1,1]' if is_tanh else '[0,1]'})")

X_all, y_labels = load_dataset(data_dir, n_classes, is_tanh=is_tanh)
print(f"数据集大小: {X_all.shape[1]} 张图片, {n_classes} 个类别")

# 随机打乱数据
np.random.seed(42)
shuffle_idx = np.random.permutation(X_all.shape[1])
X_all = X_all[:, shuffle_idx]
y_labels = y_labels[shuffle_idx]

# 执行 5-Fold 交叉验证（使用最优配置：1500 epochs + 学习率衰减）
accuracies, all_losses = k_fold_cross_validation(
    X_all, y_labels, n_classes, 
    k=5, epochs=1500, lr=0.1, batch_size=128
)

# 绘制最后一个 fold 的 loss 曲线
plot_loss(all_losses[-1], title="Handwritten Chinese Character Classification Loss (Last Fold)")
