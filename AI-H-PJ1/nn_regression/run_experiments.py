import numpy as np
import time
import json
from activation import Relu, Sigmoid, Tanh, Linear
from loss import MSELoss
from entity import Layer, NeuralNetwork
from util import plot_loss
import os

# 创建结果目录
os.makedirs("experiment_results", exist_ok=True)

# 生成数据
np.random.seed(42)
n_samples = 1000
x_all = np.random.uniform(-np.pi, np.pi, (1, n_samples))
y_all = np.sin(x_all)

# 输入归一化
x_mean, x_std = x_all.mean(), x_all.std()
x_all_norm = (x_all - x_mean) / x_std

# 打乱后 80/20 划分
indices = np.random.permutation(n_samples)
split = int(n_samples * 0.8)
x_train, y_train = x_all_norm[:, indices[:split]], y_all[:, indices[:split]]
x_test, y_test = x_all_norm[:, indices[split:]], y_all[:, indices[split:]]

# 存储所有实验结果
all_results = []

def run_experiment(name, layers, lr=0.01, lambda_=0.0, epochs=10000):
    """运行单个实验并记录结果"""
    print(f"\n{'='*60}")
    print(f"实验: {name}")
    print(f"{'='*60}")
    
    net = NeuralNetwork(
        layers=layers,
        loss_func=MSELoss(),
        lr=lr,
        lambda_=lambda_
    )
    
    start_time = time.time()
    losses = net.train(x_train, y_train, epochs=epochs, print_every=2000, batch_size=64)
    train_time = time.time() - start_time
    
    y_pred = net.predict(x_test)
    mae = np.mean(np.abs(y_pred - y_test))
    
    result = {
        "name": name,
        "mae": float(mae),
        "final_loss": float(losses[-1]),
        "train_time": float(train_time),
        "达标": bool(mae < 0.01),
        "层结构": " → ".join([str(l.input_size) for l in layers] + [str(layers[-1].output_size)]),
        "学习率": float(lr),
        "正则化": float(lambda_)
    }
    
    print(f"测试集 MAE: {mae:.6f}")
    print(f"最终损失: {losses[-1]:.6f}")
    print(f"训练耗时: {train_time:.2f}秒")
    print(f"是否达标 (< 0.01): {'✅ 是' if result['达标'] else '❌ 否'}")
    
    # 保存损失曲线
    safe_name = name.replace(" ", "_").replace("→", "-").replace(":", "_").replace("=", "")
    plot_loss(losses, title=name, save_path=f"experiment_results/{safe_name}.png")
    
    all_results.append(result)
    return result


print("\n" + "="*60)
print("开始运行对比实验")
print("="*60)

# 实验1: 不同网络深度
print("\n\n【实验组1: 不同网络深度】")
print("-" * 60)

run_experiment(
    "深度1: 浅层网络 [1→32→1]",
    [Layer(1, 32, Relu()), Layer(32, 1, Linear())]
)

run_experiment(
    "深度2: 中层网络 [1→64→64→1]",
    [Layer(1, 64, Relu()), Layer(64, 64, Relu()), Layer(64, 1, Linear())]
)

run_experiment(
    "深度3: 深层网络 [1→64→64→32→1]",
    [Layer(1, 64, Relu()), Layer(64, 64, Relu()), Layer(64, 32, Relu()), Layer(32, 1, Linear())]
)

run_experiment(
    "深度4: 更深网络 [1→64→64→64→32→1]",
    [Layer(1, 64, Relu()), Layer(64, 64, Relu()), Layer(64, 64, Relu()), Layer(64, 32, Relu()), Layer(32, 1, Linear())]
)

# 实验2: 不同网络宽度
print("\n\n【实验组2: 不同网络宽度】")
print("-" * 60)

run_experiment(
    "宽度1: 窄网络 [1→16→16→1]",
    [Layer(1, 16, Relu()), Layer(16, 16, Relu()), Layer(16, 1, Linear())]
)

run_experiment(
    "宽度2: 中等网络 [1→32→32→1]",
    [Layer(1, 32, Relu()), Layer(32, 32, Relu()), Layer(32, 1, Linear())]
)

run_experiment(
    "宽度3: 宽网络 [1→64→64→1]",
    [Layer(1, 64, Relu()), Layer(64, 64, Relu()), Layer(64, 1, Linear())]
)

run_experiment(
    "宽度4: 超宽网络 [1→128→128→1]",
    [Layer(1, 128, Relu()), Layer(128, 128, Relu()), Layer(128, 1, Linear())]
)

# 实验3: 不同激活函数
print("\n\n【实验组3: 不同激活函数】")
print("-" * 60)

run_experiment(
    "激活1: ReLU激活",
    [Layer(1, 64, Relu()), Layer(64, 64, Relu()), Layer(64, 1, Linear())]
)

run_experiment(
    "激活2: Tanh激活",
    [Layer(1, 64, Tanh()), Layer(64, 64, Tanh()), Layer(64, 1, Linear())]
)

run_experiment(
    "激活3: Sigmoid激活",
    [Layer(1, 64, Sigmoid()), Layer(64, 64, Sigmoid()), Layer(64, 1, Linear())]
)

# 实验4: 不同学习率
print("\n\n【实验组4: 不同学习率】")
print("-" * 60)

run_experiment(
    "学习率1: lr=0.001 (慢速)",
    [Layer(1, 64, Relu()), Layer(64, 64, Relu()), Layer(64, 1, Linear())],
    lr=0.001
)

run_experiment(
    "学习率2: lr=0.01 (标准)",
    [Layer(1, 64, Relu()), Layer(64, 64, Relu()), Layer(64, 1, Linear())],
    lr=0.01
)

run_experiment(
    "学习率3: lr=0.05 (快速)",
    [Layer(1, 64, Relu()), Layer(64, 64, Relu()), Layer(64, 1, Linear())],
    lr=0.05
)

run_experiment(
    "学习率4: lr=0.1 (激进)",
    [Layer(1, 64, Relu()), Layer(64, 64, Relu()), Layer(64, 1, Linear())],
    lr=0.1
)

# 实验5: L2正则化
print("\n\n【实验组5: L2正则化对比】")
print("-" * 60)

run_experiment(
    "正则化1: 无正则化 (λ=0)",
    [Layer(1, 64, Relu()), Layer(64, 64, Relu()), Layer(64, 1, Linear())],
    lambda_=0.0
)

run_experiment(
    "正则化2: L2正则化 (λ=0.001)",
    [Layer(1, 64, Relu()), Layer(64, 64, Relu()), Layer(64, 1, Linear())],
    lambda_=0.001
)

run_experiment(
    "正则化3: 强正则化 (λ=0.01)",
    [Layer(1, 64, Relu()), Layer(64, 64, Relu()), Layer(64, 1, Linear())],
    lambda_=0.01
)

# 保存汇总结果
print("\n\n" + "="*60)
print("所有实验完成！汇总结果：")
print("="*60)

# 按MAE排序
all_results.sort(key=lambda x: x["mae"])

print("\n按MAE排序（从好到差）：")
print(f"{'排名':<4} {'实验名称':<35} {'MAE':<10} {'达标':<6} {'训练时间(s)':<12}")
print("-" * 80)
for i, r in enumerate(all_results, 1):
    print(f"{i:<4} {r['name']:<35} {r['mae']:<10.6f} {'✅' if r['达标'] else '❌':<6} {r['train_time']:<12.2f}")

# 保存为JSON
with open("experiment_results/results.json", "w", encoding="utf-8") as f:
    json.dump(all_results, f, ensure_ascii=False, indent=2)

print(f"\n详细结果已保存到: experiment_results/results.json")
print(f"所有损失曲线图已保存到: experiment_results/*.png")
