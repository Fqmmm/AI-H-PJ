import os
import pickle
import numpy as np
from activation import Relu, Linear, Sigmoid
from loss import MSELoss
from entity import Layer, NeuralNetwork
from util import plot_loss

# 生成数据
np.random.seed(42)
n_samples = 1000
x_all = np.random.uniform(-np.pi, np.pi, (1, n_samples))    # 统一采样
y_all = np.sin(x_all)

# 输入归一化
x_mean, x_std = x_all.mean(), x_all.std()
x_all_norm = (x_all - x_mean) / x_std

# 打乱后 80/20 划分
indices = np.random.permutation(n_samples)
split = int(n_samples * 0.8)
x_train, y_train = x_all_norm[:, indices[:split]], y_all[:, indices[:split]]
x_test, y_test = x_all_norm[:, indices[split:]], y_all[:, indices[split:]]

net = NeuralNetwork(
    layers=[
        Layer(1, 128, Sigmoid()),
        Layer(128, 64, Relu()),
        Layer(64, 32, Relu()),
        # Layer(32, 32, Relu()),
        Layer(32, 1, Linear()),
    ],
    loss_func=MSELoss(),
    lr=0.01
)

losses = net.train(x_train, y_train, epochs=10000, print_every=2000, batch_size=64)

y_pred = net.predict(x_test)
mae = np.mean(np.abs(y_pred - y_test))
print(f"\n测试集 MAE: {mae:.6f}")
print(f"要求 < 0.01 → {'✅ 达标' if mae < 0.01 else '❌ 未达标'}")

# 保存 checkpoint
ckpt_dir = "checkpoints"
os.makedirs(ckpt_dir, exist_ok=True)
ckpt = {
    "layers": [
        {
            "W": layer.W,
            "b": layer.b,
            "input_size": layer.input_size,
            "output_size": layer.output_size,
            "activation": layer.activation.__class__.__name__,
        }
        for layer in net.layers
    ],
    "lr": net.lr,
    "lambda_": net.lambda_,
    "x_mean": x_mean,
    "x_std": x_std,
    "test_mae": float(mae),
}
ckpt_path = os.path.join(ckpt_dir, "regression.ckpt")
with open(ckpt_path, "wb") as f:
    pickle.dump(ckpt, f)
print(f"✓ ckpt 已保存: {ckpt_path}")
