import pickle
import numpy as np
from activation import Relu, Linear
from loss import MSELoss
from entity import Layer, NeuralNetwork

ACTIVATIONS = {"Relu": Relu, "Linear": Linear}


def load_model(ckpt_path):
    with open(ckpt_path, "rb") as f:
        ckpt = pickle.load(f)

    layers = []
    for ld in ckpt["layers"]:
        layer = Layer(ld["input_size"], ld["output_size"], ACTIVATIONS[ld["activation"]]())
        layer.W = ld["W"]
        layer.b = ld["b"]
        layers.append(layer)

    net = NeuralNetwork(layers=layers, loss_func=MSELoss(), lr=ckpt["lr"], lambda_=ckpt["lambda_"])
    return net, ckpt["x_mean"], ckpt["x_std"]


if __name__ == "__main__":
    net, x_mean, x_std = load_model("checkpoints/regression.ckpt")

    # 推理：预测 sin(x)
    x_new = np.linspace(-np.pi, np.pi, 20).reshape(1, -1)   # shape (1, N)
    x_norm = (x_new - x_mean) / x_std                        # 用训练时的归一化参数
    y_pred = net.predict(x_norm)
    y_true = np.sin(x_new)

    mae = np.mean(np.abs(y_pred - y_true))
    print(f"推理 MAE: {mae:.6f}")
    for xi, yp, yt in zip(x_new.ravel(), y_pred.ravel(), y_true.ravel()):
        print(f"x={xi:+.3f}  pred={yp:+.4f}  true={yt:+.4f}")
