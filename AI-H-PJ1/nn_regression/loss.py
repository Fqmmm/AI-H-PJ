import numpy as np
from numpy import ndarray


class Loss:
    """损失函数基类"""
    def forward(self, Y_pred: ndarray, Y_true: ndarray) -> float:
        raise NotImplementedError

    def backward(self, Y_pred: ndarray, Y_true: ndarray) -> ndarray:
        raise NotImplementedError


class MSELoss(Loss):
    """均方误差损失 — 回归任务"""
    def forward(self, Y_pred: ndarray, Y_true: ndarray) -> float:
        m = Y_true.shape[1]
        return np.sum((Y_pred - Y_true) ** 2) / (2 * m)

    def backward(self, Y_pred: ndarray, Y_true: ndarray) -> ndarray:
        m = Y_true.shape[1]
        return (Y_pred - Y_true) / m

# (num_classes, batch_size)
class CrossEntropyLoss(Loss):
    """交叉熵损失 — 配合 Softmax 使用"""
    def forward(self, Y_pred: ndarray, Y_true: ndarray) -> float:
        m = Y_true.shape[1]
        Y_clipped = np.clip(Y_pred, 1e-12, 1 - 1e-12)
        return -np.sum(Y_true * np.log(Y_clipped)) / m

    def backward(self, Y_pred: ndarray, Y_true: ndarray) -> ndarray:
        # Softmax + CrossEntropy 合并梯度：(Ŷ - Y) / m
        m = Y_true.shape[1]
        return (Y_pred - Y_true) / m