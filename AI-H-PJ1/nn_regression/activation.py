import numpy as np
from numpy import ndarray


class Activation:
    """激活函数基类"""
    def forward(self, Z: ndarray) -> ndarray:
        raise NotImplementedError

    def derivative(self, Z: ndarray) -> ndarray:
        raise NotImplementedError


class Relu(Activation):
    def forward(self, Z: ndarray) -> ndarray:
        return np.maximum(0, Z)

    def derivative(self, Z: ndarray) -> ndarray:
        return (Z > 0).astype(float)    # 转成float


class Sigmoid(Activation):
    def forward(self, Z: ndarray) -> ndarray:
        Z_clipped = np.clip(Z, -500, 500)   # 截断，防止溢出
        return 1 / (1 + np.exp(-Z_clipped))

    def derivative(self, Z: ndarray) -> ndarray:
        S = self.forward(Z)
        return S * (1 - S)


class Tanh(Activation):
    def forward(self, Z: ndarray) -> ndarray:
        return np.tanh(Z)

    def derivative(self, Z: ndarray) -> ndarray:
        return 1 - np.tanh(Z) ** 2


class Softmax(Activation):
    def forward(self, Z: ndarray) -> ndarray:
        Exp_Z = np.exp(Z - np.max(Z, axis=0, keepdims=True))    # 防止数值溢出
        return Exp_Z / np.sum(Exp_Z, axis=0, keepdims=True)

    def derivative(self, Z: ndarray) -> ndarray:
        # Softmax 导数与 CrossEntropy 合并计算，此处占位
        return np.ones_like(Z)  # 全1的数组


class Linear(Activation):
    def forward(self, Z: ndarray) -> ndarray:
        return Z

    def derivative(self, Z: ndarray) -> ndarray:
        return np.ones_like(Z)  # 全1的数组