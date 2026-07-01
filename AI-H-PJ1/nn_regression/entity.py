import numpy as np
from loss import *


class Layer:

    def __init__(self, input_size, output_size, activation):
        """
        input_size:  输入神经元数
        output_size: 输出神经元数
        activation:  激活函数对象（如 ReLU(), Sigmoid()）
        """
        self.input_size = input_size
        self.output_size = output_size
        self.activation = activation

        # Xavier初始化
        scale = np.sqrt(2.0 / (input_size + output_size))
        self.W = np.random.randn(output_size, input_size) * scale   # (n_out, n_in)
        self.b = np.zeros((output_size, 1))         # (n_out, 1)

        # 缓存
        self.X = None   # 本层的输入（矩阵）    (n_in, m), m是样本数
        self.Z = None   # 激活函数净输入（矩阵） (n_out, m)

        # 梯度
        self.dW = None  # 与W形状相同
        self.db = None  # 与b形状相同

    def forward(self, X):
        self.X = X
        self.Z = self.W @ self.X + self.b
        A = self.activation.forward(self.Z)
        return A

    def backward(self, dA):
        """
        反向传播: 接收损失对本层输出的梯度，返回损失对本层输入的梯度
        dA是后一层返回的梯度
        """
        dZ = dA * self.activation.derivative(self.Z)
        self.dW = dZ @ self.X.T
        self.db = np.sum(dZ, axis=1, keepdims=True)     # 保持维度，防止[[...]]变成[...]

        # 传给前一层
        return self.W.T @ dZ    # 即前一层的dA=\partial L / \partial X

    def update(self, lr):
        self.W -= lr * self.dW
        self.b -= lr * self.db


class NeuralNetwork:
    def __init__(self, layers: list[Layer], loss_func: Loss, lr: float = 0.01, lambda_: float = 0.0):
        """
        layers:     层列表
        loss_func:  损失函数
        lr:         学习率
        lambda_:    L2正则化系数 (0 表示不使用正则化)
        """
        self.layers = layers
        self.loss_func = loss_func
        self.lr = lr
        self.lambda_ = lambda_
        
        # 断言：确保相邻层的神经元数量匹配
        for i in range(len(layers) - 1):
            assert layers[i].output_size == layers[i + 1].input_size, \
                f"层 {i} 的输出大小 ({layers[i].output_size}) != 层 {i + 1} 的输入大小 ({layers[i + 1].input_size})"

    def forward(self, X):
        for layer in self.layers:
            X = layer.forward(X)
        return X

    def backward(self, Y_pred, Y_true):
        dA = self.loss_func.backward(Y_pred, Y_true)
        for layer in reversed(self.layers):
            dA = layer.backward(dA)

    def update(self):
        for layer in self.layers:
            # L2正则化：对权重梯度添加正则项
            if self.lambda_ > 0:
                layer.dW += self.lambda_ * layer.W
            layer.update(self.lr)

    def predict(self, X):
        return self.forward(X)

    def train_step(self, X, Y_true):
        Y_pred = self.predict(X)
        loss = self.loss_func.forward(Y_pred, Y_true)
        
        # L2正则化：添加权重惩罚项到损失
        if self.lambda_ > 0:
            l2_penalty = 0.5 * self.lambda_ * sum(np.sum(layer.W ** 2) for layer in self.layers)
            loss += l2_penalty
        
        self.backward(Y_pred, Y_true)
        self.update()
        return loss

    def train(self, X_train, Y_train, epochs=1000, print_every=100,
              batch_size=None, patience=None, lr_decay=None, lr_decay_step=None):
        """
        batch_size: None 表示全量训练；否则 mini-batch
        patience:   None 表示不用 early stopping；否则连续 patience 个 epoch 无改善则停止
        lr_decay:   学习率衰减因子 (例如 0.95 表示每次衰减到原来的95%)
        lr_decay_step: 每多少个epoch进行一次学习率衰减
        """
        m = X_train.shape[1]    # x_train的形状：(特征数，样本数)
        losses = []
        best_loss = float('inf')
        wait = 0
        
        # 保存初始学习率
        initial_lr = self.lr

        for epoch in range(epochs):
            # 学习率衰减
            if lr_decay is not None and lr_decay_step is not None:
                if (epoch + 1) % lr_decay_step == 0:
                    self.lr *= lr_decay
                    if print_every and (epoch + 1) % print_every == 0:
                        print(f"  学习率衰减至: {self.lr:.6f}")
            
            # 全量梯度下降
            if batch_size is None:
                loss = self.train_step(X_train, Y_train)

            # mini-batch
            else:
                # 随机打乱
                indices = np.random.permutation(m)
                X_shuffled = X_train[:, indices]
                Y_shuffled = Y_train[:, indices]
                epoch_loss = 0.0
                n_batches = 0
                for i in range(0, m, batch_size):
                    X_batch = X_shuffled[:, i:i+batch_size]     # 选择一个小批量
                    Y_batch = Y_shuffled[:, i:i+batch_size]     # 选择一个小批量
                    batch_loss = self.train_step(X_batch, Y_batch)
                    epoch_loss += batch_loss
                    n_batches += 1
                loss = epoch_loss / n_batches

            losses.append(loss)

            if print_every and (epoch + 1) % print_every == 0:
                print(f"Epoch {epoch+1}/{epochs}, Loss: {loss:.6f}, LR: {self.lr:.6f}")

            # 早停
            if patience is not None:
                if loss < best_loss:
                    best_loss = loss
                    wait = 0
                else:
                    wait += 1
                    if wait >= patience:
                        print(f"Early stopping at epoch {epoch+1}")
                        break
        
        # 恢复初始学习率（避免影响后续fold）
        self.lr = initial_lr

        return losses
