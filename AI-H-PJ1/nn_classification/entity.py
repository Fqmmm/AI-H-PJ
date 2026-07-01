import numpy as np
from loss import *

class Layer:
    def __init__(
        self,
        input_size,
        output_size,
        activation,
        init_mode: str = "auto",
        dropout_rate: float = 0.0,
        bias_init: float = 0.0,
    ):
        """
        input_size:  输入神经元数
        output_size: 输出神经元数
        activation:  激活函数对象（如 ReLU(), Sigmoid()）
        init_mode:   初始化方式：
                     - "auto"   : ReLU 用 kaiming，其它用 xavier（默认）
                     - "random" : 小随机数初始化
                     - "kaiming": 强制使用 kaiming
                     - "xavier" : 强制使用 xavier
        dropout_rate: Dropout 丢弃比例（0 表示关闭，0.1 表示训练时丢弃 10%）
        bias_init:   偏置初始化常数（默认 0.0）
        """
        self.input_size = input_size
        self.output_size = output_size
        self.activation = activation

        # 获取激活函数的名字
        act_name = activation.__class__.__name__.lower()
        init_mode = init_mode.lower()

        # 先初始化W
        if init_mode == "auto":
            # 智能选择初始化策略
            if 'relu' in act_name:
                scale = np.sqrt(2.0 / input_size)
                self.W = np.random.randn(output_size, input_size) * scale
                print("使用kaiming初始化")
            else:
                scale = np.sqrt(2.0 / (input_size + output_size))
                self.W = np.random.randn(output_size, input_size) * scale
                print("使用xavier初始化")
        elif init_mode == "random":
            self.W = np.random.randn(output_size, input_size) * 0.01
            print("使用随机初始化")
        elif init_mode == "kaiming":
            scale = np.sqrt(2.0 / input_size)
            self.W = np.random.randn(output_size, input_size) * scale
            print("使用kaiming初始化(强制)")
        elif init_mode == "xavier":
            scale = np.sqrt(2.0 / (input_size + output_size))
            self.W = np.random.randn(output_size, input_size) * scale
            print("使用xavier初始化(强制)")
        else:
            raise ValueError(
                f"不支持的 init_mode: {init_mode}，可选值为 auto/random/kaiming/xavier"
            )

        # 再初始化b
        self.b = np.full((output_size, 1), float(bias_init))

        # 检查dropout rate
        self.dropout_rate = float(dropout_rate)
        if not (0.0 <= self.dropout_rate < 1.0):
            raise ValueError(f"dropout_rate 必须在 [0, 1) 内，当前值: {self.dropout_rate}")

        # 缓存
        self.X = None   # 本层的输入（矩阵）
        self.Z = None   # 激活函数净输入（矩阵）
        self.dropout_mask = None

        # 梯度
        self.dW = None
        self.db = None

        # 动量缓存
        # 用于记录上一次的更新“速度”
        self.V_dW = np.zeros_like(self.W)
        self.V_db = np.zeros_like(self.b)

    def forward(self, X, training=False):
        self.X = X
        self.Z = self.W @ self.X + self.b
        A = self.activation.forward(self.Z)

        # 训练模式开启dropout
        if training and self.dropout_rate > 0.0:
            keep_prob = 1.0 - self.dropout_rate
            self.dropout_mask = (np.random.rand(*A.shape) < keep_prob).astype(A.dtype) / keep_prob  # 缩放，保持scale
            A = A * self.dropout_mask
        else:
            self.dropout_mask = None

        return A

    def backward(self, dA):
        """
        反向传播: 接收损失对本层输出的梯度，返回损失对本层输入的梯度
        """
        if self.dropout_mask is not None:
            dA = dA * self.dropout_mask

        dZ = dA * self.activation.derivative(self.Z)
        self.dW = dZ @ self.X.T
        self.db = np.sum(dZ, axis=1, keepdims=True)

        # 传给前一层
        return self.W.T @ dZ

    def update(self, lr, momentum=0.0):
        # V = momentum * V + dW
        self.V_dW = momentum * self.V_dW + self.dW
        self.V_db = momentum * self.V_db + self.db

        # W = W - lr * V
        self.W -= lr * self.V_dW
        self.b -= lr * self.V_db
        # =================================================


class NeuralNetwork:
    # 增加 momentum 参数
    def __init__(self, layers: list[Layer], loss_func: Loss, lr: float = 0.01, lambda_: float = 0.0, momentum: float = 0.0):
        """
        layers:     层列表
        loss_func:  损失函数
        lr:         学习率
        lambda_:    L2正则化系数 (0 表示不使用正则化)
        momentum:   动量系数 (通常设置为 0.9，0 表示普通朴素SGD)
        """
        self.layers = layers
        self.loss_func = loss_func
        self.lr = lr
        self.lambda_ = lambda_
        self.momentum = momentum
        
        if momentum != 0:
            print(f"动量梯度下降，momentum={momentum}")

        # 断言：确保相邻层的神经元数量匹配
        for i in range(len(layers) - 1):
            assert layers[i].output_size == layers[i + 1].input_size, \
                f"层 {i} 的输出大小 ({layers[i].output_size}) != 层 {i + 1} 的输入大小 ({layers[i + 1].input_size})"

    def forward(self, X, training=False):
        for layer in self.layers:
            X = layer.forward(X, training=training)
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
            layer.update(self.lr, self.momentum)

    def predict(self, X):
        return self.forward(X, training=False)

    def train_step(self, X, Y_true):
        Y_pred = self.forward(X, training=True)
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
        m = X_train.shape[1]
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
                indices = np.random.permutation(m)
                X_shuffled = X_train[:, indices]
                Y_shuffled = Y_train[:, indices]
                epoch_loss = 0.0
                n_batches = 0
                for i in range(0, m, batch_size):
                    X_batch = X_shuffled[:, i:i+batch_size]
                    Y_batch = Y_shuffled[:, i:i+batch_size]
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
        
        # 恢复初始学习率
        self.lr = initial_lr

        return losses
