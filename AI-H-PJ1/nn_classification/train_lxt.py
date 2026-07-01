import numpy as np
import os
from PIL import Image

from activation import Tanh, Softmax, Relu, Sigmoid
from loss import CrossEntropyLoss
from entity import Layer, NeuralNetwork


def load_dataset(data_dir, n_classes=12, is_tanh=0):
    """加载数据集，is_tanh=1 时归一化到 [-1,1]，否则归一化到 [0,1]。"""
    x_list = []
    y_list = []

    for class_idx in range(1, n_classes + 1):
        class_dir = os.path.join(data_dir, str(class_idx))
        if not os.path.exists(class_dir):
            continue
        for filename in os.listdir(class_dir):
            if filename.lower().endswith(".bmp"):
                img_path = os.path.join(class_dir, filename)
                img = Image.open(img_path).convert("L")
                img_array = np.array(img, dtype=np.float32).reshape(-1)
                if is_tanh:
                    x_list.append(img_array / 127.5 - 1.0)
                else:
                    x_list.append(img_array / 255.0)
                y_list.append(class_idx - 1)

    if not x_list:
        raise ValueError(f"未在 {data_dir} 中读取到 BMP 数据。")

    x = np.array(x_list, dtype=np.float32).T
    y = np.array(y_list, dtype=np.int64)
    return x, y


def one_hot(y, n_classes):
    y_mat = np.zeros((n_classes, y.shape[0]), dtype=np.float32)
    y_mat[y, np.arange(y.shape[0])] = 1.0
    return y_mat


def shift_image(img_2d, shift_x, shift_y):
    """平移图像并使用 0 填充边界。"""
    h, w = img_2d.shape
    out = np.zeros_like(img_2d)

    src_x_start = max(0, -shift_x)
    src_x_end = min(w, w - shift_x) if shift_x >= 0 else w
    dst_x_start = max(0, shift_x)
    dst_x_end = dst_x_start + (src_x_end - src_x_start)

    src_y_start = max(0, -shift_y)
    src_y_end = min(h, h - shift_y) if shift_y >= 0 else h
    dst_y_start = max(0, shift_y)
    dst_y_end = dst_y_start + (src_y_end - src_y_start)

    if src_x_end > src_x_start and src_y_end > src_y_start:
        out[dst_y_start:dst_y_end, dst_x_start:dst_x_end] = img_2d[src_y_start:src_y_end, src_x_start:src_x_end]
    return out


def augment_train_data(
    x_train,
    y_train,
    num_augmented=2,
    max_shift=3,
    noise_std=0.0,
    seed=42,
    is_tanh=0,
):
    """
    数据增强：将训练集扩展为 num_augmented 倍（num_augmented=2 即 2x）。
    每个增强副本使用随机平移（±max_shift）和可选高斯噪声（noise_std）。
    """
    if num_augmented < 1:
        raise ValueError(f"num_augmented 必须 >= 1，当前值: {num_augmented}")

    rng = np.random.default_rng(seed)
    m = x_train.shape[1]
    clip_min, clip_max = (-1.0, 1.0) if is_tanh else (0.0, 1.0)
    x_blocks = [x_train]
    y_blocks = [y_train]

    for _ in range(num_augmented - 1):
        x_aug = np.empty_like(x_train)

        for i in range(m):
            img = x_train[:, i].reshape(28, 28)
            shift_x = int(rng.integers(-max_shift, max_shift + 1))
            shift_y = int(rng.integers(-max_shift, max_shift + 1))
            shifted = shift_image(img, shift_x, shift_y)
            noisy = shifted + rng.normal(0.0, noise_std, size=shifted.shape)
            x_aug[:, i] = np.clip(noisy, clip_min, clip_max).reshape(-1)

        x_blocks.append(x_aug)
        y_blocks.append(y_train)

    x_out = np.concatenate(x_blocks, axis=1)
    y_out = np.concatenate(y_blocks, axis=0)
    return x_out, y_out


def stratified_kfold_indices(y, n_classes=12, k=5, seed=42):
    """返回分层 K-Fold 的索引列表：[(train_idx, val_idx), ...]"""
    rng = np.random.default_rng(seed)
    m = y.shape[0]
    all_idx = np.arange(m, dtype=np.int64)
    per_class_splits = []

    for cls in range(n_classes):
        cls_idx = np.where(y == cls)[0]
        if cls_idx.size == 0:
            per_class_splits.append([np.array([], dtype=np.int64) for _ in range(k)])
            continue
        rng.shuffle(cls_idx)
        per_class_splits.append([arr.astype(np.int64) for arr in np.array_split(cls_idx, k)])

    folds = []
    for fold_id in range(k):
        val_parts = [parts[fold_id] for parts in per_class_splits if parts[fold_id].size > 0]
        val_idx = np.concatenate(val_parts) if val_parts else np.array([], dtype=np.int64)
        rng.shuffle(val_idx)

        mask = np.ones(m, dtype=bool)
        mask[val_idx] = False
        train_idx = all_idx[mask]
        rng.shuffle(train_idx)

        folds.append((train_idx, val_idx))

    return folds


def snapshot_model(net):
    return [(layer.W.copy(), layer.b.copy(), layer.V_dW.copy(), layer.V_db.copy()) for layer in net.layers]


def restore_model(net, state):
    for layer, (w, b, v_dw, v_db) in zip(net.layers, state):
        layer.W = w.copy()
        layer.b = b.copy()
        layer.V_dW = v_dw.copy()
        layer.V_db = v_db.copy()


def evaluate_accuracy(net, x, y):
    y_pred = net.predict(x)
    pred_labels = np.argmax(y_pred, axis=0)
    return float(np.mean(pred_labels == y))


def train_with_early_stopping(
    net,
    x_train,
    y_train,
    x_val,
    y_val,
    n_classes=12,
    epochs=800,
    batch_size=64,
    patience=40,
    min_delta=1e-4,
    seed=42,
    log_prefix="",
):
    rng = np.random.default_rng(seed)
    y_train_one_hot = one_hot(y_train, n_classes)
    m = x_train.shape[1]
    n_batches = (m + batch_size - 1) // batch_size

    best_val_acc = -np.inf
    best_epoch = 0
    best_state = snapshot_model(net)
    wait = 0

    for epoch in range(1, epochs + 1):
        indices = rng.permutation(m)
        x_shuffled = x_train[:, indices]
        y_shuffled = y_train_one_hot[:, indices]

        epoch_loss = 0.0
        for i in range(0, m, batch_size):
            x_batch = x_shuffled[:, i:i + batch_size]
            y_batch = y_shuffled[:, i:i + batch_size]
            epoch_loss += float(net.train_step(x_batch, y_batch))
        epoch_loss /= n_batches

        train_acc = evaluate_accuracy(net, x_train, y_train)
        val_acc = evaluate_accuracy(net, x_val, y_val)
        improved = val_acc > (best_val_acc + min_delta)

        if improved:
            best_val_acc = val_acc
            best_epoch = epoch
            best_state = snapshot_model(net)
            wait = 0
        else:
            wait += 1

        print(
            f"{log_prefix}Epoch {epoch:4d}/{epochs} | "
            f"Loss={epoch_loss:.6f} | "
            f"TrainAcc={train_acc * 100:.2f}% | "
            f"ValAcc={val_acc * 100:.2f}% | "
            f"Best={best_val_acc * 100:.2f}% | "
            f"Batches={n_batches}"
        )

        if wait >= patience:
            print(f"{log_prefix}Early stopping 触发: 连续 {patience} 个 epoch 无提升，停止于 epoch {epoch}。")
            break

    restore_model(net, best_state)
    return best_val_acc, best_epoch, n_batches


def build_model(n_classes, lr, lambda_, dropout_rate=0.0, bias_init=0.0, momentum=0):
    return NeuralNetwork(
        layers=[
            Layer(784, 256, Tanh(), dropout_rate=dropout_rate, bias_init=bias_init),
            Layer(256, 128, Tanh(), dropout_rate=dropout_rate, bias_init=bias_init),
            Layer(128, 64, Tanh(), dropout_rate=dropout_rate, bias_init=bias_init),
            Layer(64, 32, Tanh(), dropout_rate=dropout_rate, bias_init=bias_init),
            Layer(32, n_classes, Softmax(), bias_init=bias_init),
        ],
        # layers=[
        #     Layer(784, 128, Relu(), init_mode="kaiming", dropout_rate=dropout_rate, bias_init=bias_init),
        #     Layer(128, 64, Relu(), init_mode="kaiming", dropout_rate=dropout_rate, bias_init=bias_init),
        #     Layer(64, n_classes, Softmax(), init_mode="kaiming", bias_init=bias_init),
        # ],
        loss_func=CrossEntropyLoss(),
        lr=lr,
        lambda_=lambda_,
        momentum=momentum
    )


def run_kfold_cross_validation(
    x_all,
    y_all,
    n_classes,
    k_folds,
    epochs,
    lr,
    lambda_,
    batch_size,
    patience,
    min_delta,
    num_augmented,
    max_shift,
    noise_std,
    seed,
    is_tanh,
    dropout_rate,
    bias_init,
    momentum
):
    folds = stratified_kfold_indices(y_all, n_classes=n_classes, k=k_folds, seed=seed)
    fold_accuracies = []

    for fold_id, (train_idx, val_idx) in enumerate(folds, start=1):
        print("\n" + "-" * 80)
        print(f"Fold {fold_id}/{k_folds}")
        print("-" * 80)

        x_train = x_all[:, train_idx]
        y_train = y_all[train_idx]
        x_val = x_all[:, val_idx]
        y_val = y_all[val_idx]
        print(f"训练集(增强前): {x_train.shape[1]}, 验证集: {x_val.shape[1]}")

        x_train_aug, y_train_aug = augment_train_data(
            x_train,
            y_train,
            num_augmented=num_augmented,
            max_shift=max_shift,
            noise_std=noise_std,
            seed=seed + fold_id,
            is_tanh=is_tanh,
        )
        print(f"训练集(增强后): {x_train_aug.shape[1]} (扩展为 {num_augmented}x)")

        net = build_model(
            n_classes=n_classes,
            lr=lr,
            lambda_=lambda_,
            dropout_rate=dropout_rate,
            bias_init=bias_init,
            momentum=momentum
        )
        best_val_acc, best_epoch, n_batches = train_with_early_stopping(
            net=net,
            x_train=x_train_aug,
            y_train=y_train_aug,
            x_val=x_val,
            y_val=y_val,
            n_classes=n_classes,
            epochs=epochs,
            batch_size=batch_size,
            patience=patience,
            min_delta=min_delta,
            seed=seed + fold_id * 1000,
            log_prefix=f"[Fold {fold_id}] ",
        )

        val_acc = evaluate_accuracy(net, x_val, y_val)
        fold_accuracies.append(val_acc)

        print(f"[Fold {fold_id}] batch_size={batch_size}, 每个 epoch batch 数: {n_batches}")
        print(f"[Fold {fold_id}] 最佳验证准确率: {best_val_acc * 100:.2f}% (epoch {best_epoch})")
        print(f"[Fold {fold_id}] 恢复最佳参数后验证集准确率: {val_acc * 100:.2f}%")

    return fold_accuracies


def main():
    # 固定配置（按你给的组合）
    data_dir = r"..\train"
    n_classes = 12
    epochs = 800
    lr = 0.1
    lambda_ = 1e-4
    batch_size = 64
    patience = 60
    min_delta = 1e-4
    k_folds = 5
    num_augmented = 2
    max_shift = 3
    noise_std = 0.02
    seed = 42
    is_tanh = 0
    dropout_rate = 0
    bias_init = 0
    momentum = 0

    np.random.seed(seed)

    print("=" * 80)
    print("train_lxt.py | L2正则化 + EarlyStopping + 数据增强 + batch_size=64")
    print("=" * 80)
    print(f"输入归一化模式: is_tanh={is_tanh} ({'[-1,1]' if is_tanh else '[0,1]'})")
    print(f"Dropout: {dropout_rate}")
    print(f"Bias init: {bias_init}")
    print(f"增强倍数: {num_augmented}x, 平移范围: ±{max_shift}, 噪声std: {noise_std}")

    x_all, y_all = load_dataset(data_dir, n_classes, is_tanh=is_tanh)
    print(f"原始数据集大小: {x_all.shape[1]}")
    print(f"K-Fold: {k_folds}")

    fold_accuracies = run_kfold_cross_validation(
        x_all=x_all,
        y_all=y_all,
        n_classes=n_classes,
        k_folds=k_folds,
        epochs=epochs,
        lr=lr,
        lambda_=lambda_,
        batch_size=batch_size,
        patience=patience,
        min_delta=min_delta,
        num_augmented=num_augmented,
        max_shift=max_shift,
        noise_std=noise_std,
        seed=seed,
        is_tanh=is_tanh,
        dropout_rate=dropout_rate,
        bias_init=bias_init,
        momentum=momentum
    )

    mean_acc = float(np.mean(fold_accuracies))
    std_acc = float(np.std(fold_accuracies))

    print("\n" + "=" * 80)
    print("5-Fold 训练完成")
    print(f"各 Fold 验证准确率: {[f'{acc * 100:.2f}%' for acc in fold_accuracies]}")
    print(f"平均验证准确率: {mean_acc * 100:.2f}% ± {std_acc * 100:.2f}%")
    print("=" * 80)


if __name__ == "__main__":
    main()
