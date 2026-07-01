import matplotlib.pyplot as plt
from typing import Optional


def plot_loss(losses: list[float], title: str = "Training Loss",
              save_path: Optional[str] = None):
    """
    绘制训练 loss 曲线
    losses:    net.train() 返回的 loss 列表
    title:     图标题
    save_path: 若指定则保存图片，否则弹窗显示
    """
    plt.figure(figsize=(8, 5))
    plt.plot(losses, linewidth=1.2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"图片已保存: {save_path}")
    else:
        plt.show()
    plt.close()
