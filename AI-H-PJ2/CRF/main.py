"""
CRF/main.py — CRF 模型训练与评估主程序。

流程：
  1. 加载训练集
  2. 使用 CRFModel 训练并保存模型
  3. 加载验证集/测试集，进行预测
  4. 评估 micro avg F1-score 并保存结果

所有参数集中定义，按需修改，无需命令行参数。
"""

from sklearn.metrics import f1_score, classification_report

from util import load_dataset, save_result
from CRF  import CRFModel


def evaluate(
    true_tag_seqs: list,
    pred_tag_seqs: list,
    mode: str,
) -> float:
    """
    打印 scikit-learn 分类报告并返回 micro avg F1-score。

    参数：
        true_tag_seqs: 真实标签序列的列表，如 [['B-NAME', 'E-NAME', 'O'], ['O', 'O']]
        pred_tag_seqs: 预测标签序列的列表，形状同上
        mode:          语言模式，'Chinese' 或 'English'，仅用于打印标识

    返回：
        micro_f1 (float): micro-averaged F1-score
    """
    y_true = [tag for seq in true_tag_seqs for tag in seq]
    y_pred = [tag for seq in pred_tag_seqs for tag in seq]

    print(classification_report(y_true, y_pred, digits=4, zero_division=0))
    micro_f1 = f1_score(y_true, y_pred, average='micro', zero_division=0)
    print(f"[{mode}]  micro avg F1-score: {micro_f1:.4f}")
    return micro_f1


def main():
    """
    主函数：训练 → 预测 → 评估。
    """
    MODE        = 'English'
    TRAIN_PATH  = 'NER/' + MODE + '/train.txt'
    VAL_PATH    = 'NER/' + MODE + '/validation.txt'
    TEST_PATH   = None                              # 面试时填写测试集路径，None 则使用 VAL_PATH
    OUTPUT_PATH = 'NER/result/CRF_' + MODE + '_result.txt'
    MODEL_PATH  = 'CRF/model/CRF_' + MODE + '_model.crfsuite'

    # CRF 超参数
    C1       = 0.05     # L1 正则化系数（增大 → 特征更稀疏）
    C2       = 0.05     # L2 正则化系数（增大 → 参数更平滑，防止过拟合）
    MAX_ITER = 150      # L-BFGS 最大迭代次数

    print(f"[1/3] 加载训练集: {TRAIN_PATH}")
    train_sents, train_tags = load_dataset(TRAIN_PATH)
    print(f"      句子数: {len(train_sents)}")

    print(f"[2/3] 训练 CRF（mode={MODE}, c1={C1}, c2={C2}, max_iter={MAX_ITER}）...")
    model = CRFModel(mode=MODE)
    model.fit(
        train_sents, train_tags,
        model_path=MODEL_PATH,
        c1=C1, c2=C2,
        max_iter=MAX_ITER,
    )

    print("[3/3] 预测中...")
    target_path = TEST_PATH if TEST_PATH is not None else VAL_PATH
    do_eval = (TEST_PATH is None)   # 只有使用验证集时才计算 F1（测试集可能无标签）

    print(f"      目标文件: {target_path}")
    target_sents, target_tags = load_dataset(target_path)
    pred_tags = model.predict(target_sents)

    if do_eval:
        print("\n── 评估结果 ──────────────────────────────")
        evaluate(target_tags, pred_tags, MODE)

    save_result(OUTPUT_PATH, target_sents, pred_tags)
    print(f"\n预测结果已保存至: {OUTPUT_PATH}")


if __name__ == '__main__':
    main()
