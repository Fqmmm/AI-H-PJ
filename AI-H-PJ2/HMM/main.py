"""
HMM/main.py — HMM 模型训练与评估主程序。

流程：
  1. 加载训练集
  2. 构建词表（仅训练集）
  3. 训练 HMM（监督频率统计 → MLE + Laplace 平滑）
  4. 保存模型参数到 .npz
  5. 对验证集/测试集进行 Viterbi 解码
  6. 评估 micro avg F1-score 并保存结果

所有参数集中定义，按需修改，无需命令行参数。
"""

import sys
from sklearn.metrics import classification_report

from util import load_dataset, build_vocab, save_result, save_model
from hmm import HMM


def evaluate(
    true_tag_seqs: list,
    pred_tag_seqs: list,
    mode: str,
) -> float:
    """
    打印 scikit-learn 分类报告并返回 micro avg F1-score。

    Args:
        true_tag_seqs: 真值标签序列的列表
                       如 [['B-NAME', 'E-NAME', 'O'], ['O', 'B-LOC']]
        pred_tag_seqs: 预测标签序列的列表，形状同上
        mode:          语言模式，仅用于打印标识

    Returns:
        micro_f1 (float): micro-averaged F1-score（总体 token 级别准确率加权调和平均）
    """
    y_true = [tag for seq in true_tag_seqs for tag in seq]
    y_pred = [tag for seq in pred_tag_seqs for tag in seq]

    report = classification_report(
        y_true, y_pred,
        digits=4,
        zero_division=0,
    )
    print(report)

    from sklearn.metrics import f1_score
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
    TEST_PATH   = None                               # 测试集（面试时填写），None 则用 VAL_PATH
    OUTPUT_PATH = 'NER/result/HMM_' + MODE + '_result.txt'
    MODEL_PATH  = 'HMM/model/HMM_' + MODE + '_model.npz'
    SMOOTHING   = 1.0                                # Laplace 平滑系数 α

    if TEST_PATH is not None:
        target_path = TEST_PATH
        do_eval = False                              # 测试集通常无标签
        print(f"      目标: 测试集 {target_path}")
    elif VAL_PATH is not None:
        target_path = VAL_PATH
        do_eval = True                               # 验证集有标签
        print(f"      目标: 验证集 {target_path}")
    else:
        print("错误：请至少设置 VAL_PATH 或 TEST_PATH 之一。", file=sys.stderr)
        sys.exit(1)

    print(f"[1/4] 加载训练集: {TRAIN_PATH}")
    train_sents, train_tags = load_dataset(TRAIN_PATH)
    print(f"      句子数: {len(train_sents)}")

    print("[2/4] 构建词表 ...")
    word2id = build_vocab(train_sents)
    print(f"      词表大小: {len(word2id)}")

    print(f"[3/4] 训练 HMM（mode={MODE}, smoothing={SMOOTHING}）...")
    model = HMM(mode=MODE)
    model.fit(train_sents, train_tags, word2id, smoothing=SMOOTHING)

    save_model(model, MODEL_PATH)
    print(f"      训练完成，模型已保存至: {MODEL_PATH}")

    print("[4/4] 预测 ...")
    target_sents, target_tags = load_dataset(target_path)
    pred_tags = model.predict(target_sents)

    if do_eval:
        print("\n── 评估结果 ──────────────────────────────")
        evaluate(target_tags, pred_tags, mode=MODE)

    save_result(OUTPUT_PATH, target_sents, pred_tags)
    print(f"\n预测结果已保存至: {OUTPUT_PATH}")


if __name__ == '__main__':
    main()
