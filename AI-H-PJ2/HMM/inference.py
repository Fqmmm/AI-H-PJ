"""
HMM/inference.py — HMM 模型推理脚本。

加载已训练好的 HMM 模型，对输入文件进行 Viterbi 解码预测，
并在有真实标签时计算 micro avg F1-score。
适合面试或独立评测场景使用。
"""

import os
from sklearn.metrics import f1_score, classification_report

from util import load_dataset, save_result, load_model


def main():
    """
    主函数：加载模型 → 加载输入 → 预测 → 评估 → 保存结果。

    所有参数在函数内集中定义，按需修改。
    """
    MODE        = 'Chinese'
    MODEL_PATH  = 'HMM/model/HMM_' + MODE + '_model.npz'
    INPUT_PATH  = 'NER/' + MODE + '/test.txt'
    OUTPUT_PATH = 'NER/result/HMM_' + MODE + '_test_result.txt'

    print(f"[1/3] 加载模型: {MODEL_PATH}")
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"模型文件不存在: {MODEL_PATH}")
    model = load_model(MODEL_PATH)

    print(f"[2/3] 加载输入文件: {INPUT_PATH}")
    sentences, true_tags = load_dataset(INPUT_PATH)
    print(f"      句子数: {len(sentences)}")

    print("[3/3] 推理中...")
    pred_tags = model.predict(sentences)

    has_labels = any(tag != 'O' for seq in true_tags for tag in seq)
    if has_labels:
        y_true = [tag for seq in true_tags for tag in seq]
        y_pred = [tag for seq in pred_tags  for tag in seq]
        print("\n── 评估结果 ──────────────────────────────")
        print(classification_report(y_true, y_pred, digits=4, zero_division=0))
        micro_f1 = f1_score(y_true, y_pred, average='micro', zero_division=0)
        print(f"[{MODE}]  micro avg F1-score: {micro_f1:.4f}")

    save_result(OUTPUT_PATH, sentences, pred_tags)
    print(f"\n结果已保存至: {OUTPUT_PATH}")


if __name__ == '__main__':
    main()
