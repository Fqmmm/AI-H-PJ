"""
count_O.py — 统计 NER 数据集中 'O' 标签占比的工具脚本。

'O' 标签表示非实体 token，统计其占比可用于评估数据集的实体密度。
"""

import os


def count_O(filepath: str) -> tuple[int, int]:
    """
    统计 CoNLL 格式文件中 'O' 标签的数量和总 token 数。

    Args:
        filepath: CoNLL 格式文件的路径，每行格式为 "token tag"，空行分隔句子。

    Returns:
        (o_count, total): 两个整数的元组。
            o_count — 'O' 标签的总数量
            total   — 所有标签的总数量
    """
    total = 0
    o_count = 0
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) >= 2:
                tag = parts[-1]
                total += 1
                if tag == 'O':
                    o_count += 1
    return o_count, total


base = os.path.dirname(os.path.abspath(__file__))

for lang in ['Chinese', 'English']:
    for split in ['train.txt', 'validation.txt']:
        path = os.path.join(base, 'NER', lang, split)
        o, total = count_O(path)
        print(f'{lang} {split[:-4]:>6s}: O={o:>6d}, Total={total:>6d}, O占比={o/total:.4f} ({o/total*100:.2f}%)')
