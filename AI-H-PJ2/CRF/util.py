"""
CRF/util.py — CRF 项目的工具模块。

提供：
  - 标签集定义（TAG_CHN / TAG_ENG）
  - CoNLL 格式数据加载（load_dataset）
  - 预测结果保存（save_result）
"""

from typing import List, Tuple


# 中文 NER 使用 BMES 标注体系：
#   B (Begin) — 实体开头    M (Middle) — 实体中间
#   E (End)   — 实体结尾    S (Single) — 单独成实体
TAG_CHN = [
    'O',                                          # 非实体
    'B-NAME', 'M-NAME', 'E-NAME', 'S-NAME',       # 姓名
    'B-CONT', 'M-CONT', 'E-CONT', 'S-CONT',       # 国籍
    'B-EDU',  'M-EDU',  'E-EDU',  'S-EDU',        # 学历
    'B-TITLE','M-TITLE','E-TITLE','S-TITLE',       # 职称
    'B-ORG',  'M-ORG',  'E-ORG',  'S-ORG',        # 组织/机构
    'B-RACE', 'M-RACE', 'E-RACE', 'S-RACE',       # 民族/种族
    'B-PRO',  'M-PRO',  'E-PRO',  'S-PRO',        # 专业
    'B-LOC',  'M-LOC',  'E-LOC',  'S-LOC',        # 地点
]

# 英文 NER 使用 BIO 标注体系：
#   B (Begin) — 实体开头    I (Inside) — 实体内部（或结尾）
#   单 token 实体也用 B- 开头
TAG_ENG = [
    'O',                              # 非实体
    'B-PER', 'I-PER',                 # 人名 Person
    'B-ORG', 'I-ORG',                 # 组织 Organization
    'B-LOC', 'I-LOC',                 # 地点 Location
    'B-MISC','I-MISC',                # 其他 Miscellaneous
]


def load_dataset(filepath: str) -> Tuple[List[List[str]], List[List[str]]]:
    """
    读取 CoNLL 格式的 NER 标注文件。

    文件格式：
        每行：token<空格>tag
        空行：句子分隔符

    示例：
        张 B-NAME
        三 E-NAME
        （空行）
        来 O

    Args:
        filepath: 文件路径

    Returns:
        二元组 (sentences, tag_seqs):
            sentences: List[List[str]] — 每个句子是 token 列表，外层是句子列表
            tag_seqs:  List[List[str]] — 每个句子是对应的标签列表
    """
    sentences: List[List[str]] = []
    tag_seqs:  List[List[str]] = []

    cur_tokens: List[str] = []
    cur_tags:   List[str] = []

    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.rstrip('\n')
            if line.strip() == '':
                if cur_tokens:
                    sentences.append(cur_tokens)
                    tag_seqs.append(cur_tags)
                    cur_tokens = []
                    cur_tags   = []
            else:
                parts = line.split()
                if len(parts) >= 2:
                    cur_tokens.append(parts[0])
                    cur_tags.append(parts[1])
                elif len(parts) == 1:
                    # 只有一列（仅 token，无标签），用于测试集
                    cur_tokens.append(parts[0])
                    cur_tags.append('O')   # 占位标签

    # 文件末尾没有空行时，flush 缓冲区中剩余的最后一句
    if cur_tokens:
        sentences.append(cur_tokens)
        tag_seqs.append(cur_tags)

    return sentences, tag_seqs


def save_result(
    filepath:      str,
    sentences:     List[List[str]],
    pred_tag_seqs: List[List[str]],
) -> None:
    """
    将预测结果保存为与评测脚本兼容的 CoNLL 格式。

    格式：
        token<空格>pred_tag
        token<空格>pred_tag
        （空行）
        token<空格>pred_tag
        ...

    Args:
        filepath:      输出文件路径
        sentences:     原始句子（token 列表的列表）
        pred_tag_seqs: 预测的标签序列（与 sentences 等长、等宽）
    """
    import os
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        for tokens, tags in zip(sentences, pred_tag_seqs):
            for token, tag in zip(tokens, tags):
                f.write(f"{token} {tag}\n")
            f.write("\n")
