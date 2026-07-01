"""
HMM/util.py — HMM 项目的工具模块。

提供：
  - 标签集定义（TAG_CHN / TAG_ENG）
  - 特殊 token 常量（UNK = 未知词）
  - 数据加载（load_dataset / load_test）
  - 词表构建（build_vocab）
  - 结果保存（save_result）
  - 模型保存/加载（save_model / load_model）
"""

import os
import numpy as np
from typing import List, Tuple, Dict


# 中文：BMES 体系
#   B — Begin（实体开头）, M — Middle（实体中间）
#   E — End（实体结尾）,   S — Single（单独实体）
TAG_CHN = [
    'O',
    'B-NAME', 'M-NAME', 'E-NAME', 'S-NAME',       # 姓名
    'B-CONT', 'M-CONT', 'E-CONT', 'S-CONT',       # 国籍
    'B-EDU',  'M-EDU',  'E-EDU',  'S-EDU',        # 学历
    'B-TITLE','M-TITLE','E-TITLE','S-TITLE',       # 职称
    'B-ORG',  'M-ORG',  'E-ORG',  'S-ORG',        # 组织
    'B-RACE', 'M-RACE', 'E-RACE', 'S-RACE',       # 民族
    'B-PRO',  'M-PRO',  'E-PRO',  'S-PRO',        # 专业
    'B-LOC',  'M-LOC',  'E-LOC',  'S-LOC',        # 地点
]

# 英文：BIO 体系
#   B — Begin（实体开头）, I — Inside（实体内部或结尾）
TAG_ENG = [
    'O',
    'B-PER', 'I-PER',        # 人名 Person
    'B-ORG', 'I-ORG',        # 组织 Organization
    'B-LOC', 'I-LOC',        # 地点 Location
    'B-MISC','I-MISC',       # 其他 Miscellaneous
]

# 特殊 token
UNK = '<UNK>'   # 未知词，索引 0


def load_dataset(filepath: str) -> Tuple[List[List[str]], List[List[str]]]:
    """
    读取 CoNLL 格式的 NER 标注文件。

    文件格式：
        每行：token<空格>tag
        空行：句子分隔符

    Args:
        filepath: 文件路径

    Returns:
        (sentences, tag_seqs) 二元组：
            sentences: List[List[str]] — token 列表的列表，每个内层列表为一个句子
            tag_seqs:  List[List[str]] — 标签列表的列表，与 sentences 等长等宽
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
                    # 只有一列（仅 token，无标签），用于无标签测试集
                    cur_tokens.append(parts[0])
                    cur_tags.append('O')   # 占位，预测时忽略

    # 文件末尾没有空行时，flush 缓冲区中最后一句
    if cur_tokens:
        sentences.append(cur_tokens)
        tag_seqs.append(cur_tags)

    return sentences, tag_seqs


def load_test(filepath: str) -> Tuple[List[List[str]], List[List[str]]]:
    """
    读取测试文件（格式与训练集相同，但标签列可能是占位符）。

    返回值与 load_dataset 相同，tag 列仅用于保证格式一致，
    实际预测时不依赖此列的值。

    Args:
        filepath: 测试文件路径

    Returns:
        (sentences, tag_seqs)，见 load_dataset 文档
    """
    return load_dataset(filepath)


def build_vocab(sentences: List[List[str]]) -> Dict[str, int]:
    """
    仅从训练集句子构建 word2id 词典。

    Args:
        sentences: 训练句子列表，每个句子是 token 列表

    Returns:
        word2id: 词→索引 的映射字典，索引 0 固定预留给 <UNK>（未知词）
    """
    word2id: Dict[str, int] = {UNK: 0}
    for sent in sentences:
        for token in sent:
            if token not in word2id:
                word2id[token] = len(word2id)
    return word2id


def save_result(
    filepath: str,
    sentences: List[List[str]],
    pred_tag_seqs: List[List[str]],
) -> None:
    """
    将预测结果保存为与评测脚本兼容的 CoNLL 格式。

    输出格式：
        token<空格>pred_tag
        token<空格>pred_tag
        （空行）
        ...

    Args:
        filepath:      输出文件路径（自动创建父目录）
        sentences:     原始句子列表
        pred_tag_seqs: 预测标签序列，与 sentences 一一对应
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        for tokens, tags in zip(sentences, pred_tag_seqs):
            for token, tag in zip(tokens, tags):
                f.write(f"{token} {tag}\n")
            f.write("\n")


def save_model(model, filepath: str) -> None:
    """
    将 HMM 模型参数保存到 .npz 压缩 numpy 文件，词表另存为文本。

    保存内容：
        - mode:  语言模式（str）
        - tags:  标签列表
        - log_pi: 初始概率 (num_tags,)
        - log_A:  转移概率 (num_tags, num_tags)
        - log_B:  发射概率 (num_tags, vocab_size)
        - *_vocab.txt: 词表文本文件（每行 "word\\tindex"）

    Args:
        model:    HMM 模型实例（需已训练）
        filepath: 保存路径（.npz 格式），词表文件自动命名为 filepath_vocab.txt
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    np.savez_compressed(
        filepath,
        mode=np.array([model.mode], dtype=object),
        tags=np.array(model.tags, dtype=object),
        log_pi=model.log_pi,
        log_A=model.log_A,
        log_B=model.log_B,
    )
    vocab_path = filepath.replace('.npz', '_vocab.txt')
    with open(vocab_path, 'w', encoding='utf-8') as f:
        for word, idx in sorted(model.word2id.items(), key=lambda x: x[1]):
            f.write(f"{word}\t{idx}\n")


def load_model(filepath: str):
    """
    从 .npz 文件及其配套 _vocab.txt 加载 HMM 模型。

    Args:
        filepath: 模型文件路径（.npz 格式），需同级存在 _vocab.txt 词表文件

    Returns:
        HMM 模型实例，已恢复所有参数（log_pi, log_A, log_B, word2id 等）
    """
    from hmm import HMM

    data = np.load(filepath, allow_pickle=True)
    mode = str(data['mode'].item())

    model = HMM(mode)
    model.tags     = list(data['tags'])
    model.num_tags = len(model.tags)
    model.tag2id   = {t: i for i, t in enumerate(model.tags)}
    model.id2tag   = {i: t for i, t in enumerate(model.tags)}

    model.log_pi = data['log_pi']
    model.log_A  = data['log_A']
    model.log_B  = data['log_B']

    vocab_path = filepath.replace('.npz', '_vocab.txt')
    model.word2id = {}
    with open(vocab_path, 'r', encoding='utf-8') as f:
        for line in f:
            word, idx = line.strip().split('\t')
            model.word2id[word] = int(idx)

    model._unk_log_prob_vec = model.log_B[:, 0]
    return model
