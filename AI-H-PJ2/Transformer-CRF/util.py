"""
Transformer-CRF/util.py — Transformer-CRF 项目的工具模块。

提供：
  - 标签集定义（TAG_CHN / TAG_ENG）
  - 特殊 token 常量（PAD / UNK）
  - 数据加载（load_dataset）
  - 词表构建（build_vocab）
  - 结果保存（save_result）
  - 模型保存/加载（save_model / load_model）
"""

from typing import List, Tuple, Dict
import os


# 中文 NER 使用 BMES 标注体系：
#   B (Begin) — 实体开头
#   M (Middle) — 实体中间
#   E (End)   — 实体结尾
#   S (Single) — 单词成实体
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

# 英文 NER 使用 BIO 标注体系：
#   B (Begin) — 实体开头
#   I (Inside) — 实体内部（或结尾）
TAG_ENG = [
    'O',
    'B-PER', 'I-PER',        # 人名 Person
    'B-ORG', 'I-ORG',        # 组织 Organization
    'B-LOC', 'I-LOC',        # 地点 Location
    'B-MISC','I-MISC',       # 其他 Miscellaneous
]

# 特殊 token
PAD = '<PAD>'   # padding token，索引 0
UNK = '<UNK>'   # 未知词 token，索引 1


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
            sentences: List[List[str]] — token 列表的列表，内层为一个句子
            tag_seqs:  List[List[str]] — 对应标签序列的列表
    """
    sentences, tag_seqs = [], []
    cur_tokens, cur_tags = [], []

    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.rstrip('\n')
            if line.strip() == '':
                if cur_tokens:
                    sentences.append(cur_tokens)
                    tag_seqs.append(cur_tags)
                    cur_tokens, cur_tags = [], []
            else:
                parts = line.split()
                if len(parts) >= 2:
                    cur_tokens.append(parts[0])
                    cur_tags.append(parts[1])
                elif len(parts) == 1:
                    # 仅 token（无标签测试集）
                    cur_tokens.append(parts[0])
                    cur_tags.append('O')   # 占位

    # 文件末尾无空行时，flush 缓冲区
    if cur_tokens:
        sentences.append(cur_tokens)
        tag_seqs.append(cur_tags)

    return sentences, tag_seqs


def build_vocab(sentences: List[List[str]]) -> Dict[str, int]:
    """
    仅从训练集构建词表。

    索引分配规则：
        0 = <PAD>（padding token）
        1 = <UNK>（未知词）
        2+ = 按出现顺序分配

    Args:
        sentences: 训练句子列表，每个句子是 token 列表

    Returns:
        word2id: token → 索引 的映射字典
    """
    word2id: Dict[str, int] = {PAD: 0, UNK: 1}
    for sent in sentences:
        for token in sent:
            if token not in word2id:
                word2id[token] = len(word2id)
    return word2id


def save_result(
    filepath:      str,
    sentences:     List[List[str]],
    pred_tag_seqs: List[List[str]],
) -> None:
    """
    将预测结果保存为 CoNLL 格式。

    输出格式：
        token<空格>pred_tag
        token<空格>pred_tag
        （空行）
        ...

    Args:
        filepath:      输出文件路径（自动创建父目录）
        sentences:     原始句子（token 列表的列表）
        pred_tag_seqs: 预测的标签序列（与 sentences 等长）
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        for tokens, tags in zip(sentences, pred_tag_seqs):
            for token, tag in zip(tokens, tags):
                f.write(f"{token} {tag}\n")
            f.write("\n")


def save_model(model, config: Dict, filepath: str) -> None:
    """
    保存模型权重（.pt）和配置（_config.json）。

    配置 dict 包含重建模型所需的所有超参数（vocab_size, d_model, nhead 等），
    推理时通过 load_model 读回配置以重建相同结构的模型。

    Args:
        model:    训练好的 nn.Module 模型
        config:   模型超参数字典，如 {'num_tags': 29, 'use_bert': 0, ...}
        filepath: 权重保存路径（.pt 格式），配置文件自动命名为 filepath_config.json
    """
    import json
    import torch
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    torch.save(model.state_dict(), filepath)

    config_path = filepath.replace('.pt', '_config.json')
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, ensure_ascii=False, indent=2)


def load_model(filepath: str, device: str = 'cpu'):
    """
    从 .pt 权重文件和 _config.json 配置文件加载模型。

    根据 config 中的 use_bert 字段决定加载 BertCRF 还是 TransformerCRF。

    Args:
        filepath: 模型权重路径（.pt 格式），需同级存在 _config.json
        device:   加载到的设备，如 'cpu' 或 'cuda'

    Returns:
        (model, config, tag2id, id2tag, word2id, tokenizer) 六元组：
            model:    已加载权重并设置为 eval 模式的模型
            config:   模型配置字典
            tag2id:   标签 → 索引 映射
            id2tag:   索引 → 标签 映射
            word2id:  token → 索引 映射（BERT 模式下为 None）
            tokenizer: BERT 分词器（Transformer 模式下为 None）
    """
    import json
    import torch
    from model import TransformerCRF, BertCRF

    config_path = filepath.replace('.pt', '_config.json')
    with open(config_path, 'r', encoding='utf-8') as f:
        config = json.load(f)

    tags = config['tags']
    num_tags = config['num_tags']

    tag2id = {t: i for i, t in enumerate(tags)}
    id2tag = {i: t for i, t in enumerate(tags)}

    if config['use_bert'] == 1:
        from transformers import AutoTokenizer

        model = BertCRF(
            bert_model_name=config['bert_model_name'],
            num_tags=num_tags,
            dropout=config['dropout'],
        )
        tokenizer = AutoTokenizer.from_pretrained(
            config['bert_model_name'], use_fast=True
        )
        word2id = None   # BERT 模式不需要独立的词表
    else:
        model = TransformerCRF(
            vocab_size=config['vocab_size'],
            num_tags=num_tags,
            d_model=config['d_model'],
            nhead=config['nhead'],
            num_layers=config['num_layers'],
            dim_feedforward=config['dim_feedforward'],
            dropout=config['dropout'],
            pad_id=config['pad_id'],
        )
        tokenizer = None
        word2id = config['word2id']

    model.load_state_dict(torch.load(filepath, map_location=device))
    model.to(device)
    model.eval()

    return model, config, tag2id, id2tag, word2id, tokenizer
