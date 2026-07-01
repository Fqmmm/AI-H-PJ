"""
Transformer-CRF/main.py — Transformer/BERT+CRF NER 主程序。

包含完整的训练、验证、推理流程，支持两种编码器模式：
  - USE_BERT=0: 自建 TransformerEncoder + CRF（从零训练词嵌入）
  - USE_BERT=1: 预训练 BERT + CRF（微调 BERT 参数）

主要组件：
  - NERDataset:   PyTorch Dataset，处理数据加载和子词对齐
  - collate_fn:   批处理函数，变长序列 padding
  - train_epoch:  单个 epoch 的训练
  - predict_all:  批量 Viterbi 解码预测
  - evaluate:     计算 micro F1 指标
  - train:        完整训练循环（含学习率调度和最优模型保存）
  - main:         主入口（参数定义 + 流程编排）

所有参数集中定义，直接修改参数区运行，无需命令行参数。
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import f1_score, classification_report
from typing import List, Dict, Tuple, Optional

from util import load_dataset, build_vocab, save_result, save_model, TAG_CHN, TAG_ENG, PAD, UNK
from model import TransformerCRF, BertCRF
import numpy as np
import random


# 固定随机种子，保证实验可复现。
SEED = 2026
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True   # 使用确定性算法（可能稍慢但可复现）
torch.backends.cudnn.benchmark = False      # 关闭自动调优（保证一致性）


class NERDataset(Dataset):
    """
    NER 序列标注数据集。

    支持两种模式：
      - use_bert=False: 将 token 转为词表索引，标签不变
      - use_bert=True:  用 BERT tokenizer 将 token 转为子词（subword），
                        并对齐标签（同一原 token 的所有子词共享该 token 标签）。

    Attributes:
        data:     处理后的数据列表，每个元素为 (input_ids, tag_ids)
                  其中 input_ids 和 tag_ids 等长
        use_bert: 是否使用 BERT 编码
    """

    def __init__(
        self,
        sentences: List[List[str]],
        tag_seqs: List[List[str]],
        tag2id: Dict[str, int],
        use_bert: bool = False,
        word2id: Optional[Dict[str, int]] = None,
        tokenizer=None,
        max_len: int = 256,
    ):
        """
        Args:
            sentences: 所有训练/验证句子的 token 列表，如 [['张', '三'], ['北京']]
            tag_seqs:  每个句子对应的标签序列，如 [['B-NAME', 'E-NAME'], ['S-LOC']]
            tag2id:    标签→ID 映射字典，如 {'O': 0, 'B-NAME': 1, ...}
            use_bert:  是否使用 BERT 编码器（True=BERT 模式，False=词表模式）
            word2id:   词→索引映射（非 BERT 模式需要），UNK 对应的 id 用于替换未见词
            tokenizer: BERT 分词器实例（BERT 模式需要）
            max_len:   BERT 子词最大长度，超过则截断
        """
        self.data = []
        self.use_bert = use_bert

        for tokens, tags in zip(sentences, tag_seqs):
            if use_bert:
                # 按 token 列表编码（is_split_into_words=True 表示已经是分好词的），
                # 不加 [CLS]/[SEP] 特殊符号，保持 CRF 序列长度可控
                encoding = tokenizer(
                    tokens,
                    is_split_into_words=True,
                    add_special_tokens=False,    # 不添加 [CLS] 和 [SEP]
                    truncation=True,
                    max_length=max_len,
                    return_attention_mask=False,
                )
                input_ids = encoding["input_ids"]
                word_ids = encoding.word_ids()
                if not input_ids:
                    continue

                # 子词标签对齐：同一原词的所有子词共享该词的标签
                # 例如：'playing' → ['play', '##ing']，两个子词都标注 'B-ACT'
                aligned_tag_ids = []
                for wid in word_ids:
                    if wid is None or wid >= len(tags):
                        # 特殊情况（BERT 特殊 token 或越界）：标为 'O'
                        aligned_tag_ids.append(tag2id['O'])
                    else:
                        aligned_tag_ids.append(tag2id[tags[wid]])

                self.data.append((input_ids, aligned_tag_ids))
            else:
                word_ids = [word2id.get(t, word2id[UNK]) for t in tokens]
                tag_ids  = [tag2id[t] for t in tags]
                self.data.append((word_ids, tag_ids))

    def __len__(self) -> int:
        """返回数据集样本数（句子数）。"""
        return len(self.data)

    def __getitem__(self, idx: int) -> Tuple[List[int], List[int]]:
        """
        按索引获取单条数据。

        Args:
            idx: 样本索引

        Returns:
            (input_ids, tag_ids):
                input_ids: token 索引列表
                tag_ids:   标签索引列表（与 input_ids 等长）
        """
        return self.data[idx]


def collate_fn(batch, pad_word_id: int, pad_tag_id: int):
    """
    将变长序列 batch padding 到同一长度，返回 tensor 和布尔掩码。

    因为一个 batch 中句子长度各不相同，需要将所有句子 pad 到该 batch 中最长
    句子的长度，同时记录哪些位置是真实 token、哪些是 padding。

    Args:
        batch:        Dataset 返回的样本列表，每个样本为 (word_ids, tag_ids)
        pad_word_id: 用于填充词序列的 padding id
        pad_tag_id:  用于填充标签序列的 padding 标签 id（通常为 'O' 对应的 id）

    Returns:
        (words_tensor, tags_tensor, mask_tensor) 三元组：
            words_tensor: (batch, max_len)，dtype=long，输入序列（含 padding）
            tags_tensor:  (batch, max_len)，dtype=long，标签序列（含 padding）
            mask_tensor:  (batch, max_len)，dtype=bool，True=有效位置，False=padding
    """
    word_seqs, tag_seqs = zip(*batch)
    max_len = max(len(s) for s in word_seqs)

    words_padded, tags_padded, mask = [], [], []
    for ws, ts in zip(word_seqs, tag_seqs):
        pad = max_len - len(ws)
        words_padded.append(ws + [pad_word_id] * pad)
        tags_padded.append(ts  + [pad_tag_id] * pad)
        # mask：真实 token 为 True，padding 为 False
        mask.append([True] * len(ws) + [False] * pad)

    return (
        torch.tensor(words_padded, dtype=torch.long),
        torch.tensor(tags_padded,  dtype=torch.long),
        torch.tensor(mask,         dtype=torch.bool),
    )


def train_epoch(model: nn.Module, loader: DataLoader, optimizer, device) -> float:
    """
    遍历整个训练集一次，执行前向传播、反向传播和参数更新。

    Args:
        model:     模型（TransformerCRF 或 BertCRF）
        loader:    训练数据 DataLoader
        optimizer: PyTorch 优化器（如 Adam）
        device:    计算设备（'cpu' 或 'cuda'）

    Returns:
        avg_loss (float): 当前 epoch 的平均训练损失
    """
    model.train()
    total_loss = 0.0

    for word_ids, tag_ids, mask in loader:
        word_ids = word_ids.to(device)
        tag_ids  = tag_ids.to(device)
        mask     = mask.to(device)

        optimizer.zero_grad()

        loss = model(word_ids, tag_ids, mask)

        loss.backward()

        # 梯度裁剪：限制梯度范数上限，防止梯度爆炸
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)

        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)


def predict_all(
    model: nn.Module,
    sentences: List[List[str]],
    id2tag: Dict[int, str],
    device,
    use_bert: bool = False,
    word2id: Optional[Dict[str, int]] = None,
    tokenizer=None,
    max_len: int = 256,
    batch_size: int = 32,
) -> List[List[str]]:
    """
    对大量句子分 batch 进行 Viterbi 解码并返回标签序列。

    支持两种模式：
      - BERT 模式：先将 token 编码为子词，预测后在子词级别取每个原 token
        对应第一个子词的预测标签（或所有子词都一致时任意取）。
      - 词表模式：直接用词表索引 + Viterbi。

    Args:
        model:      已训练的模型（TransformerCRF 或 BertCRF）
        sentences:  待预测的句子列表，如 [['张', '三'], ['北京']]
        id2tag:     标签 id → 标签名 映射
        device:     计算设备
        use_bert:   是否 BERT 模式
        word2id:    词表映射（非 BERT 模式需要）
        tokenizer:  BERT 分词器（BERT 模式需要）
        max_len:    BERT 子词最大长度
        batch_size: 批量大小

    Returns:
        List[List[str]]: 每个句子的预测标签序列
    """
    model.eval()
    results = []

    with torch.no_grad():
        for i in range(0, len(sentences), batch_size):
            batch_sents = sentences[i: i + batch_size]

            if use_bert:
                encoded = []
                for sent in batch_sents:
                    enc = tokenizer(
                        sent,
                        is_split_into_words=True,
                        add_special_tokens=False,
                        truncation=True,
                        max_length=max_len,
                        return_attention_mask=False,
                    )
                    input_ids = enc["input_ids"]
                    word_ids  = enc.word_ids()             # 子词→原词映射
                    encoded.append((input_ids, word_ids, len(sent)))

                max_sub_len = max(len(x[0]) for x in encoded)
                pad_id = tokenizer.pad_token_id
                input_batch, mask_batch = [], []
                for input_ids, _, _ in encoded:
                    pad_len = max_sub_len - len(input_ids)
                    input_batch.append(input_ids + [pad_id] * pad_len)
                    mask_batch.append([True] * len(input_ids) + [False] * pad_len)

                input_tensor = torch.tensor(input_batch, dtype=torch.long).to(device)
                mask_tensor  = torch.tensor(mask_batch, dtype=torch.bool).to(device)

                pred_ids = model.decode(input_tensor, mask_tensor)

                # 子词标签 → 原 token 标签映射
                for pred_sub, (_, word_ids, orig_len) in zip(pred_ids, encoded):
                    token_tags = [None] * orig_len
                    for p, wid in zip(pred_sub, word_ids):
                        if wid is None or wid >= orig_len:
                            continue   # 跳过特殊 token 和越界
                        if token_tags[wid] is None:
                            # 取该原 token 第一个子词的预测标签
                            token_tags[wid] = id2tag[p]
                    # 未赋值的 token（罕见情况）标为 'O'
                    token_tags = [t if t is not None else 'O' for t in token_tags]
                    results.append(token_tags)
            else:
                max_len_batch = max(len(s) for s in batch_sents)
                word_batch, mask_batch = [], []
                for sent in batch_sents:
                    ids = [word2id.get(t, word2id[UNK]) for t in sent]
                    pad_len = max_len_batch - len(ids)
                    word_batch.append(ids + [word2id[PAD]] * pad_len)
                    mask_batch.append([True] * len(ids) + [False] * pad_len)

                word_tensor = torch.tensor(word_batch, dtype=torch.long).to(device)
                mask_tensor = torch.tensor(mask_batch, dtype=torch.bool).to(device)

                pred_ids = model.decode(word_tensor, mask_tensor)

                for pred, sent in zip(pred_ids, batch_sents):
                    results.append([id2tag[j] for j in pred[:len(sent)]])

    return results


def evaluate(true_seqs: list, pred_seqs: list, mode: str) -> float:
    """
    打印分类报告并返回 micro avg F1-score。

    Args:
        true_seqs: 真值标签序列的列表，如 [['B-NAME', 'E-NAME'], ['O']]
        pred_seqs: 预测标签序列的列表，形状同上
        mode:      语言模式，仅用于打印标识

    Returns:
        micro_f1 (float): micro-averaged F1
    """
    y_true = [t for seq in true_seqs for t in seq]
    y_pred = [t for seq in pred_seqs for t in seq]
    print(classification_report(y_true, y_pred, digits=4, zero_division=0))
    micro_f1 = f1_score(y_true, y_pred, average='micro', zero_division=0)
    print(f"[{mode}]  micro avg F1-score: {micro_f1:.4f}")
    return micro_f1


def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_sents: Optional[List[List[str]]],
    val_tags: Optional[List[List[str]]],
    id2tag: Dict[int, str],
    device,
    epochs: int,
    lr: float,
    model_path: str,
    config: Dict,
    use_bert: bool = False,
    word2id: Optional[Dict[str, int]] = None,
    tokenizer=None,
    max_len: int = 256,
    batch_size: int = 32,
) -> Tuple[float, Optional[List[List[str]]]]:
    """
    完整训练循环：训练多个 epoch、学习率调度、选择最优模型。

    训练策略：
        - 优化器：Adam（自适应学习率）
        - 学习率调度：StepLR，每 10 个 epoch 学习率减半
        - 模型选择：每个 epoch 在验证集上评估，保留 micro F1 最高的模型

    Args:
        model:        模型实例
        train_loader: 训练数据加载器
        val_sents:    验证集句子列表（None 则不验证）
        val_tags:     验证集标签列表（None 则不验证）
        id2tag:       标签 id → 标签名 映射
        device:       计算设备
        epochs:       总训练轮数
        lr:           初始学习率
        model_path:   最优模型保存路径
        config:       模型超参数配置（随模型一起保存）
        use_bert:     是否 BERT 模式
        word2id:      词表（非 BERT 模式）
        tokenizer:    BERT 分词器（BERT 模式）
        max_len:      BERT 子词最大长度
        batch_size:   预测时批量大小

    Returns:
        (best_f1, best_preds) 二元组：
            best_f1 (float):     最优验证集 micro F1
            best_preds:          最优模型在验证集上的预测结果（无验证集时为 None）
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # 学习率调度器：StepLR 每 step_size 个 epoch 将学习率乘以 gamma
    # 此处每 10 epoch 将 lr 变为原来的一半（0.5），帮助训练后期精细收敛
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=10, gamma=0.5
    )

    best_f1 = 0.0
    best_preds = None

    print(f"[4/4] 开始训练（epochs={epochs}）...")
    for epoch in range(1, epochs + 1):
        avg_loss = train_epoch(model, train_loader, optimizer, device)
        scheduler.step()
        print(f"  Epoch {epoch:3d}/{epochs}  loss={avg_loss:.4f}", end='')

        if val_sents is not None:
            pred_tags = predict_all(
                model=model,
                sentences=val_sents,
                id2tag=id2tag,
                device=device,
                use_bert=use_bert,
                word2id=word2id,
                tokenizer=tokenizer,
                max_len=max_len,
                batch_size=batch_size,
            )
            y_true = [t for seq in val_tags for t in seq]
            y_pred = [t for seq in pred_tags for t in seq]
            f1 = f1_score(y_true, y_pred, average='micro', zero_division=0)
            print(f"  val_F1={f1:.4f}", end='')

            if f1 > best_f1:
                best_f1 = f1
                best_preds = pred_tags
                save_model(model, config, model_path)
                print("  ← best", end='')
        print()

    return best_f1, best_preds


def main():
    """
    主函数：参数定义 + 流程编排。

    流程：
        1. 加载训练集（和验证集）
        2. 构建词表 / 加载 BERT tokenizer
        3. 初始化模型
        4. 训练（含学习率调度和最优模型选择）
        5. 保存最优模型和预测结果
    """
    MODE        = 'Chinese'
    USE_BERT    = 1            # 1=BERT+CRF，0=自建 Transformer+CRF
    TRAIN_PATH  = 'NER/' + MODE + '/train.txt'
    VAL_PATH    = 'NER/' + MODE + '/validation.txt'
    TEST_PATH   = None         # 面试时填写测试集路径，None 则使用 VAL_PATH
    OUTPUT_PATH = 'NER/result/Transformer_' + MODE + '_result.txt'
    MODEL_PATH  = 'Transformer-CRF/model/Transformer_' + MODE + '.pt'

    BERT_MODEL_EN = 'bert-base-cased'       # 英文 BERT（区分大小写）
    BERT_MODEL_ZH = 'bert-base-chinese'     # 中文 BERT

    MAX_LEN     = 256           # BERT 子词序列最大长度（超过则截断）

    D_MODEL         = 128
    NHEAD           = 8         # 多头注意力头数（必须能整除 D_MODEL）
    NUM_LAYERS      = 2
    DIM_FEEDFORWARD = 256       # FFN 中间层维度（通常 2~4 倍 D_MODEL）
    DROPOUT         = 0.1       # Dropout 丢弃概率

    BATCH_SIZE = 32
    EPOCHS     = 5
    LR         = 2e-5           # 学习率（BERT 微调建议 2e-5 ~ 5e-5）

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    tags = TAG_CHN if MODE == 'Chinese' else TAG_ENG
    tag2id = {t: i for i, t in enumerate(tags)}
    id2tag = {i: t for i, t in enumerate(tags)}
    num_tags = len(tags)

    print(f"[1/4] 加载训练集: {TRAIN_PATH}")
    train_sents, train_tags = load_dataset(TRAIN_PATH)
    print(f"      句子数: {len(train_sents)}")

    val_sents, val_tags = None, None
    if VAL_PATH:
        val_sents, val_tags = load_dataset(VAL_PATH)

    pad_tag_id = tag2id['O']   # padding 位置的标签填充为 'O'
    tokenizer = None
    word2id = None

    if USE_BERT == 1:
        try:
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "USE_BERT=1 需要 transformers 库。请先执行: pip install transformers"
            ) from exc

        bert_model_name = BERT_MODEL_ZH if MODE == 'Chinese' else BERT_MODEL_EN
        print(f"[2/4] 加载 BERT 分词器: {bert_model_name}")
        tokenizer = AutoTokenizer.from_pretrained(bert_model_name, use_fast=True)
        if tokenizer.pad_token_id is None:
            raise ValueError(
                "当前 BERT 分词器没有 pad_token_id，无法进行批量 padding。"
            )

        train_dataset = NERDataset(
            train_sents, train_tags, tag2id,
            use_bert=True, tokenizer=tokenizer, max_len=MAX_LEN,
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            collate_fn=lambda b: collate_fn(
                b, tokenizer.pad_token_id, pad_tag_id
            ),
        )

        print("[3/4] 初始化 BERT+CRF 模型...")
        model = BertCRF(
            bert_model_name=bert_model_name,
            num_tags=num_tags,
            dropout=DROPOUT,
        ).to(device)
    else:
        print("[2/4] 构建词表（仅训练集）...")
        word2id = build_vocab(train_sents)
        vocab_size = len(word2id)
        print(f"      词表大小: {vocab_size}")

        train_dataset = NERDataset(
            train_sents, train_tags, tag2id,
            use_bert=False, word2id=word2id,
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            collate_fn=lambda b: collate_fn(
                b, word2id[PAD], pad_tag_id
            ),
        )

        print("[3/4] 初始化 Transformer+CRF 模型...")
        model = TransformerCRF(
            vocab_size=vocab_size,
            num_tags=num_tags,
            d_model=D_MODEL,
            nhead=NHEAD,
            num_layers=NUM_LAYERS,
            dim_feedforward=DIM_FEEDFORWARD,
            dropout=DROPOUT,
            pad_id=word2id[PAD],
        ).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"      可训练参数量: {total_params:,}")

    config = {
        'mode': MODE,
        'use_bert': USE_BERT,
        'num_tags': num_tags,
        'tags': tags,
        'max_len': MAX_LEN,
        'batch_size': BATCH_SIZE,
    }
    if USE_BERT == 1:
        config['bert_model_name'] = bert_model_name
        config['dropout'] = DROPOUT
    else:
        config['vocab_size'] = vocab_size
        config['d_model'] = D_MODEL
        config['nhead'] = NHEAD
        config['num_layers'] = NUM_LAYERS
        config['dim_feedforward'] = DIM_FEEDFORWARD
        config['dropout'] = DROPOUT
        config['pad_id'] = word2id[PAD]
        config['word2id'] = word2id

    best_f1, best_preds = train(
        model=model,
        train_loader=train_loader,
        val_sents=val_sents,
        val_tags=val_tags,
        id2tag=id2tag,
        device=device,
        epochs=EPOCHS,
        lr=LR,
        model_path=MODEL_PATH,
        config=config,
        use_bert=(USE_BERT == 1),
        word2id=word2id,
        tokenizer=tokenizer,
        max_len=MAX_LEN,
        batch_size=BATCH_SIZE,
    )

    if best_preds is not None:
        print(f"\n── 最优验证集结果（F1={best_f1:.4f}）──────────────")
        evaluate(val_tags, best_preds, MODE)

    target_sents = val_sents if val_sents is not None else []
    target_preds = best_preds if best_preds is not None else []
    save_result(OUTPUT_PATH, target_sents, target_preds)
    print(f"\n结果已保存至: {OUTPUT_PATH}")


if __name__ == '__main__':
    main()
