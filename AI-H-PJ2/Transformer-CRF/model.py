"""
Transformer-CRF/model.py — 神经网络 + CRF 混合模型。

包含：
  - CRF:               条件随机场层（手写实现）
  - PositionalEncoding: 正弦位置编码（来自 "Attention Is All You Need"）
  - TransformerCRF:     Embedding → PositionalEncoding → TransformerEncoder → Linear → CRF
  - BertCRF:            BERT → Dropout → Linear → CRF

设计思路：
  神经网络（Transformer / BERT）负责学习每个 token 所在上下文的特征表示，
  输出称为 "发射得分"（emissions）。CRF 层接收发射得分，通过学习标签间的转移
  约束来进行全局最优序列解码，避免独立预测导致的非法标签序列（如 I-ORG 紧跟 B-PER）。

模型总览：
  ┌─────────────┐    ┌──────────────┐    ┌──────────┐    ┌─────┐
  │ Embedding   │ →  │ Transformer  │ →  │  Linear  │ →  │ CRF │ → loss / decode
  │ (或 BERT)   │    │  / BERT      │    │ (emissions)│   │     │
  └─────────────┘    └──────────────┘    └──────────┘    └─────┘
"""

import torch
import torch.nn as nn
import math
from typing import List

# 仅在 USE_BERT=1 时需要 transformers。
# 使用显式 import 检查，避免在 USE_BERT=0 时因未安装 transformers 而崩溃。
try:
    from transformers import AutoModel
except ImportError:
    AutoModel = None


class CRF(nn.Module):
    """
    线性链条件随机场（Linear-chain CRF）的 PyTorch 实现。

    给定神经网络的发射得分矩阵 E ∈ R^{B×T×N}（B=batch, T=seq_len, N=num_tags），
    CRF 学习转移得分矩阵 T ∈ R^{N×N}，计算全局序列概率：

        P(Y|X) = exp(score(X, Y)) / Z(X)

        其中 score(X, Y) = Σ_t ( T[y_{t-1}, y_t] + E[t, y_t] )
             Z(X) = Σ_{Y'} exp(score(X, Y'))  （所有可能路径得分之和）

    训练目标：最小化负对数似然 loss = -log P(Y|X)
    推理：Viterbi 解码求 argmax_Y P(Y|X)

    Attributes:
        num_tags:          标签数量 N
        transitions:       转移得分矩阵，(N, N)，transitions[i][j] = i→j 的得分
        start_transitions: 起始得分，(N,)，句首为标签 j 额外加分
        end_transitions:   结束得分，(N,)，句尾为标签 j 额外加分

    Note:
        start_transitions 和 end_transitions 不是概率，是未归一化得分。
        它们与 transitions 一起在训练中学习，编码了"什么标签适合在句首/句尾出现"的先验。
    """

    def __init__(self, num_tags: int):
        """
        Args:
            num_tags: 标签数量 N（含 'O'）
        """
        super().__init__()
        self.num_tags = num_tags

        self.transitions = nn.Parameter(torch.empty(num_tags, num_tags))
        self.start_transitions = nn.Parameter(torch.empty(num_tags))
        self.end_transitions = nn.Parameter(torch.empty(num_tags))

        # 用均匀分布初始化（范围 [-0.1, 0.1]），避免初始梯度为零
        nn.init.uniform_(self.transitions, -0.1, 0.1)
        nn.init.uniform_(self.start_transitions, -0.1, 0.1)
        nn.init.uniform_(self.end_transitions, -0.1, 0.1)

    def _log_partition(
        self,
        emissions: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        用 Forward 算法在 log 域计算归一化因子 log Z(X)。

        Z(X) = Σ_{Y} exp( Σ_t (T[y_{t-1}, y_t] + E[t, y_t]) )

        直接枚举所有 N^T 条路径不可行（指数复杂度），用动态规划在 O(T·N²) 内完成。

        递推公式（log 域，logsumexp 防止数值溢出）：
            α_t(j)    = E_t(j) + logsumexp_i( α_{t-1}(i) + T(i, j) )
            log Z(X)  = logsumexp_j( α_T(j) + F(j) )

        其中：
            α_t(j)  = log( 所有到 t 时刻状态为 j 的路径的未归一化概率之和 )
            S(j)    = start_transitions[j]
            F(j)    = end_transitions[j]
            T(i,j)  = transitions[i][j]
            E_t(j)  = emissions[t][j]

        Args:
            emissions: 发射得分，(batch, seq_len, num_tags)
                       E[b, t, j] = 第 b 条序列第 t 个位置标签为 j 的得分
            mask:      padding 掩码，(batch, seq_len)，True 表示有效 token

        Returns:
            log_z: (batch,) 每条序列的对数归一化因子
        """
        batch_size, seq_len, num_tags = emissions.shape

        alpha = self.start_transitions + emissions[:, 0, :]

        for t in range(1, seq_len):
            emit_t = emissions[:, t, :].unsqueeze(1)

            scores = alpha.unsqueeze(2) + self.transitions + emit_t

            new_alpha = torch.logsumexp(scores, dim=1)

            # mask 处理：padding 位置保持原 alpha 不变
            # 因为 padding 位置没有真正的 token，不应参与得分累计
            mask_t = mask[:, t].unsqueeze(1)
            alpha = torch.where(mask_t, new_alpha, alpha)

        alpha = alpha + self.end_transitions

        return torch.logsumexp(alpha, dim=1)

    def _score_sentence(
        self,
        emissions: torch.Tensor,
        tags: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        计算给定真实标签序列的未归一化对数得分 score(X, Y)。

        score(X, Y) = S(y₁) + Σ_{t=1}^{T} E_t(y_t) + Σ_{t=2}^{T} T(y_{t-1}, y_t) + F(y_T)

        Args:
            emissions: 发射得分 (batch, seq_len, num_tags)
            tags:      真实标签索引 (batch, seq_len)
            mask:      padding 掩码 (batch, seq_len)，True=有效

        Returns:
            score: (batch,) 每条序列的真实路径得分
        """
        batch_size, seq_len = tags.shape

        score = self.start_transitions[tags[:, 0]]
        score = score + emissions[:, 0, :].gather(
            1, tags[:, 0].unsqueeze(1)
        ).squeeze(1)

        for t in range(1, seq_len):
            trans_score = self.transitions[tags[:, t-1], tags[:, t]]
            emit_score = emissions[:, t, :].gather(
                1, tags[:, t].unsqueeze(1)
            ).squeeze(1)

            # padding 位置不计入得分（mask_t 为 0 时加 0）
            mask_t = mask[:, t].float()
            score = score + (trans_score + emit_score) * mask_t

        # 找到每条序列最后一个有效 token 的标签
        seq_ends = mask.long().sum(dim=1) - 1
        last_tags = tags[torch.arange(batch_size), seq_ends]
        score = score + self.end_transitions[last_tags]

        return score

    def forward(
        self,
        emissions: torch.Tensor,
        tags: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        计算 batch 平均负对数似然损失。

            loss = (1/B) · Σ_b [ log Z(X_b) - score(X_b, Y_b) ]

        最小化 loss 等价于最大化条件概率 P(Y|X) 的对数似然。

        Args:
            emissions: 发射得分矩阵 (batch, seq_len, num_tags)
            tags:      真实标签序列  (batch, seq_len)，值为 tag_id
            mask:      padding 掩码 (batch, seq_len)，True=有效位置

        Returns:
            loss: 标量，batch 平均负对数似然
        """
        log_z = self._log_partition(emissions, mask)
        gold_score = self._score_sentence(emissions, tags, mask)
        nll = log_z - gold_score
        return nll.mean()

    def decode(
        self,
        emissions: torch.Tensor,
        mask: torch.Tensor,
    ) -> List[List[int]]:
        """
        用 Viterbi 算法找到每条序列的最优标签路径。

        Viterbi 递推（与 Forward 结构相同，只是 logsumexp 换成 max）：
            回溯：  y* = argmax_j [ δ_T(j) + F(j) ]

        Args:
            emissions: 发射得分 (batch, seq_len, num_tags)
            mask:      padding 掩码 (batch, seq_len)，True=有效位置

        Returns:
            List[List[int]]: 每条序列的预测 tag_id 列表（已去除 padding 部分）
        """
        batch_size, seq_len, num_tags = emissions.shape

        viterbi = self.start_transitions + emissions[:, 0, :]

        # backpointers[t] 记录 t+1 时刻每个状态的最优前驱，(batch, num_tags)
        backpointers = []

        for t in range(1, seq_len):
            emit_t = emissions[:, t, :]

            scores = viterbi.unsqueeze(2) + self.transitions

            best_scores, best_prev = scores.max(dim=1)

            new_viterbi = best_scores + emit_t

            # padding 位置保持旧值不变
            mask_t = mask[:, t].unsqueeze(1)
            viterbi = torch.where(mask_t, new_viterbi, viterbi)

            backpointers.append(best_prev)

        viterbi = viterbi + self.end_transitions

        seq_lens = mask.long().sum(dim=1)
        results = []

        for b in range(batch_size):
            seq_len_b = seq_lens[b].item()

            best_last = viterbi[b].argmax().item()
            path = [best_last]

            for t in range(seq_len_b - 2, -1, -1):
                best_last = backpointers[t][b][best_last].item()
                path.append(best_last)

            path.reverse()
            results.append(path)

        return results


class PositionalEncoding(nn.Module):
    """
    正弦/余弦位置编码（来自 Transformer 原论文 "Attention Is All You Need"）。

    因为 Transformer 自注意力机制本身对位置不敏感（无论输入顺序如何，
    attention 权重计算相同），需要在输入端注入位置信息。

    编码公式：
        PE(pos, 2i)   = sin(pos / 10000^{2i / d_model})
        PE(pos, 2i+1) = cos(pos / 10000^{2i / d_model})

    其中 pos 是位置索引（0, 1, 2, ..., max_len-1），i 是维度索引。

    选择正弦/余弦函数的理由：
        - 值域在 [-1, 1] 之间，与 embedding 尺度兼容
        - PE_{pos+k} 可以表示为 PE_{pos} 的线性函数（相对位置），
          有助于模型学习相对位置关系

    Attributes:
        dropout: Dropout 层
        pe:      预计算的位置编码矩阵，注册为 buffer（不参与梯度更新），
                 形状 (1, max_len, d_model)，第一维为 1 用于 batch 广播
    """

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        """
        Args:
            d_model: 模型隐层维度（需与 embedding 维度一致）
            max_len: 支持的最大序列长度（超过此长度需外推）
            dropout: 位置编码后的 dropout 概率
        """
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() *
            (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)   # 存入 buffer：随模型保存但不参与梯度更新

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        将位置编码加到输入上。

        Args:
            x: (batch, seq_len, d_model)，token embedding

        Returns:
            (batch, seq_len, d_model)，加上位置编码并经 dropout 的输出
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class TransformerCRF(nn.Module):
    """
    基于自建 Transformer 编码器 + CRF 的 NER 模型。

    架构：
        Embedding  → PositionalEncoding → TransformerEncoder → Linear → CRF
        (vocab→d)      (d)                   (d→d)             (d→N)    (N)

    TransformerEncoder 使用 PyTorch 内置实现（nn.TransformerEncoder），
    CRF 层使用上方手写实现（CRF 类）。

    Attributes:
        pad_id:       padding token 的索引
        d_model:      隐层维度
        embedding:    词嵌入层
        pos_encoding: 位置编码模块
        transformer:  Transformer 编码器
        linear:       线性投影（d_model → num_tags）
        crf:          CRF 解码层
    """

    def __init__(
        self,
        vocab_size: int,
        num_tags: int,
        d_model: int = 128,
        nhead: int = 8,                # 多头注意力头数（必须能整除 d_model）
        num_layers: int = 2,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        pad_id: int = 0,
    ):
        """
        Args:
            vocab_size:      词表大小 V
            num_tags:        标签数量 N
            d_model:         embedding 维度和 Transformer 隐层维度（默认 128）
            nhead:           多头注意力头数，d_model 必须能被 nhead 整除
            num_layers:      Transformer 编码器堆叠层数
            dim_feedforward: Position-wise FFN 的隐层维度（通常 2~4 倍 d_model）
            dropout:         Dropout 丢弃概率
            pad_id:          padding token 在词表中的索引
        """
        super().__init__()

        self.pad_id = pad_id
        self.d_model = d_model

        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)

        self.pos_encoding = PositionalEncoding(d_model, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )

        self.linear = nn.Linear(d_model, num_tags)

        self.crf = CRF(num_tags)

    def _get_emissions(
        self,
        word_ids: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        前向传播到 CRF 之前：得到发射得分矩阵。

        流程：
            word_ids → Embedding → +PositionalEncoding
                     → TransformerEncoder → Linear → emissions

        Args:
            word_ids: (batch, seq_len)，每个位置的 token 在词表中的索引
            mask:     (batch, seq_len)，True=有效位置，False=padding

        Returns:
            emissions: (batch, seq_len, num_tags)，
                       E[b, t, j] = token t 属于标签 j 的得分
        """
        # Transformer 的 src_key_padding_mask 语义：True 表示该位置是 padding
        # 与我们的 mask 语义正好相反，需要取反
        padding_mask = ~mask

        x = self.embedding(word_ids)
        x = self.pos_encoding(x)
        x = self.transformer(x, src_key_padding_mask=padding_mask)
        emissions = self.linear(x)
        return emissions

    def forward(
        self,
        word_ids: torch.Tensor,
        tag_ids: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        训练前向传播：计算 CRF 负对数似然损失。

        Args:
            word_ids: (batch, seq_len)，token 索引
            tag_ids:  (batch, seq_len)，真实标签索引
            mask:     (batch, seq_len)，True=有效位置

        Returns:
            loss: 标量，batch 平均负对数似然
        """
        emissions = self._get_emissions(word_ids, mask)
        loss = self.crf(emissions, tag_ids, mask)
        return loss

    def decode(
        self,
        word_ids: torch.Tensor,
        mask: torch.Tensor,
    ) -> List[List[int]]:
        """
        推理：Viterbi 解码最优标签序列。

        Args:
            word_ids: (batch, seq_len)，token 索引
            mask:     (batch, seq_len)，有效位置掩码

        Returns:
            List[List[int]]: 每条序列的预测 tag_id 列表（已去除 padding 部分）
        """
        emissions = self._get_emissions(word_ids, mask)
        return self.crf.decode(emissions, mask)


class BertCRF(nn.Module):
    """
    基于预训练 BERT 编码器 + CRF 的 NER 模型。

    架构：
        BERTEncoder → Dropout → Linear(emissions) → CRF

    与 TransformerCRF 的区别：
        - 用预训练 BERT 替代自建 Transformer + Embedding
        - BERT 自带的 Token Embedding + Position Encoding + 多层 Transformer
          已经在大规模语料上预训练好，微调时仅需在小规模 NER 数据上 fine-tune
        - forward / decode 接口与 TransformerCRF 保持一致，便于主流程用开关切换

    Attributes:
        bert:     预训练 BERT 模型
        dropout:  正则化 dropout
        linear:   线性投影（BERT hidden_size → num_tags）
        crf:      CRF 解码层
    """

    def __init__(
        self,
        bert_model_name: str,
        num_tags: int,
        dropout: float = 0.1,
    ):
        """
        Args:
            bert_model_name: HuggingFace BERT 模型名称
                             （如 'bert-base-chinese' / 'bert-base-cased'）
            num_tags:        标签数量 N
            dropout:         Dropout 概率
        """
        super().__init__()

        if AutoModel is None:
            raise ImportError(
                "未安装 transformers。请先执行: pip install transformers"
            )

        self.bert = AutoModel.from_pretrained(bert_model_name)
        hidden_size = self.bert.config.hidden_size

        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(hidden_size, num_tags)

        self.crf = CRF(num_tags)

    def _get_emissions(
        self,
        input_ids: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        计算 CRF 所需发射得分。

        Args:
            input_ids: (batch, seq_len)，BERT tokenizer 编码后的子词 id
            mask:      (batch, seq_len)，True=有效子词位置

        Returns:
            emissions: (batch, seq_len, num_tags)，
                       E[b, t, j] = 子词 t 属于标签 j 的未归一化得分
        """
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=mask.long(),
        )
        x = self.dropout(outputs.last_hidden_state)
        emissions = self.linear(x)
        return emissions

    def forward(
        self,
        input_ids: torch.Tensor,
        tag_ids: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        训练前向传播。

        Args:
            input_ids: (batch, seq_len)，BERT 子词 id
            tag_ids:   (batch, seq_len)，对齐后的标签 id（子词级别）
            mask:      (batch, seq_len)，有效位置掩码

        Returns:
            loss: 标量，batch 平均负对数似然
        """
        emissions = self._get_emissions(input_ids, mask)
        return self.crf(emissions, tag_ids, mask)

    def decode(
        self,
        input_ids: torch.Tensor,
        mask: torch.Tensor,
    ) -> List[List[int]]:
        """
        推理：Viterbi 解码最优标签序列。

        Args:
            input_ids: (batch, seq_len)，BERT 子词 id
            mask:      (batch, seq_len)，有效位置掩码

        Returns:
            List[List[int]]: 每条序列的预测 tag_id 列表
        """
        emissions = self._get_emissions(input_ids, mask)
        return self.crf.decode(emissions, mask)
