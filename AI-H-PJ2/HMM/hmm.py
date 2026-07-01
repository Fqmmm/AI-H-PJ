"""
HMM/hmm.py — 用于命名实体识别的隐马尔可夫模型（Hidden Markov Model, HMM）。

数学原理：
  HMM 建模联合概率 P(X, Y) = P(Y) × P(X|Y)，其中：
    - Y = (y₁, y₂, ..., y_T) 是隐状态序列（NER 标签）
    - X = (x₁, x₂, ..., x_T) 是观测序列（token）

  两个基本假设：
    1. 齐次马尔可夫假设：P(y_t | y₁,...,y_{t-1}) = P(y_t | y_{t-1})
       → 当前状态只依赖前一个状态
    2. 观测独立假设：P(x_t | y₁,...,y_T, x₁,...,x_T) = P(x_t | y_t)
       → 当前观测只依赖当前状态

    - π  (初始概率): P(y₁)           — 句子第一个标签的概率分布
    - A  (转移概率): P(y_t | y_{t-1}) — 从前一个标签转移到当前标签的概率
    - B  (发射概率): P(x_t | y_t)     — 给定标签下生成 token 的概率

  参数估计：监督学习，直接从标注语料中统计频率后归一化。
  解码：Viterbi 算法在 log 域求解 argmax_Y P(Y|X)，避免数值下溢。
"""

from util import *
import numpy as np


class HMM:
    """
    命名实体识别隐马尔可夫模型。

    隐状态 = NER 标签（如 B-NAME, I-ORG 等）
    观测值 = token（字或词）

    Attributes:
        mode:     语言模式（'Chinese' 使用 BMES 标签，'English' 使用 BIO 标签）
        tags:     当前模式下的标签列表
        num_tags: 标签数量 N
        tag2id:   标签名 → 索引 的映射
        id2tag:   索引 → 标签名 的映射
        log_pi:   初始概率的 log 值，形状 (N,)
        log_A:    转移概率的 log 值，形状 (N, N)，log_A[i][j] = log P(y_t=j | y_{t-1}=i)
        log_B:    发射概率的 log 值，形状 (N, V)，log_B[j][k] = log P(x_t=k | y_t=j)
        word2id:  词汇 → 索引 的映射
    """

    def __init__(self, mode: str):
        """
        初始化 HMM 模型。

        Args:
            mode: 语言模式，'Chinese' 或 'English'。
                  Chinese 使用 BMES 标注（B/M/E/S 表示实体的 Begin/Middle/End/Single）
                  English 使用 BIO  标注（B/I 表示实体的 Begin/Inside）
        """
        if mode == 'Chinese':
            self.tags = TAG_CHN
        elif mode == 'English':
            self.tags = TAG_ENG
        else:
            raise RuntimeError("Unknown mode")

        self.mode = mode
        self.num_tags = len(self.tags)
        self.tag2id = {t: i for i, t in enumerate(self.tags)}
        self.id2tag = {i: t for i, t in enumerate(self.tags)}

        self.log_pi = None
        self.log_A  = None
        self.log_B  = None

        self.word2id = None

    def fit(
        self,
        sentences:  List[List[str]],
        tags_seq:   List[List[str]],
        word2id:    Dict[str, int],
        smoothing:  float = 1.0,
    ) -> None:
        """
        监督训练：统计频率并归一化得到模型参数。

        参数估计公式（MLE + Laplace 平滑）：
            π_i  = (count(y₁=i)       + α) / (总句子数 + α·N)
            A_ij = (count(y_{t-1}=i → y_t=j) + α) / (count(y_{t-1}=i) + α·N)
            B_jk = (count(y_t=j, x_t=k) + α) / (count(y_t=j) + α·V)

        Args:
            sentences: 训练句子列表，每个元素是 token 列表
            tags_seq:  对应标签列表，与 sentences 等长
            word2id:   由 util.build_vocab 构建的词表（仅训练集），索引 0 为 <UNK>
            smoothing: Laplace（加一）平滑系数 α，默认 1.0。
                       防止测试时遇到未知 token 导致 log(0) = -∞
        """
        self.word2id = word2id
        vocab_size = len(word2id)
        N = self.num_tags

        pi_count = np.zeros(N)
        A_count  = np.zeros((N, N))
        B_count  = np.zeros((N, vocab_size))

        for sentence, tags in zip(sentences, tags_seq):
            if len(sentence) == 0:
                continue

            first_tag_id = self.tag2id.get(tags[0], 0)   # 未知标签默认取 0（'O'）
            pi_count[first_tag_id] += 1

            for t, (token, tag) in enumerate(zip(sentence, tags)):
                tag_id   = self.tag2id.get(tag, 0)
                token_id = self.word2id.get(token, 0)
                B_count[tag_id][token_id] += 1

                if t < len(tags) - 1:
                    next_tag_id = self.tag2id.get(tags[t + 1], 0)
                    A_count[tag_id][next_tag_id] += 1

        pi_count = pi_count + smoothing
        pi = pi_count / pi_count.sum()
        self.log_pi = np.log(pi)

        A_count = A_count + smoothing
        A = A_count / A_count.sum(axis=1, keepdims=True)
        self.log_A = np.log(A)

        B_count = B_count + smoothing
        B = B_count / B_count.sum(axis=1, keepdims=True)
        self.log_B = np.log(B)

        # 缓存未知词的 log 发射概率（UNK 索引 = 0），形状 (N,)
        self._unk_log_prob_vec = self.log_B[:, 0]

    def _emit_log_prob(self, tag_id: int, word_id: int) -> float:
        """
        返回标签 tag_id 发射词 word_id 的 log 概率。

        Args:
            tag_id:  标签索引
            word_id: 词汇索引

        Returns:
            float: log P(x = word_id | y = tag_id)
        """
        return float(self.log_B[tag_id, word_id])

    def predict_one(self, sentence: List[str]) -> List[str]:
        """
        对单条句子做 Viterbi 解码，找出最优标签序列。

        Viterbi 算法（log 域）：
            最优 y_T = argmax_j [ δ_T(j) ]
            回溯：y_t = ψ_{t+1}(y_{t+1})

            其中 δ 是 Viterbi 得分矩阵，(T, N)
                  ψ 是回溯指针矩阵，(T, N)

        Args:
            sentence: 一个句子的 token 列表，长度 T

        Returns:
            List[str]: 预测的标签列表，长度 T
        """
        T = len(sentence)
        N = self.num_tags
        # 将 token 转为词表索引，未知词取 0（<UNK>）
        word_ids = [self.word2id.get(token, 0) for token in sentence]

        viterbi = np.full((T, N), -np.inf)
        backptr = np.zeros((T, N), dtype=int)

        viterbi[0] = self.log_pi + self.log_B[:, word_ids[0]]

        for t in range(1, T):
            emit_t = self.log_B[:, word_ids[t]]
            scores = viterbi[t - 1].reshape(-1, 1) + self.log_A
            best_prev = np.argmax(scores, axis=0)
            viterbi[t] = scores[best_prev, np.arange(N)] + emit_t
            backptr[t] = best_prev

        tags_ids = [0] * T
        tags_ids[T - 1] = int(np.argmax(viterbi[T - 1]))
        for t in range(T - 2, -1, -1):
            tags_ids[t] = backptr[t + 1][tags_ids[t + 1]]

        return [self.id2tag[i] for i in tags_ids]

    def predict(self, sentences: List[List[str]]) -> List[List[str]]:
        """
        对多条句子进行批量 Viterbi 解码。

        Args:
            sentences: token 列表的列表，外层是句子，如 [['张', '三'], ['北京']]

        Returns:
            List[List[str]]: 每个句子的预测标签序列
        """
        if self.log_pi is None or self.log_A is None or self.log_B is None:
            raise RuntimeError("请先调用 fit() 训练模型。")
        return [self.predict_one(sentence) for sentence in sentences]
