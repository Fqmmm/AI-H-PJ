"""
CRF.py — 基于 python-crfsuite 的条件随机场（CRF）NER 模型。

包含：
  - word2features: 手工设计特征函数，将 token 转换为特征字典
  - sent2features: 对整个句子提取特征
  - CRFModel:     封装 python-crfsuite 的训练与预测

底层原理：
  CRF 是对数线性模型，建模条件概率 P(Y|X)，其中：
    - X = 观测序列（句子中的 token）
    - Y = 标签序列（B-NAME, I-ORG 等 NER 标签）
  python-crfsuite 内部使用：
    - L-BFGS 优化对数似然目标函数（训练）
    - Forward 算法计算归一化因子 Z(X)
    - Viterbi 算法进行最优序列解码（推理）
"""

import os
import pycrfsuite
from typing import List, Dict

from util import TAG_CHN, TAG_ENG


def word2features(sent: List[str], i: int) -> Dict[str, str]:
    """
    对句子 sent 中第 i 个 token 提取特征字典。

    CRF 中每一个 (feature_name, feature_value) 键值对会与每个 tag 组合，
    生成一个二值特征函数 f_k(y_{t}, x, t)，表示"在位置 t 上，标签为 y_t
    且特征 X_t 满足 feature_name=feature_value"。

    特征设计：
      - Unigram：当前词及上下文窗口 [-2, +2] 的单 token
      - Bigram ：相邻 token 的组合
      - 字符级：词长、是否数字、是否全大写、是否首字母大写、前后缀
      - 位置  ：句首/句尾特殊标记

    Args:
        sent: 一个句子的 token 列表，如 ['张', '三', '来自', '北京']
        i:    当前 token 在句子中的索引（0-based）

    Returns:
        features: 特征名 → 特征值 的字典，如 {'U02': '北京', 'PREFIX1': '北', ...}
    """
    def get(offset: int) -> str:
        """获取相对当前位置 offset 处的 token，越界返回特殊标记。"""
        j = i + offset
        if j < 0:
            return '<BOS>'    # Begin Of Sentence
        if j >= len(sent):
            return '<EOS>'    # End Of Sentence
        return sent[j]

    # 当前词及上下文 ±2 窗口
    w_m2 = get(-2)
    w_m1 = get(-1)
    w_0  = get(0)
    w_p1 = get(1)
    w_p2 = get(2)

    # pycrfsuite 拿到这个字典后，会自动为每一个 (特征值, tag) 的组合生成一个二值特征函数
    features: Dict[str, str] = {
        # 单个 token
        'U00': w_m2,
        'U01': w_m1,
        'U02': w_0,
        'U03': w_p1,
        'U04': w_p2,

        # 相邻 token 对
        'U05': f'{w_m2}/{w_m1}',
        'U06': f'{w_m1}/{w_0}',
        'U07': f'{w_m1}/{w_p1}',
        'U08': f'{w_0}/{w_p1}',
        'U09': f'{w_p1}/{w_p2}',

        'WORD_LEN':  str(len(w_0)),
        'IS_DIGIT':  str(w_0.isdigit()),
        'IS_UPPER':  str(w_0.isupper()),  # 是否全大写（英文实体常见，如 NATO）
        'IS_TITLE':  str(w_0.istitle()),
        'PREFIX1':   w_0[:1],
        'PREFIX2':   w_0[:2],
        'SUFFIX1':   w_0[-1:],
        'SUFFIX2':   w_0[-2:],
    }

    if i == 0:
        features['_BOS_'] = '1'
    if i == len(sent) - 1:
        features['_EOS_'] = '1'

    return features


def sent2features(sent: List[str]) -> List[Dict[str, str]]:
    """
    对整个句子的每个 token 依次提取特征。

    Args:
        sent: 一个句子的 token 列表

    Returns:
        List[Dict[str, str]]: 每个位置的特征字典组成的列表，长度与 sent 相同
    """
    return [word2features(sent, i) for i in range(len(sent))]


class CRFModel:
    """
    封装 python-crfsuite 的训练与预测。

    python-crfsuite 是 crfsuite 的 Python 绑定，底层使用：
      - L-BFGS:   拟牛顿法优化算法，通过最小化负对数似然来学习特征权重
      - Forward:  前向算法，在 log 域计算归一化因子 Z(X) = Σ_Y exp(score(X, Y))
      - Viterbi:  动态规划算法，求 P(Y|X) 最大时对应的 Y 序列

    Attributes:
        mode:   语言模式，'Chinese' 或 'English'
        tags:   该模式对应的标签列表
        tagger: pycrfsuite.Tagger 实例（训练后可用）
    """

    def __init__(self, mode: str):
        """
        初始化 CRF 模型。

        Args:
            mode: 语言模式，'Chinese' 使用 BMES 标签体系，
                  'English' 使用 BIO 标签体系
        """
        if mode == 'Chinese':
            self.tags = TAG_CHN
        elif mode == 'English':
            self.tags = TAG_ENG
        else:
            raise ValueError(f"Unknown mode: {mode!r}，仅支持 'Chinese' 或 'English'")

        self.mode = mode
        self.tagger: pycrfsuite.Tagger = None

    def fit(
        self,
        sentences:  List[List[str]],
        tag_seqs:   List[List[str]],
        model_path: str  = 'crf_model.crfsuite',
        c1:         float = 0.05,
        c2:         float = 0.05,
        max_iter:   int   = 200,
    ) -> None:
        """
        训练 CRF 模型并保存到 model_path。

        使用 L-BFGS 优化器，通过最小化负对数似然来学习特征权重。
        目标函数：
            L(w) = - Σ_n log P(Y_n | X_n) + c1·||w||₁ + c2·||w||₂²

        其中 P(Y|X) = exp( Σ_k w_k · f_k(Y, X) ) / Z(X)

        Args:
            sentences:  训练句子列表，每句是 token 列表
            tag_seqs:   对应的标签序列列表，与 sentences 等长
            model_path: 模型保存路径（.crfsuite 格式）
            c1:         L1 正则化系数，越大则特征越稀疏（不重要的特征权重被置零）
            c2:         L2 正则化系数，越大则参数幅度越小（防止过拟合）
            max_iter:   L-BFGS 最大迭代次数
        """
        trainer = pycrfsuite.Trainer(verbose=True)

        for sentence, tags in zip(sentences, tag_seqs):
            trainer.append(sent2features(sentence), tags)

        trainer.set_params({
            'c1': c1,              # L1 正则化 → 特征选择
            'c2': c2,              # L2 正则化 → 权重平滑
            'max_iterations': max_iter,

            # 允许训练集中未出现过的 tag 转移，避免测试时遇到未知转移报错
            'feature.possible_transitions': True,
            'feature.possible_states': True,
        })

        os.makedirs(os.path.dirname(model_path) if os.path.dirname(
            model_path) else '.', exist_ok=True)

        trainer.train(model_path)
        print(f"  模型已保存至: {model_path}")

        self.tagger = pycrfsuite.Tagger()
        self.tagger.open(model_path)

    def predict_one(self, sent: List[str]) -> List[str]:
        """
        对单条句子预测标签序列（内部使用 Viterbi 解码）。

        Args:
            sent: 一个句子的 token 列表

        Returns:
            List[str]: 预测的标签序列，长度与 sent 相同
        """
        if self.tagger is None:
            raise RuntimeError("请先调用 fit() 训练模型。")
        return self.tagger.tag(sent2features(sent))

    def predict(self, sentences: List[List[str]]) -> List[List[str]]:
        """
        对多条句子批量预测标签序列。

        Args:
            sentences: 句子列表，每句是 token 列表，
                       形状可理解为 [num_sentences, variable_length]

        Returns:
            List[List[str]]: 每条句子的预测标签序列
        """
        return [self.predict_one(sent) for sent in sentences]
