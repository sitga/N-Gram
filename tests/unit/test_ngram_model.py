#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
核心模型模块单元测试
"""

import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from config import (
    ModelConfig,
    GenerationConfig,
    SmoothingMethod,
    SamplingStrategy
)
from ngram_model import (
    NGramModel,
    EmptyCorpusError,
    UntrainedModelError,
    InvalidContextError
)


class TestNGramModelInitialization:
    """NGramModel 初始化测试类"""

    def test_initialization_defaults(self, untrained_model):
        """测试参数赋值正确性"""
        model = untrained_model

        assert model.n == 2
        assert model.vocab_size == 0
        assert model.total_tokens == 0
        assert model._is_trained is False
        assert len(model.ngram_counts) == 0
        assert len(model.context_counts) == 0
        assert len(model.vocab) == 0

    def test_initialization_with_custom_config(self):
        """测试使用自定义配置初始化"""
        custom_config = ModelConfig(n=3, smoothing=SmoothingMethod.ADD_K, smoothing_k=0.5)
        model = NGramModel(model_config=custom_config)

        assert model.n == 3
        assert model.model_config.smoothing == SmoothingMethod.ADD_K
        assert model.model_config.smoothing_k == 0.5

    def test_initial_state_consistency(self, untrained_model):
        """测试初始状态一致性"""
        model = untrained_model
        info = model.get_model_info()

        assert info["is_trained"] is False
        assert info["vocab_size"] == 0
        assert info["total_tokens"] == 0
        assert info["n"] == 2


class TestTrainMethod:
    """train() 方法测试类"""

    def test_train_state_change(self, untrained_model, small_corpus):
        """测试训练后状态变更"""
        model = untrained_model
        model.train(small_corpus)

        assert model._is_trained is True
        assert model.vocab_size > 0
        assert model.total_tokens > 0
        assert len(model.ngram_counts) > 0
        assert len(model.context_counts) > 0
        assert len(model.vocab) > 0

    def test_train_empty_corpus(self, untrained_model):
        """测试空语料异常抛出"""
        model = untrained_model
        with pytest.raises(EmptyCorpusError, match="语料库不能为空"):
            model.train([])

    def test_train_non_list_input(self, untrained_model):
        """测试非列表输入异常抛出"""
        model = untrained_model
        with pytest.raises(TypeError, match="语料库必须是列表类型"):
            model.train("invalid corpus")

    def test_train_with_different_n_values(self, small_corpus):
        """测试不同 N 值训练"""
        for n in [1, 2, 3]:
            config = ModelConfig(n=n)
            model = NGramModel(model_config=config)
            model.train(small_corpus)

            assert model.n == n
            assert model._is_trained is True
            assert model.vocab_size > 0

    def test_train_resets_state(self, untrained_model, small_corpus):
        """测试训练重置状态"""
        model = untrained_model
        model.train(small_corpus)
        first_vocab_size = model.vocab_size

        model.train(small_corpus[:2])
        assert model._is_trained is True
        assert model.vocab_size <= first_vocab_size

    def test_train_skips_empty_sentences(self, untrained_model):
        """测试训练跳过空句子"""
        corpus_with_empty = [
            list("今天天气很好"),
            [],
            list("明天会下雨"),
            []
        ]
        model = untrained_model
        model.train(corpus_with_empty)

        assert model._is_trained is True
        assert model.total_tokens > 0

    def test_train_invalid_sentence_type(self, untrained_model):
        """测试训练时无效句子类型异常"""
        invalid_corpus = [
            list("今天天气很好"),
            "这不是列表"
        ]
        model = untrained_model
        with pytest.raises(TypeError, match="第 1 个句子必须是列表类型"):
            model.train(invalid_corpus)


class TestGetProbability:
    """_get_probability() 方法测试类"""

    def test_untrained_model_exception(self, untrained_model):
        """测试未训练模型异常处理"""
        model = untrained_model
        with pytest.raises(UntrainedModelError, match="模型尚未训练"):
            model._get_probability("天", ("今",))

    def test_known_ngram_probability(self, trained_bigram_model):
        """测试已知 N-Gram 的概率计算"""
        prob = trained_bigram_model._get_probability("天", ("今",))

        assert isinstance(prob, float)
        assert 0 < prob <= 1

    def test_unknown_ngram_probability(self, trained_bigram_model):
        """测试未知 N-Gram 的概率计算（平滑生效）"""
        prob = trained_bigram_model._get_probability("未", ("知",))

        assert isinstance(prob, float)
        assert 0 < prob <= 1

    def test_probability_range(self, trained_bigram_model):
        """测试所有概率都在 [0, 1] 区间"""
        test_contexts = [("今",), ("明",), ("天",)]
        test_words = ["天", "气", "好"]

        for context in test_contexts:
            for word in test_words:
                prob = trained_bigram_model._get_probability(word, context)
                assert 0 <= prob <= 1


class TestGetNGramProbability:
    """get_ngram_probability() 方法测试类"""

    def test_untrained_model_exception(self, untrained_model):
        """测试未训练模型异常处理"""
        model = untrained_model
        with pytest.raises(UntrainedModelError, match="模型尚未训练"):
            model.get_ngram_probability(("今", "天"))

    def test_valid_ngram_probability(self, trained_bigram_model):
        """测试有效 N-Gram 概率"""
        prob = trained_bigram_model.get_ngram_probability(("今", "天"))

        assert isinstance(prob, float)
        assert 0 < prob <= 1

    def test_invalid_ngram_length(self, trained_bigram_model):
        """测试无效长度 N-Gram 异常"""
        with pytest.raises(ValueError, match="N-Gram 长度必须为 2"):
            trained_bigram_model.get_ngram_probability(("今",))

        with pytest.raises(ValueError, match="N-Gram 长度必须为 2"):
            trained_bigram_model.get_ngram_probability(("今", "天", "天"))


class TestPredictNext:
    """predict_next() 方法测试类"""

    def test_untrained_model_exception(self, untrained_model):
        """测试未训练模型异常处理"""
        model = untrained_model
        with pytest.raises(UntrainedModelError, match="模型尚未训练"):
            model.predict_next(["今", "天"])

    def test_prediction_result_format(self, trained_bigram_model):
        """测试预测结果格式"""
        next_word, prob = trained_bigram_model.predict_next(["今", "天"])

        assert isinstance(next_word, str)
        assert isinstance(prob, float)
        assert 0 < prob <= 1

    def test_short_context_normalization(self, trained_bigram_model):
        """测试短上下文规范化处理"""
        next_word, prob = trained_bigram_model.predict_next(["今"])

        assert isinstance(next_word, str)
        assert isinstance(prob, float)
        assert 0 < prob <= 1

    def test_long_context_normalization(self, trained_bigram_model):
        """测试过长上下文规范化处理"""
        long_context = list("今天天气真的很好")
        next_word, prob = trained_bigram_model.predict_next(long_context)

        assert isinstance(next_word, str)
        assert isinstance(prob, float)
        assert 0 < prob <= 1

    def test_invalid_context_type(self, trained_bigram_model):
        """测试无效上下文（非字符串元素）异常处理"""
        with pytest.raises(InvalidContextError, match="必须是字符串"):
            trained_bigram_model.predict_next([123, 456])

    def test_empty_context(self, trained_bigram_model):
        """测试空上下文预测"""
        next_word, prob = trained_bigram_model.predict_next([])

        assert isinstance(next_word, str)
        assert isinstance(prob, float)
        assert 0 < prob <= 1

    def test_different_n_predictions(self, small_corpus):
        """测试不同 N 值的预测"""
        for n in [1, 2, 3]:
            config = ModelConfig(n=n)
            model = NGramModel(model_config=config)
            model.train(small_corpus)

            context = ["天"] * (n - 1)
            next_word, prob = model.predict_next(context)

            assert isinstance(next_word, str)
            assert 0 < prob <= 1


class TestGenerateText:
    """generate_text() 方法测试类"""

    def test_untrained_model_exception(self, untrained_model):
        """测试未训练模型异常处理"""
        model = untrained_model
        with pytest.raises(UntrainedModelError, match="模型尚未训练"):
            model.generate_text()

    def test_generated_text_format(self, trained_bigram_model):
        """测试生成文本格式"""
        generated = trained_bigram_model.generate_text(max_length=10)

        assert isinstance(generated, str)

    def test_generated_text_length_limit(self, trained_bigram_model):
        """测试生成文本长度符合限制"""
        max_len = 5
        generated = trained_bigram_model.generate_text(max_length=max_len)

        assert len(generated) <= max_len

    def test_generate_with_seed(self, trained_bigram_model):
        """测试带种子的生成逻辑"""
        seed = ["今", "天"]
        generated = trained_bigram_model.generate_text(seed=seed, max_length=10)

        assert isinstance(generated, str)
        assert len(generated) >= 2

    def test_generate_without_seed(self, trained_bigram_model):
        """测试不带种子的生成逻辑"""
        generated = trained_bigram_model.generate_text(max_length=10)

        assert isinstance(generated, str)

    def test_custom_max_length(self, trained_bigram_model):
        """测试自定义最大长度"""
        for length in [1, 5, 15]:
            generated = trained_bigram_model.generate_text(max_length=length)
            assert isinstance(generated, str)
            assert len(generated) <= length

    def test_greedy_sampling_generation(self, small_corpus):
        """测试贪婪采样生成"""
        gen_config = GenerationConfig(sampling_strategy=SamplingStrategy.GREEDY)
        model = NGramModel(generation_config=gen_config)
        model.train(small_corpus)

        generated = model.generate_text(max_length=5)
        assert isinstance(generated, str)

    def test_weighted_random_sampling_generation(self, small_corpus):
        """测试加权随机采样生成"""
        gen_config = GenerationConfig(
            sampling_strategy=SamplingStrategy.WEIGHTED_RANDOM,
            temperature=0.7
        )
        model = NGramModel(generation_config=gen_config)
        model.train(small_corpus)

        generated = model.generate_text(max_length=5)
        assert isinstance(generated, str)

    def test_generation_with_temperature(self, small_corpus):
        """测试带温度参数的生成"""
        for temp in [0.1, 0.5, 1.0, 2.0]:
            gen_config = GenerationConfig(temperature=temp)
            model = NGramModel(generation_config=gen_config)
            model.train(small_corpus)

            generated = model.generate_text(max_length=5)
            assert isinstance(generated, str)


class TestCalculatePerplexity:
    """calculate_perplexity() 方法测试类"""

    def test_untrained_model_exception(self, untrained_model, small_corpus):
        """测试未训练模型异常处理"""
        model = untrained_model
        with pytest.raises(UntrainedModelError, match="模型尚未训练"):
            model.calculate_perplexity(small_corpus)

    def test_perplexity_value(self, trained_bigram_model, small_corpus):
        """测试困惑度计算数值正确性"""
        perplexity = trained_bigram_model.calculate_perplexity(small_corpus)

        assert isinstance(perplexity, float)
        assert perplexity > 0

    def test_empty_test_corpus_exception(self, trained_bigram_model):
        """测试空测试集异常处理"""
        with pytest.raises(EmptyCorpusError, match="测试集不能为空"):
            trained_bigram_model.calculate_perplexity([])

    def test_different_smoothing_perplexity(self, small_corpus):
        """测试不同平滑方法的困惑度"""
        methods = [
            (SmoothingMethod.ADD_ONE, None),
            (SmoothingMethod.ADD_K, 0.5),
        ]

        for method, k in methods:
            if k:
                config = ModelConfig(n=2, smoothing=method, smoothing_k=k)
            else:
                config = ModelConfig(n=2, smoothing=method)

            model = NGramModel(model_config=config)
            model.train(small_corpus)

            perplexity = model.calculate_perplexity(small_corpus)
            assert perplexity > 0

    def test_different_n_perplexity(self, small_corpus):
        """测试不同 N 值的困惑度"""
        for n in [1, 2, 3]:
            config = ModelConfig(n=n)
            model = NGramModel(model_config=config)
            model.train(small_corpus)

            perplexity = model.calculate_perplexity(small_corpus)
            assert isinstance(perplexity, float)
            assert perplexity > 0


class TestGetModelInfo:
    """get_model_info() 方法测试类"""

    def test_info_completeness(self, trained_bigram_model):
        """测试返回信息的完整性"""
        info = trained_bigram_model.get_model_info()

        required_keys = [
            "n",
            "is_trained",
            "vocab_size",
            "total_tokens",
            "smoothing_method",
            "ngram_count",
            "context_count"
        ]

        for key in required_keys:
            assert key in info

    def test_info_correctness_untrained(self, untrained_model):
        """测试未训练模型信息正确性"""
        info = untrained_model.get_model_info()

        assert info["n"] == 2
        assert info["is_trained"] is False
        assert info["vocab_size"] == 0
        assert info["total_tokens"] == 0

    def test_info_correctness_trained(self, trained_bigram_model):
        """测试训练后模型信息正确性"""
        info = trained_bigram_model.get_model_info()

        assert info["n"] == 2
        assert info["is_trained"] is True
        assert info["vocab_size"] > 0
        assert info["total_tokens"] > 0
        assert info["smoothing_method"] == "add_one"
        assert info["ngram_count"] > 0
        assert info["context_count"] > 0

    def test_different_n_info(self, small_corpus):
        """测试不同 N 值的模型信息"""
        for n in [1, 2, 3]:
            config = ModelConfig(n=n)
            model = NGramModel(model_config=config)
            model.train(small_corpus)

            info = model.get_model_info()
            assert info["n"] == n
            assert info["is_trained"] is True


class TestSmoothingMethods:
    """平滑方法测试类"""

    def test_add_one_smoothing(self, small_corpus):
        """测试 Add-1 平滑"""
        config = ModelConfig(n=2, smoothing=SmoothingMethod.ADD_ONE)
        model = NGramModel(model_config=config)
        model.train(small_corpus)

        prob = model._get_probability("未", ("知",))
        assert 0 < prob <= 1

    def test_add_k_smoothing(self, small_corpus):
        """测试 Add-k 平滑"""
        config = ModelConfig(n=2, smoothing=SmoothingMethod.ADD_K, smoothing_k=0.5)
        model = NGramModel(model_config=config)
        model.train(small_corpus)

        prob = model._get_probability("未", ("知",))
        assert 0 < prob <= 1

    def test_kneser_ney_smoothing(self, small_corpus):
        """测试 Kneser-Ney 平滑"""
        config = ModelConfig(n=2, smoothing=SmoothingMethod.KNESER_NEY)
        model = NGramModel(model_config=config)
        model.train(small_corpus)

        prob = model._get_probability("未", ("知",))
        assert 0 < prob <= 1


class TestContextNormalization:
    """上下文规范化测试类"""

    def test_normalize_short_context(self, trained_bigram_model):
        """测试短上下文规范化"""
        normalized = trained_bigram_model._normalize_context(["今"])
        assert isinstance(normalized, tuple)
        assert len(normalized) == trained_bigram_model.n - 1

    def test_normalize_exact_length_context(self, trained_bigram_model):
        """测试精确长度上下文规范化"""
        context = ["今"] * (trained_bigram_model.n - 1)
        normalized = trained_bigram_model._normalize_context(context)
        assert isinstance(normalized, tuple)
        assert len(normalized) == trained_bigram_model.n - 1

    def test_normalize_long_context(self, trained_bigram_model):
        """测试长上下文规范化"""
        context = ["今", "天", "天", "气", "很", "好"]
        normalized = trained_bigram_model._normalize_context(context)
        assert isinstance(normalized, tuple)
        assert len(normalized) == trained_bigram_model.n - 1

    def test_normalize_invalid_context_element(self, trained_bigram_model):
        """测试无效上下文元素异常"""
        with pytest.raises(InvalidContextError, match="必须是字符串"):
            trained_bigram_model._normalize_context([123, "天"])
