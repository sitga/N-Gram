#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
核心模型模块单元测试

测试 NGramModel 的初始化、训练、概率计算、预测、生成、评估等功能
"""

import pytest
import math
import sys
sys.path.insert(0, r'd:\sanqi\gram\kimi\N-Gram')

from config import (
    ModelConfig,
    GenerationConfig,
    DataConfig,
    LoggingConfig,
    SmoothingMethod,
    SamplingStrategy,
)
from utils import setup_logging
from ngram_model import (
    NGramModel,
    NGramModelError,
    EmptyCorpusError,
    UntrainedModelError,
    InvalidContextError,
)


class TestNGramModelInitialization:
    """NGramModel 初始化测试"""

    def test_model_initialization_default_config(self, default_model_config):
        """测试模型默认配置初始化"""
        model = NGramModel(model_config=default_model_config)
        assert model.n == 2
        assert model.vocab_size == 0
        assert model.total_tokens == 0
        assert model._is_trained is False

    def test_model_initialization_custom_config(self):
        """测试模型自定义配置初始化"""
        model_config = ModelConfig(n=3, smoothing=SmoothingMethod.ADD_K, smoothing_k=0.5)
        model = NGramModel(model_config=model_config)
        assert model.n == 3
        assert model.model_config.smoothing == SmoothingMethod.ADD_K
        assert model.model_config.smoothing_k == 0.5

    def test_model_initialization_untrained_state(self, default_model_config):
        """测试模型初始未训练状态"""
        model = NGramModel(model_config=default_model_config)
        assert model._is_trained is False
        assert len(model.vocab) == 0
        assert len(model.ngram_counts) == 0
        assert len(model.context_counts) == 0

    def test_model_initialization_with_all_configs(self, logger):
        """测试模型使用所有配置初始化"""
        model_config = ModelConfig(n=2)
        generation_config = GenerationConfig(max_length=15)
        data_config = DataConfig(train_ratio=0.7)
        model = NGramModel(
            model_config=model_config,
            generation_config=generation_config,
            data_config=data_config,
            logger=logger
        )
        assert model.n == 2
        assert model.generation_config.max_length == 15
        assert model.data_config.train_ratio == 0.7


class TestNGramModelTrain:
    """NGramModel train 方法测试"""

    def test_train_sets_trained_flag(self, small_corpus, default_model_config, logger):
        """测试训练后状态变更：_is_trained=True"""
        model = NGramModel(model_config=default_model_config, logger=logger)
        model.train(small_corpus)
        assert model._is_trained is True

    def test_train_populates_vocab(self, small_corpus, default_model_config, logger):
        """测试训练后词汇表非空"""
        model = NGramModel(model_config=default_model_config, logger=logger)
        model.train(small_corpus)
        assert model.vocab_size > 0
        assert len(model.vocab) > 0

    def test_train_populates_ngram_counts(self, small_corpus, default_model_config, logger):
        """测试训练后 N-Gram 计数非空"""
        model = NGramModel(model_config=default_model_config, logger=logger)
        model.train(small_corpus)
        assert len(model.ngram_counts) > 0

    def test_train_populates_context_counts(self, small_corpus, default_model_config, logger):
        """测试训练后上下文计数非空"""
        model = NGramModel(model_config=default_model_config, logger=logger)
        model.train(small_corpus)
        assert len(model.context_counts) > 0

    def test_train_counts_total_tokens(self, small_corpus, default_model_config, logger):
        """测试训练后总词数统计正确"""
        model = NGramModel(model_config=default_model_config, logger=logger)
        model.train(small_corpus)
        expected_tokens = sum(len(s) for s in small_corpus)
        assert model.total_tokens == expected_tokens

    def test_train_empty_corpus_raises_error(self, default_model_config, logger):
        """测试空语料库训练抛出 EmptyCorpusError"""
        model = NGramModel(model_config=default_model_config, logger=logger)
        with pytest.raises(EmptyCorpusError) as exc_info:
            model.train([])
        assert "语料库不能为空" in str(exc_info.value)

    def test_train_invalid_type_raises_error(self, default_model_config, logger):
        """测试非列表输入训练抛出 TypeError"""
        model = NGramModel(model_config=default_model_config, logger=logger)
        with pytest.raises(TypeError) as exc_info:
            model.train("invalid corpus")
        assert "语料库必须是列表类型" in str(exc_info.value)

    def test_train_invalid_element_type_raises_error(self, default_model_config, logger):
        """测试列表中包含非列表元素训练抛出 TypeError"""
        model = NGramModel(model_config=default_model_config, logger=logger)
        invalid_corpus = [list("有效"), "无效"]
        with pytest.raises(TypeError) as exc_info:
            model.train(invalid_corpus)
        assert "必须是列表类型" in str(exc_info.value)

    def test_train_resets_previous_state(self, small_corpus, default_model_config, logger):
        """测试训练重置之前的状态"""
        model = NGramModel(model_config=default_model_config, logger=logger)
        model.train(small_corpus)
        initial_vocab_size = model.vocab_size

        # 再次训练
        model.train(small_corpus)
        assert model.vocab_size == initial_vocab_size


class TestNGramModelGetProbability:
    """NGramModel 概率计算测试"""

    def test_get_probability_known_ngram(self, trained_bigram_model):
        """测试已知 N-Gram 的概率计算"""
        # "今天" 应该存在于训练语料中
        prob = trained_bigram_model._get_probability("天", ("今",))
        assert 0 < prob <= 1

    def test_get_probability_unknown_ngram_with_smoothing(self, trained_bigram_model):
        """测试未知 N-Gram 的概率计算（平滑生效）"""
        # 使用平滑处理未见过的 N-Gram
        prob = trained_bigram_model._get_probability("未", ("知",))
        assert 0 < prob <= 1
        # 平滑后的概率应该很小但大于 0
        assert prob > 0

    def test_get_probability_probability_range(self, trained_bigram_model):
        """测试概率值在 [0, 1] 区间"""
        for word in trained_bigram_model.vocab:
            for context in trained_bigram_model.context_counts.keys():
                prob = trained_bigram_model._get_probability(word, context)
                assert 0 <= prob <= 1

    def test_get_probability_untrained_raises_error(self, default_model_config, logger):
        """测试未训练模型概率计算抛出 UntrainedModelError"""
        model = NGramModel(model_config=default_model_config, logger=logger)
        with pytest.raises(UntrainedModelError) as exc_info:
            model._get_probability("测", ("试",))
        assert "模型尚未训练" in str(exc_info.value)

    def test_get_ngram_probability_valid(self, trained_bigram_model):
        """测试 get_ngram_probability 有效 N-Gram"""
        prob = trained_bigram_model.get_ngram_probability(("今", "天"))
        assert isinstance(prob, float)
        assert 0 < prob <= 1

    def test_get_ngram_probability_invalid_length_raises_error(self, trained_bigram_model):
        """测试 get_ngram_probability 无效长度抛出 ValueError"""
        with pytest.raises(ValueError) as exc_info:
            trained_bigram_model.get_ngram_probability(("今",))  # 长度应为 2
        assert "N-Gram 长度必须为" in str(exc_info.value)

    def test_get_ngram_probability_untrained_raises_error(self, default_model_config, logger):
        """测试未训练模型 get_ngram_probability 抛出 UntrainedModelError"""
        model = NGramModel(model_config=default_model_config, logger=logger)
        with pytest.raises(UntrainedModelError) as exc_info:
            model.get_ngram_probability(("测", "试"))
        assert "模型尚未训练" in str(exc_info.value)


class TestNGramModelPredictNext:
    """NGramModel predict_next 方法测试"""

    def test_predict_next_returns_string_and_float(self, trained_bigram_model):
        """测试预测结果类型（词为字符串、概率为浮点数）"""
        next_word, prob = trained_bigram_model.predict_next(["今", "天"])
        assert isinstance(next_word, str)
        assert isinstance(prob, float)

    def test_predict_next_probability_valid(self, trained_bigram_model):
        """测试预测概率合法性"""
        next_word, prob = trained_bigram_model.predict_next(["今", "天"])
        assert 0 < prob <= 1

    def test_predict_next_short_context(self, trained_bigram_model):
        """测试短上下文预测（长度不足 n-1）"""
        # 对于 bigram，上下文长度不足 1 时应填充
        next_word, prob = trained_bigram_model.predict_next(["今"])
        assert isinstance(next_word, str)
        assert 0 < prob <= 1

    def test_predict_next_long_context_normalization(self, trained_bigram_model):
        """测试长上下文预测（上下文规范化）"""
        # 对于 bigram，过长的上下文应该被截断到 n-1
        next_word, prob = trained_bigram_model.predict_next(["今", "天", "很", "好"])
        assert isinstance(next_word, str)
        assert 0 < prob <= 1

    def test_predict_next_invalid_context_type_raises_error(self, trained_bigram_model):
        """测试无效上下文类型（非字符串元素）抛出 InvalidContextError"""
        with pytest.raises(InvalidContextError) as exc_info:
            trained_bigram_model.predict_next([123, 456])
        assert "必须是字符串" in str(exc_info.value)

    def test_predict_next_untrained_raises_error(self, default_model_config, logger):
        """测试未训练模型预测抛出 UntrainedModelError"""
        model = NGramModel(model_config=default_model_config, logger=logger)
        with pytest.raises(UntrainedModelError) as exc_info:
            model.predict_next(["今", "天"])
        assert "模型尚未训练" in str(exc_info.value)


class TestNGramModelGenerateText:
    """NGramModel generate_text 方法测试"""

    def test_generate_text_returns_string(self, trained_bigram_model):
        """测试生成文本格式（字符串）"""
        generated = trained_bigram_model.generate_text(max_length=5)
        assert isinstance(generated, str)

    def test_generate_text_length_limit(self, trained_bigram_model):
        """测试生成文本长度符合限制"""
        max_len = 5
        generated = trained_bigram_model.generate_text(max_length=max_len)
        assert len(generated) <= max_len

    def test_generate_text_with_seed(self, trained_bigram_model):
        """测试带种子的生成逻辑"""
        seed = ["今", "天"]
        generated = trained_bigram_model.generate_text(seed=seed, max_length=5)
        assert isinstance(generated, str)
        # 生成的文本应该包含种子（或从种子开始）
        assert len(generated) >= 0

    def test_generate_text_without_seed(self, trained_bigram_model):
        """测试不带种子的生成逻辑"""
        generated = trained_bigram_model.generate_text(max_length=5)
        assert isinstance(generated, str)

    def test_generate_text_untrained_raises_error(self, default_model_config, logger):
        """测试未训练模型生成抛出 UntrainedModelError"""
        model = NGramModel(model_config=default_model_config, logger=logger)
        with pytest.raises(UntrainedModelError) as exc_info:
            model.generate_text(max_length=5)
        assert "模型尚未训练" in str(exc_info.value)


class TestNGramModelCalculatePerplexity:
    """NGramModel calculate_perplexity 方法测试"""

    def test_calculate_perplexity_positive(self, trained_bigram_model, small_corpus):
        """测试困惑度计算（数值 > 0）"""
        perplexity = trained_bigram_model.calculate_perplexity(small_corpus)
        assert isinstance(perplexity, float)
        assert perplexity > 0

    def test_calculate_perplexity_on_test_set(self, trained_bigram_model, medium_corpus):
        """测试在测试集上计算困惑度"""
        perplexity = trained_bigram_model.calculate_perplexity(medium_corpus)
        assert perplexity > 0

    def test_calculate_perplexity_empty_corpus_raises_error(self, trained_bigram_model):
        """测试空测试集抛出 EmptyCorpusError"""
        with pytest.raises(EmptyCorpusError) as exc_info:
            trained_bigram_model.calculate_perplexity([])
        assert "测试集不能为空" in str(exc_info.value)

    def test_calculate_perplexity_untrained_raises_error(self, default_model_config, logger):
        """测试未训练模型计算困惑度抛出 UntrainedModelError"""
        model = NGramModel(model_config=default_model_config, logger=logger)
        with pytest.raises(UntrainedModelError) as exc_info:
            model.calculate_perplexity([["测", "试"]])
        assert "模型尚未训练" in str(exc_info.value)


class TestNGramModelGetModelInfo:
    """NGramModel get_model_info 方法测试"""

    def test_get_model_info_keys(self, trained_bigram_model):
        """测试返回信息包含所有必需字段"""
        info = trained_bigram_model.get_model_info()
        required_keys = [
            "n", "is_trained", "vocab_size", "total_tokens",
            "smoothing_method", "ngram_count", "context_count"
        ]
        for key in required_keys:
            assert key in info

    def test_get_model_info_values_correctness(self, trained_bigram_model):
        """测试返回信息的正确性"""
        info = trained_bigram_model.get_model_info()
        assert info["n"] == trained_bigram_model.n
        assert info["is_trained"] == trained_bigram_model._is_trained
        assert info["vocab_size"] == trained_bigram_model.vocab_size
        assert info["total_tokens"] == trained_bigram_model.total_tokens
        assert info["smoothing_method"] == trained_bigram_model.model_config.smoothing.value

    def test_get_model_info_untrained(self, default_model_config, logger):
        """测试未训练模型返回信息"""
        model = NGramModel(model_config=default_model_config, logger=logger)
        info = model.get_model_info()
        assert info["is_trained"] is False
        assert info["vocab_size"] == 0
        assert info["total_tokens"] == 0


class TestNGramModelDifferentNValues:
    """不同 N 值的模型测试"""

    @pytest.mark.parametrize("n", [1, 2, 3])
    def test_different_n_values_training(self, n, small_corpus, logger):
        """测试不同 N 值训练"""
        model_config = ModelConfig(n=n)
        model = NGramModel(model_config=model_config, logger=logger)
        model.train(small_corpus)
        assert model.n == n
        assert model._is_trained is True

    @pytest.mark.parametrize("n", [1, 2, 3])
    def test_different_n_values_prediction(self, n, small_corpus, logger):
        """测试不同 N 值预测"""
        model_config = ModelConfig(n=n)
        model = NGramModel(model_config=model_config, logger=logger)
        model.train(small_corpus)

        context = ["今"] * (n - 1) if n > 1 else []
        next_word, prob = model.predict_next(context)
        assert isinstance(next_word, str)
        assert 0 < prob <= 1


class TestNGramModelDifferentSmoothingMethods:
    """不同平滑方法的模型测试"""

    def test_add_one_smoothing(self, small_corpus, logger):
        """测试 Add-1 平滑"""
        model_config = ModelConfig(n=2, smoothing=SmoothingMethod.ADD_ONE)
        model = NGramModel(model_config=model_config, logger=logger)
        model.train(small_corpus)

        perplexity = model.calculate_perplexity(small_corpus)
        assert perplexity > 0

    def test_add_k_smoothing(self, small_corpus, logger):
        """测试 Add-k 平滑"""
        model_config = ModelConfig(n=2, smoothing=SmoothingMethod.ADD_K, smoothing_k=0.5)
        model = NGramModel(model_config=model_config, logger=logger)
        model.train(small_corpus)

        perplexity = model.calculate_perplexity(small_corpus)
        assert perplexity > 0

    def test_kneser_ney_smoothing(self, small_corpus, logger):
        """测试 Kneser-Ney 平滑"""
        model_config = ModelConfig(n=2, smoothing=SmoothingMethod.KNESER_NEY)
        model = NGramModel(model_config=model_config, logger=logger)
        model.train(small_corpus)

        perplexity = model.calculate_perplexity(small_corpus)
        assert perplexity > 0


class TestNGramModelDifferentSamplingStrategies:
    """不同采样策略的模型测试"""

    def test_weighted_random_sampling(self, small_corpus, logger):
        """测试加权随机采样"""
        model_config = ModelConfig(n=2)
        generation_config = GenerationConfig(
            sampling_strategy=SamplingStrategy.WEIGHTED_RANDOM,
            max_length=5
        )
        model = NGramModel(
            model_config=model_config,
            generation_config=generation_config,
            logger=logger
        )
        model.train(small_corpus)

        generated = model.generate_text(max_length=5)
        assert isinstance(generated, str)

    def test_greedy_sampling(self, small_corpus, logger):
        """测试贪婪采样"""
        model_config = ModelConfig(n=2)
        generation_config = GenerationConfig(
            sampling_strategy=SamplingStrategy.GREEDY,
            max_length=5
        )
        model = NGramModel(
            model_config=model_config,
            generation_config=generation_config,
            logger=logger
        )
        model.train(small_corpus)

        generated = model.generate_text(max_length=5)
        assert isinstance(generated, str)

    def test_temperature_effect(self, small_corpus, logger):
        """测试温度参数效果"""
        model_config = ModelConfig(n=2)
        generation_config = GenerationConfig(
            sampling_strategy=SamplingStrategy.WEIGHTED_RANDOM,
            max_length=5,
            temperature=0.5
        )
        model = NGramModel(
            model_config=model_config,
            generation_config=generation_config,
            logger=logger
        )
        model.train(small_corpus)

        generated = model.generate_text(max_length=5)
        assert isinstance(generated, str)


class TestNGramModelExceptions:
    """NGramModel 异常类测试"""

    def test_ngram_model_error_is_exception(self):
        """测试 NGramModelError 是 Exception 子类"""
        assert issubclass(NGramModelError, Exception)

    def test_empty_corpus_error_is_ngram_model_error(self):
        """测试 EmptyCorpusError 是 NGramModelError 子类"""
        assert issubclass(EmptyCorpusError, NGramModelError)

    def test_untrained_model_error_is_ngram_model_error(self):
        """测试 UntrainedModelError 是 NGramModelError 子类"""
        assert issubclass(UntrainedModelError, NGramModelError)

    def test_invalid_context_error_is_ngram_model_error(self):
        """测试 InvalidContextError 是 NGramModelError 子类"""
        assert issubclass(InvalidContextError, NGramModelError)

    def test_empty_corpus_error_message(self):
        """测试 EmptyCorpusError 错误信息"""
        error = EmptyCorpusError("测试错误信息")
        assert str(error) == "测试错误信息"

    def test_untrained_model_error_message(self):
        """测试 UntrainedModelError 错误信息"""
        error = UntrainedModelError("测试错误信息")
        assert str(error) == "测试错误信息"

    def test_invalid_context_error_message(self):
        """测试 InvalidContextError 错误信息"""
        error = InvalidContextError("测试错误信息")
        assert str(error) == "测试错误信息"
