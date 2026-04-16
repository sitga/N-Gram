#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ngram_model.py 单元测试

测试核心模型类：初始化、训练、概率计算、预测、文本生成、困惑度计算等
"""

import sys
import os
import pytest
import math

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from config import (
    ModelConfig,
    GenerationConfig,
    DataConfig,
    SmoothingMethod,
    SamplingStrategy,
)
from ngram_model import (
    NGramModel,
    NGramModelError,
    EmptyCorpusError,
    UntrainedModelError,
    InvalidContextError,
)


class TestNGramModelInit:
    """模型初始化测试类"""

    def test_model_initialization_default(self, logger):
        """测试默认参数初始化"""
        model = NGramModel(logger=logger)
        
        assert model.n == 2
        assert model.vocab_size == 0
        assert model.total_tokens == 0
        assert model._is_trained is False
        assert len(model.vocab) == 0
        assert len(model.ngram_counts) == 0
        assert len(model.context_counts) == 0

    def test_model_initialization_custom_config(self, model_config, generation_config, data_config, logger):
        """测试自定义配置初始化"""
        model = NGramModel(
            model_config=model_config,
            generation_config=generation_config,
            data_config=data_config,
            logger=logger
        )
        
        assert model.n == model_config.n
        assert model.model_config == model_config
        assert model.generation_config == generation_config
        assert model.data_config == data_config

    def test_model_initialization_with_different_n(self, logger):
        """测试不同 N 值初始化"""
        for n in [1, 2, 3, 4, 5]:
            config = ModelConfig(n=n)
            model = NGramModel(model_config=config, logger=logger)
            assert model.n == n


class TestNGramModelTrain:
    """模型训练测试类"""

    def test_train_basic(self, untrained_model, small_corpus):
        """测试基本训练功能"""
        untrained_model.train(small_corpus)
        
        assert untrained_model._is_trained is True
        assert untrained_model.vocab_size > 0
        assert untrained_model.total_tokens > 0
        assert len(untrained_model.ngram_counts) > 0
        assert len(untrained_model.context_counts) > 0

    def test_train_state_change(self, untrained_model, small_corpus):
        """测试训练后状态变更"""
        assert untrained_model._is_trained is False
        
        untrained_model.train(small_corpus)
        
        assert untrained_model._is_trained is True
        assert len(untrained_model.vocab) > 0

    def test_train_vocab_building(self, untrained_model, small_corpus):
        """测试词汇表构建"""
        untrained_model.train(small_corpus)
        
        all_words = set()
        for sentence in small_corpus:
            all_words.update(sentence)
        
        assert untrained_model.vocab.issuperset(all_words)

    def test_train_empty_corpus(self, untrained_model, empty_corpus):
        """测试空语料库异常"""
        with pytest.raises(EmptyCorpusError) as excinfo:
            untrained_model.train(empty_corpus)
        assert "语料库不能为空" in str(excinfo.value)

    def test_train_not_list_corpus(self, untrained_model, invalid_corpus_not_list):
        """测试非列表语料库异常"""
        with pytest.raises(TypeError) as excinfo:
            untrained_model.train(invalid_corpus_not_list)
        assert "语料库必须是列表类型" in str(excinfo.value)

    def test_train_sentence_not_list(self, untrained_model):
        """测试句子非列表异常"""
        corpus = [["今", "天"], "不是列表", ["明", "天"]]
        
        with pytest.raises(TypeError) as excinfo:
            untrained_model.train(corpus)
        assert "必须是列表类型" in str(excinfo.value)

    def test_train_with_empty_sentence(self, untrained_model, logger):
        """测试包含空句子的语料库训练"""
        corpus = [["今", "天"], [], ["明", "天"]]
        untrained_model.train(corpus)
        
        assert untrained_model._is_trained is True

    def test_train_retrain(self, untrained_model, small_corpus):
        """测试重新训练"""
        untrained_model.train(small_corpus)
        first_vocab_size = untrained_model.vocab_size
        
        new_corpus = [list("新语料库测试")]
        untrained_model.train(new_corpus)
        
        assert untrained_model._is_trained is True
        assert untrained_model.vocab_size != first_vocab_size


class TestNGramModelProbability:
    """概率计算测试类"""

    def test_get_probability_known_ngram(self, trained_bigram_model):
        """测试已知 N-Gram 的概率计算"""
        prob = trained_bigram_model._get_probability("天", ("今",))
        
        assert isinstance(prob, float)
        assert 0 <= prob <= 1

    def test_get_probability_unknown_ngram(self, trained_bigram_model):
        """测试未知 N-Gram 的概率计算（平滑生效）"""
        prob = trained_bigram_model._get_probability("未", ("知",))
        
        assert isinstance(prob, float)
        assert 0 < prob <= 1

    def test_get_probability_untrained_model(self, untrained_model):
        """测试未训练模型的概率计算异常"""
        with pytest.raises(UntrainedModelError) as excinfo:
            untrained_model._get_probability("天", ("今",))
        assert "模型尚未训练" in str(excinfo.value)

    def test_get_probability_probability_range(self, trained_bigram_model):
        """测试概率值在 [0,1] 区间"""
        vocab = list(trained_bigram_model.vocab)
        context = tuple(vocab[:1]) if vocab else ("<START>",)
        
        for word in vocab[:10]:
            prob = trained_bigram_model._get_probability(word, context)
            assert 0 <= prob <= 1

    def test_get_ngram_probability_valid(self, trained_bigram_model):
        """测试获取 N-Gram 概率"""
        prob = trained_bigram_model.get_ngram_probability(("今", "天"))
        
        assert isinstance(prob, float)
        assert 0 <= prob <= 1

    def test_get_ngram_probability_invalid_length(self, trained_bigram_model):
        """测试无效长度 N-Gram 异常"""
        with pytest.raises(ValueError) as excinfo:
            trained_bigram_model.get_ngram_probability(("今",))
        assert "N-Gram 长度必须为" in str(excinfo.value)

    def test_get_ngram_probability_untrained_model(self, untrained_model):
        """测试未训练模型的 N-Gram 概率异常"""
        with pytest.raises(UntrainedModelError):
            untrained_model.get_ngram_probability(("今", "天"))


class TestNGramModelPredictNext:
    """下一个词预测测试类"""

    def test_predict_next_basic(self, trained_bigram_model):
        """测试基本预测功能"""
        next_word, prob = trained_bigram_model.predict_next(["今", "天"])
        
        assert isinstance(next_word, str)
        assert isinstance(prob, float)
        assert 0 < prob <= 1

    def test_predict_next_short_context(self, trained_bigram_model):
        """测试短上下文预测（长度不足 n-1）"""
        next_word, prob = trained_bigram_model.predict_next(["今"])
        
        assert isinstance(next_word, str)
        assert prob > 0

    def test_predict_next_empty_context(self, trained_bigram_model):
        """测试空上下文预测"""
        next_word, prob = trained_bigram_model.predict_next([])
        
        assert isinstance(next_word, str)
        assert prob > 0

    def test_predict_next_long_context(self, trained_bigram_model):
        """测试长上下文预测（长度超过 n-1）"""
        next_word, prob = trained_bigram_model.predict_next(["昨", "今", "天"])
        
        assert isinstance(next_word, str)
        assert prob > 0

    def test_predict_next_invalid_context_non_string(self, trained_bigram_model):
        """测试无效上下文（非字符串元素）异常"""
        with pytest.raises(InvalidContextError) as excinfo:
            trained_bigram_model.predict_next([123, 456])
        assert "必须是字符串" in str(excinfo.value)

    def test_predict_next_untrained_model(self, untrained_model):
        """测试未训练模型的预测异常"""
        with pytest.raises(UntrainedModelError) as excinfo:
            untrained_model.predict_next(["今", "天"])
        assert "模型尚未训练" in str(excinfo.value)


class TestNGramModelGenerateText:
    """文本生成测试类"""

    def test_generate_text_basic(self, trained_bigram_model):
        """测试基本文本生成"""
        generated = trained_bigram_model.generate_text(max_length=10)
        
        assert isinstance(generated, str)
        assert len(generated) <= 10

    def test_generate_text_with_seed(self, trained_bigram_model):
        """测试带种子的文本生成"""
        seed = ["今", "天"]
        generated = trained_bigram_model.generate_text(seed=seed, max_length=10)
        
        assert isinstance(generated, str)
        assert generated.startswith("今天")

    def test_generate_text_without_seed(self, trained_bigram_model):
        """测试不带种子的文本生成"""
        generated = trained_bigram_model.generate_text(max_length=10)
        
        assert isinstance(generated, str)
        assert len(generated) <= 10

    def test_generate_text_max_length_respected(self, trained_bigram_model):
        """测试生成文本长度符合限制"""
        for max_len in [5, 10, 20]:
            generated = trained_bigram_model.generate_text(max_length=max_len)
            assert len(generated) <= max_len

    def test_generate_text_untrained_model(self, untrained_model):
        """测试未训练模型的生成异常"""
        with pytest.raises(UntrainedModelError) as excinfo:
            untrained_model.generate_text()
        assert "模型尚未训练" in str(excinfo.value)

    def test_generate_text_greedy_sampling(self, model_config, data_config, logger, small_corpus):
        """测试贪婪采样生成"""
        gen_config = GenerationConfig(sampling_strategy=SamplingStrategy.GREEDY, max_length=10)
        model = NGramModel(
            model_config=model_config,
            generation_config=gen_config,
            data_config=data_config,
            logger=logger
        )
        model.train(small_corpus)
        
        generated = model.generate_text(seed=["今"], max_length=10)
        assert isinstance(generated, str)

    def test_generate_text_weighted_random_sampling(self, model_config, data_config, logger, small_corpus):
        """测试加权随机采样生成"""
        gen_config = GenerationConfig(
            sampling_strategy=SamplingStrategy.WEIGHTED_RANDOM,
            max_length=10,
            temperature=1.0
        )
        model = NGramModel(
            model_config=model_config,
            generation_config=gen_config,
            data_config=data_config,
            logger=logger
        )
        model.train(small_corpus)
        
        generated = model.generate_text(max_length=10)
        assert isinstance(generated, str)


class TestNGramModelPerplexity:
    """困惑度计算测试类"""

    def test_calculate_perplexity_basic(self, trained_bigram_model, small_corpus):
        """测试基本困惑度计算"""
        perplexity = trained_bigram_model.calculate_perplexity(small_corpus)
        
        assert isinstance(perplexity, float)
        assert perplexity > 0

    def test_calculate_perplexity_value_reasonable(self, trained_bigram_model, small_corpus):
        """测试困惑度数值合理"""
        perplexity = trained_bigram_model.calculate_perplexity(small_corpus)
        
        assert not math.isnan(perplexity)
        assert not math.isinf(perplexity)
        assert perplexity > 0

    def test_calculate_perplexity_empty_corpus(self, trained_bigram_model, empty_corpus):
        """测试空测试集异常"""
        with pytest.raises(EmptyCorpusError) as excinfo:
            trained_bigram_model.calculate_perplexity(empty_corpus)
        assert "测试集不能为空" in str(excinfo.value)

    def test_calculate_perplexity_untrained_model(self, untrained_model, small_corpus):
        """测试未训练模型的困惑度计算异常"""
        with pytest.raises(UntrainedModelError) as excinfo:
            untrained_model.calculate_perplexity(small_corpus)
        assert "模型尚未训练" in str(excinfo.value)


class TestNGramModelInfo:
    """模型信息测试类"""

    def test_get_model_info_trained(self, trained_bigram_model):
        """测试训练后模型信息"""
        info = trained_bigram_model.get_model_info()
        
        assert isinstance(info, dict)
        assert "n" in info
        assert "is_trained" in info
        assert "vocab_size" in info
        assert "total_tokens" in info
        assert "smoothing_method" in info
        assert "ngram_count" in info
        assert "context_count" in info

    def test_get_model_info_correctness(self, trained_bigram_model):
        """测试模型信息正确性"""
        info = trained_bigram_model.get_model_info()
        
        assert info["n"] == trained_bigram_model.n
        assert info["is_trained"] is True
        assert info["vocab_size"] == trained_bigram_model.vocab_size
        assert info["total_tokens"] == trained_bigram_model.total_tokens

    def test_get_model_info_untrained(self, untrained_model):
        """测试未训练模型信息"""
        info = untrained_model.get_model_info()
        
        assert info["is_trained"] is False
        assert info["vocab_size"] == 0
        assert info["total_tokens"] == 0


class TestNGramModelSmoothing:
    """平滑方法测试类"""

    def test_add_one_smoothing(self, logger, small_corpus):
        """测试 Add-1 平滑"""
        config = ModelConfig(n=2, smoothing=SmoothingMethod.ADD_ONE)
        model = NGramModel(model_config=config, logger=logger)
        model.train(small_corpus)
        
        prob = model._get_probability("未", ("知",))
        assert prob > 0

    def test_add_k_smoothing(self, logger, small_corpus):
        """测试 Add-k 平滑"""
        config = ModelConfig(n=2, smoothing=SmoothingMethod.ADD_K, smoothing_k=0.5)
        model = NGramModel(model_config=config, logger=logger)
        model.train(small_corpus)
        
        prob = model._get_probability("未", ("知",))
        assert prob > 0

    def test_kneser_ney_smoothing(self, logger, small_corpus):
        """测试 Kneser-Ney 平滑"""
        config = ModelConfig(n=2, smoothing=SmoothingMethod.KNESER_NEY)
        model = NGramModel(model_config=config, logger=logger)
        model.train(small_corpus)
        
        prob = model._get_probability("天", ("今",))
        assert prob > 0


class TestNGramModelDifferentN:
    """不同 N 值测试类"""

    def test_unigram(self, logger, small_corpus):
        """测试 Unigram (N=1)"""
        config = ModelConfig(n=1)
        model = NGramModel(model_config=config, logger=logger)
        model.train(small_corpus)
        
        assert model.n == 1
        assert model._is_trained is True
        
        next_word, prob = model.predict_next([])
        assert isinstance(next_word, str)

    def test_bigram(self, logger, small_corpus):
        """测试 Bigram (N=2)"""
        config = ModelConfig(n=2)
        model = NGramModel(model_config=config, logger=logger)
        model.train(small_corpus)
        
        assert model.n == 2
        assert model._is_trained is True
        
        next_word, prob = model.predict_next(["今"])
        assert isinstance(next_word, str)

    def test_trigram(self, logger, small_corpus):
        """测试 Trigram (N=3)"""
        config = ModelConfig(n=3)
        model = NGramModel(model_config=config, logger=logger)
        model.train(small_corpus)
        
        assert model.n == 3
        assert model._is_trained is True
        
        next_word, prob = model.predict_next(["今", "天"])
        assert isinstance(next_word, str)


class TestNGramModelExceptions:
    """异常类测试类"""

    def test_ngram_model_error_is_exception(self):
        """测试基类异常是 Exception"""
        assert issubclass(NGramModelError, Exception)

    def test_empty_corpus_error_inheritance(self):
        """测试空语料库异常继承"""
        assert issubclass(EmptyCorpusError, NGramModelError)

    def test_untrained_model_error_inheritance(self):
        """测试未训练模型异常继承"""
        assert issubclass(UntrainedModelError, NGramModelError)

    def test_invalid_context_error_inheritance(self):
        """测试无效上下文异常继承"""
        assert issubclass(InvalidContextError, NGramModelError)


class TestNGramModelTemperature:
    """温度参数测试类"""

    def test_temperature_low(self, model_config, data_config, logger, small_corpus):
        """测试低温度参数"""
        gen_config = GenerationConfig(temperature=0.5, max_length=10)
        model = NGramModel(
            model_config=model_config,
            generation_config=gen_config,
            data_config=data_config,
            logger=logger
        )
        model.train(small_corpus)
        
        generated = model.generate_text(max_length=10)
        assert isinstance(generated, str)

    def test_temperature_high(self, model_config, data_config, logger, small_corpus):
        """测试高温度参数"""
        gen_config = GenerationConfig(temperature=2.0, max_length=10)
        model = NGramModel(
            model_config=model_config,
            generation_config=gen_config,
            data_config=data_config,
            logger=logger
        )
        model.train(small_corpus)
        
        generated = model.generate_text(max_length=10)
        assert isinstance(generated, str)


class TestNGramModelPadSentence:
    """句子填充测试类"""

    def test_pad_sentence_bigram(self, model_config, data_config, logger):
        """测试 Bigram 句子填充"""
        model = NGramModel(
            model_config=model_config,
            data_config=data_config,
            logger=logger
        )
        
        sentence = ["今", "天"]
        padded = model._pad_sentence(sentence)
        
        assert padded[0] == data_config.start_token
        assert padded[-1] == data_config.end_token
        assert len(padded) == len(sentence) + 2

    def test_pad_sentence_trigram(self, data_config, logger):
        """测试 Trigram 句子填充"""
        config = ModelConfig(n=3)
        model = NGramModel(model_config=config, data_config=data_config, logger=logger)
        
        sentence = ["今", "天"]
        padded = model._pad_sentence(sentence)
        
        assert padded[0] == data_config.start_token
        assert padded[1] == data_config.start_token
        assert padded[-1] == data_config.end_token
        assert len(padded) == len(sentence) + 3
