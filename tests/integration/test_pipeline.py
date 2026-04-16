#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
集成测试 - 端到端流程测试

测试完整的 N-Gram 语言模型流程：生成语料→划分数据集→训练模型→预测下一个词→生成文本→计算困惑度
"""

import sys
import os
import pytest
import math

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    ModelConfig,
    GenerationConfig,
    DataConfig,
    LoggingConfig,
    SmoothingMethod,
    SamplingStrategy,
)
from utils import (
    generate_corpus,
    split_corpus,
    setup_logging,
    get_corpus_stats,
)
from ngram_model import NGramModel


class TestFullPipeline:
    """完整流程集成测试类"""

    def test_full_pipeline_basic(self, logging_config):
        """测试基本完整流程"""
        logger = setup_logging(logging_config)
        
        corpus = generate_corpus()
        assert len(corpus) > 0
        
        train_corpus, test_corpus = split_corpus(corpus)
        assert len(train_corpus) > 0
        assert len(test_corpus) > 0
        
        model_config = ModelConfig(n=2, smoothing=SmoothingMethod.ADD_ONE)
        generation_config = GenerationConfig(max_length=15)
        
        model = NGramModel(
            model_config=model_config,
            generation_config=generation_config,
            logger=logger
        )
        
        model.train(train_corpus)
        assert model._is_trained is True
        
        next_word, prob = model.predict_next(["今", "天"])
        assert isinstance(next_word, str)
        assert 0 < prob <= 1
        
        generated = model.generate_text(max_length=10)
        assert isinstance(generated, str)
        assert len(generated) <= 10
        
        perplexity = model.calculate_perplexity(test_corpus)
        assert isinstance(perplexity, float)
        assert perplexity > 0
        assert not math.isnan(perplexity)
        assert not math.isinf(perplexity)

    def test_full_pipeline_with_stats(self, logging_config):
        """测试带统计信息的完整流程"""
        logger = setup_logging(logging_config)
        
        corpus = generate_corpus()
        stats = get_corpus_stats(corpus)
        
        assert stats["total_sentences"] > 0
        assert stats["total_words"] > 0
        assert stats["vocab_size"] > 0
        
        train_corpus, test_corpus = split_corpus(corpus)
        
        model = NGramModel(
            model_config=ModelConfig(n=2),
            logger=logger
        )
        model.train(train_corpus)
        
        info = model.get_model_info()
        assert info["is_trained"] is True
        assert info["vocab_size"] > 0


class TestDifferentNValues:
    """不同 N 值集成测试类"""

    @pytest.mark.parametrize("n", [1, 2, 3])
    def test_pipeline_with_different_n(self, n, large_corpus, logging_config):
        """测试不同 N 值的全流程可用性"""
        logger = setup_logging(logging_config)
        
        train_corpus, test_corpus = split_corpus(large_corpus)
        
        model_config = ModelConfig(n=n, smoothing=SmoothingMethod.ADD_ONE)
        model = NGramModel(model_config=model_config, logger=logger)
        model.train(train_corpus)
        
        assert model.n == n
        assert model._is_trained is True
        
        context_length = max(0, n - 1)
        context = ["今"] * context_length if context_length > 0 else []
        next_word, prob = model.predict_next(context)
        assert isinstance(next_word, str)
        
        generated = model.generate_text(max_length=10)
        assert isinstance(generated, str)
        
        perplexity = model.calculate_perplexity(test_corpus)
        assert perplexity > 0


class TestDifferentSmoothingMethods:
    """不同平滑方法集成测试类"""

    @pytest.mark.parametrize("smoothing,k", [
        (SmoothingMethod.ADD_ONE, 1.0),
        (SmoothingMethod.ADD_K, 0.5),
        (SmoothingMethod.ADD_K, 0.1),
    ])
    def test_pipeline_with_different_smoothing(self, smoothing, k, large_corpus, logging_config):
        """测试不同平滑方法的全流程可用性"""
        logger = setup_logging(logging_config)
        
        train_corpus, test_corpus = split_corpus(large_corpus)
        
        model_config = ModelConfig(n=2, smoothing=smoothing, smoothing_k=k)
        model = NGramModel(model_config=model_config, logger=logger)
        model.train(train_corpus)
        
        assert model._is_trained is True
        
        next_word, prob = model.predict_next(["今", "天"])
        assert isinstance(next_word, str)
        assert prob > 0
        
        perplexity = model.calculate_perplexity(test_corpus)
        assert perplexity > 0
        assert not math.isnan(perplexity)


class TestDifferentSamplingStrategies:
    """不同采样策略集成测试类"""

    @pytest.mark.parametrize("strategy", [
        SamplingStrategy.WEIGHTED_RANDOM,
        SamplingStrategy.GREEDY,
    ])
    def test_pipeline_with_different_sampling(self, strategy, large_corpus, logging_config):
        """测试不同采样策略的全流程可用性"""
        logger = setup_logging(logging_config)
        
        train_corpus, test_corpus = split_corpus(large_corpus)
        
        model_config = ModelConfig(n=2)
        generation_config = GenerationConfig(
            sampling_strategy=strategy,
            max_length=15
        )
        model = NGramModel(
            model_config=model_config,
            generation_config=generation_config,
            logger=logger
        )
        model.train(train_corpus)
        
        generated = model.generate_text(max_length=10)
        assert isinstance(generated, str)
        assert len(generated) <= 10
        
        generated_with_seed = model.generate_text(seed=["今", "天"], max_length=10)
        assert isinstance(generated_with_seed, str)


class TestCustomCorpus:
    """自定义语料库集成测试类"""

    def test_pipeline_with_custom_corpus(self, logging_config):
        """测试自定义语料库的全流程适配性"""
        logger = setup_logging(logging_config)
        
        custom_sentences = [
            "人工智能改变世界",
            "机器学习是人工智能的分支",
            "深度学习是机器学习的一种方法",
            "神经网络模拟人脑结构",
            "自然语言处理让机器理解语言",
            "计算机视觉让机器看懂图像",
            "强化学习通过试错来学习",
            "数据是训练模型的基础",
            "算法决定模型的性能",
            "算力支撑大规模训练"
        ]
        custom_corpus = [list(s) for s in custom_sentences]
        
        train_corpus, test_corpus = split_corpus(custom_corpus)
        
        model = NGramModel(
            model_config=ModelConfig(n=2),
            logger=logger
        )
        model.train(train_corpus)
        
        assert model._is_trained is True
        
        next_word, prob = model.predict_next(["人", "工"])
        assert isinstance(next_word, str)
        
        generated = model.generate_text(max_length=10)
        assert isinstance(generated, str)
        
        perplexity = model.calculate_perplexity(test_corpus)
        assert perplexity > 0

    def test_pipeline_with_english_corpus(self, logging_config):
        """测试英文语料库的全流程"""
        logger = setup_logging(logging_config)
        
        english_corpus = [
            list("hello world"),
            list("good morning"),
            list("how are you"),
            list("nice to meet you"),
            list("thank you very much"),
            list("have a nice day"),
            list("see you later"),
            list("goodbye everyone"),
        ]
        
        train_corpus, test_corpus = split_corpus(english_corpus)
        
        model = NGramModel(
            model_config=ModelConfig(n=2),
            logger=logger
        )
        model.train(train_corpus)
        
        assert model._is_trained is True
        
        generated = model.generate_text(max_length=10)
        assert isinstance(generated, str)


class TestPipelineNoErrors:
    """无报错流程验证测试类"""

    def test_pipeline_no_errors_default_config(self, large_corpus, logging_config):
        """验证默认配置全流程无报错"""
        logger = setup_logging(logging_config)
        
        train_corpus, test_corpus = split_corpus(large_corpus)
        
        model = NGramModel(logger=logger)
        model.train(train_corpus)
        
        model.predict_next(["今", "天"])
        model.generate_text(max_length=10)
        model.calculate_perplexity(test_corpus)
        model.get_model_info()

    def test_pipeline_no_errors_custom_config(self, large_corpus, logging_config):
        """验证自定义配置全流程无报错"""
        logger = setup_logging(logging_config)
        
        train_corpus, test_corpus = split_corpus(large_corpus)
        
        model_config = ModelConfig(n=3, smoothing=SmoothingMethod.ADD_K, smoothing_k=0.5)
        generation_config = GenerationConfig(
            max_length=20,
            sampling_strategy=SamplingStrategy.GREEDY,
            temperature=0.8
        )
        data_config = DataConfig(train_ratio=0.7, random_seed=123)
        
        model = NGramModel(
            model_config=model_config,
            generation_config=generation_config,
            data_config=data_config,
            logger=logger
        )
        model.train(train_corpus)
        
        model.predict_next(["今", "天", "天"])
        model.generate_text(seed=["今"], max_length=15)
        model.calculate_perplexity(test_corpus)
        model.get_model_info()


class TestPipelineOutputReasonable:
    """输出结果合理性验证测试类"""

    def test_generated_text_reasonable_length(self, large_corpus, logging_config):
        """验证生成文本长度合理"""
        logger = setup_logging(logging_config)
        
        train_corpus, _ = split_corpus(large_corpus)
        
        model = NGramModel(
            model_config=ModelConfig(n=2),
            generation_config=GenerationConfig(max_length=20),
            logger=logger
        )
        model.train(train_corpus)
        
        for max_len in [5, 10, 15, 20]:
            generated = model.generate_text(max_length=max_len)
            assert len(generated) <= max_len

    def test_perplexity_reasonable_value(self, large_corpus, logging_config):
        """验证困惑度数值合理"""
        logger = setup_logging(logging_config)
        
        train_corpus, test_corpus = split_corpus(large_corpus)
        
        model = NGramModel(
            model_config=ModelConfig(n=2),
            logger=logger
        )
        model.train(train_corpus)
        
        perplexity = model.calculate_perplexity(test_corpus)
        
        assert 1 < perplexity < 100000
        assert not math.isnan(perplexity)
        assert not math.isinf(perplexity)

    def test_probability_distribution_valid(self, large_corpus, logging_config):
        """验证概率分布有效"""
        logger = setup_logging(logging_config)
        
        train_corpus, _ = split_corpus(large_corpus)
        
        model = NGramModel(
            model_config=ModelConfig(n=2),
            logger=logger
        )
        model.train(train_corpus)
        
        context = ("今",)
        total_prob = 0
        
        for word in model.vocab:
            prob = model._get_probability(word, context)
            total_prob += prob
        
        assert abs(total_prob - 1.0) < 0.1


class TestPipelineReproducibility:
    """可重现性测试类"""

    def test_pipeline_reproducible_with_seed(self, large_corpus, logging_config):
        """验证相同随机种子产生相同结果"""
        import random
        logger = setup_logging(logging_config)
        
        random.seed(42)
        train1, test1 = split_corpus(large_corpus)
        
        random.seed(42)
        train2, test2 = split_corpus(large_corpus)
        
        assert train1 == train2
        assert test1 == test2

    def test_greedy_generation_reproducible(self, large_corpus, logging_config):
        """验证贪婪采样生成可重现"""
        logger = setup_logging(logging_config)
        
        train_corpus, _ = split_corpus(large_corpus)
        
        generation_config = GenerationConfig(
            sampling_strategy=SamplingStrategy.GREEDY,
            max_length=10
        )
        model = NGramModel(
            model_config=ModelConfig(n=2),
            generation_config=generation_config,
            logger=logger
        )
        model.train(train_corpus)
        
        seed = ["今", "天"]
        generated1 = model.generate_text(seed=seed, max_length=10)
        generated2 = model.generate_text(seed=seed, max_length=10)
        
        assert generated1 == generated2


class TestPipelineEdgeCases:
    """边界场景集成测试类"""

    def test_pipeline_small_corpus(self, logging_config):
        """测试小型语料库流程"""
        logger = setup_logging(logging_config)
        
        small_corpus = [
            list("今天天气好"),
            list("明天会下雨"),
        ]
        
        train_corpus, test_corpus = split_corpus(small_corpus)
        
        model = NGramModel(
            model_config=ModelConfig(n=2),
            logger=logger
        )
        model.train(train_corpus)
        
        assert model._is_trained is True

    def test_pipeline_single_sentence_corpus(self, logging_config):
        """测试单句语料库流程"""
        logger = setup_logging(logging_config)
        
        single_corpus = [list("今天天气很好")]
        
        model = NGramModel(
            model_config=ModelConfig(n=2),
            logger=logger
        )
        model.train(single_corpus)
        
        assert model._is_trained is True
        
        generated = model.generate_text(max_length=5)
        assert isinstance(generated, str)

    def test_pipeline_long_sentences(self, logging_config):
        """测试长句子语料库流程"""
        logger = setup_logging(logging_config)
        
        long_corpus = [
            list("这是一个非常非常长的句子用来测试模型处理长句子的能力"),
            list("另一个同样非常非常长的句子用来增加语料库的多样性"),
        ]
        
        train_corpus, test_corpus = split_corpus(long_corpus)
        
        model = NGramModel(
            model_config=ModelConfig(n=2),
            logger=logger
        )
        model.train(train_corpus)
        
        assert model._is_trained is True
