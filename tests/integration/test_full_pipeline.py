#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
端到端集成测试
"""

import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from config import (
    ModelConfig,
    GenerationConfig,
    DataConfig,
    LoggingConfig,
    CorpusConfig,
    SmoothingMethod,
    SamplingStrategy
)
from utils import (
    generate_corpus,
    split_corpus,
    validate_corpus,
    tokenize_text,
    detokenize_text,
    get_corpus_stats,
    setup_logging
)
from ngram_model import NGramModel


class TestFullPipeline:
    """完整流程集成测试类"""

    def test_complete_workflow(self):
        """测试完整执行全流程"""
        logger = setup_logging(LoggingConfig(level="WARNING"))

        corpus = generate_corpus()
        validate_corpus(corpus)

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
        assert model.vocab_size > 0

        next_word, prob = model.predict_next(["今", "天"])
        assert isinstance(next_word, str)
        assert 0 < prob <= 1

        generated = model.generate_text(max_length=10)
        assert isinstance(generated, str)
        assert len(generated) <= 10

        perplexity = model.calculate_perplexity(test_corpus)
        assert isinstance(perplexity, float)
        assert perplexity > 0

        info = model.get_model_info()
        assert info["is_trained"] is True
        assert info["vocab_size"] > 0

    def test_different_n_values_pipeline(self):
        """测试不同 N 值的全流程可用性"""
        logger = setup_logging(LoggingConfig(level="WARNING"))
        corpus = generate_corpus()
        train_corpus, test_corpus = split_corpus(corpus)

        for n in [1, 2, 3]:
            model_config = ModelConfig(n=n)
            model = NGramModel(model_config=model_config, logger=logger)
            model.train(train_corpus)

            assert model._is_trained is True

            context = ["天"] * (n - 1)
            next_word, prob = model.predict_next(context)
            assert isinstance(next_word, str)

            generated = model.generate_text(max_length=5)
            assert isinstance(generated, str)

            perplexity = model.calculate_perplexity(test_corpus)
            assert perplexity > 0

    def test_different_smoothing_methods_pipeline(self):
        """测试不同平滑方法的全流程可用性"""
        logger = setup_logging(LoggingConfig(level="WARNING"))
        corpus = generate_corpus()
        train_corpus, test_corpus = split_corpus(corpus)

        smoothing_configs = [
            (SmoothingMethod.ADD_ONE, None),
            (SmoothingMethod.ADD_K, 0.1),
            (SmoothingMethod.ADD_K, 0.5),
            (SmoothingMethod.ADD_K, 1.0),
            (SmoothingMethod.KNESER_NEY, None),
        ]

        for method, k in smoothing_configs:
            if k is not None:
                model_config = ModelConfig(n=2, smoothing=method, smoothing_k=k)
            else:
                model_config = ModelConfig(n=2, smoothing=method)

            model = NGramModel(model_config=model_config, logger=logger)
            model.train(train_corpus)

            assert model._is_trained is True

            next_word, prob = model.predict_next(["今", "天"])
            assert isinstance(next_word, str)
            assert 0 < prob <= 1

            generated = model.generate_text(max_length=5)
            assert isinstance(generated, str)

            perplexity = model.calculate_perplexity(test_corpus)
            assert perplexity > 0

    def test_different_sampling_strategies_pipeline(self):
        """测试不同采样策略的全流程可用性"""
        logger = setup_logging(LoggingConfig(level="WARNING"))
        corpus = generate_corpus()
        train_corpus, _ = split_corpus(corpus)

        strategies = [
            SamplingStrategy.WEIGHTED_RANDOM,
            SamplingStrategy.GREEDY,
            SamplingStrategy.BEAM_SEARCH,
        ]

        temperatures = [0.3, 0.7, 1.0, 1.5]

        for strategy in strategies:
            for temp in temperatures:
                generation_config = GenerationConfig(
                    sampling_strategy=strategy,
                    temperature=temp,
                    max_length=10
                )
                model = NGramModel(generation_config=generation_config, logger=logger)
                model.train(train_corpus)

                generated = model.generate_text(max_length=5)
                assert isinstance(generated, str)

    def test_custom_corpus_pipeline(self):
        """测试自定义语料库的全流程适配性"""
        logger = setup_logging(LoggingConfig(level="WARNING"))

        custom_sentences = [
            "春眠不觉晓",
            "处处闻啼鸟",
            "夜来风雨声",
            "花落知多少",
            "床前明月光",
            "疑是地上霜",
            "举头望明月",
            "低头思故乡"
        ]

        custom_config = CorpusConfig(sentences=custom_sentences)
        corpus = generate_corpus(corpus_config=custom_config)

        assert len(corpus) == len(custom_sentences)

        train_corpus, test_corpus = split_corpus(corpus)

        model = NGramModel(logger=logger)
        model.train(train_corpus)

        assert model._is_trained is True

        next_word, prob = model.predict_next(["明", "月"])
        assert isinstance(next_word, str)

        generated = model.generate_text(seed=["明", "月"], max_length=10)
        assert isinstance(generated, str)

        perplexity = model.calculate_perplexity(test_corpus)
        assert perplexity > 0

    def test_seeded_generation_consistency(self):
        """测试带种子生成的一致性"""
        logger = setup_logging(LoggingConfig(level="WARNING"))
        corpus = generate_corpus()
        train_corpus, _ = split_corpus(corpus)

        generation_config = GenerationConfig(
            sampling_strategy=SamplingStrategy.GREEDY,
            max_length=10
        )
        model = NGramModel(generation_config=generation_config, logger=logger)
        model.train(train_corpus)

        seed = ["今", "天"]
        generated1 = model.generate_text(seed=seed, max_length=8)
        generated2 = model.generate_text(seed=seed, max_length=8)

        assert generated1 == generated2

    def test_corpus_stats_integration(self):
        """测试语料库统计集成"""
        corpus = generate_corpus()
        stats = get_corpus_stats(corpus)

        assert stats["total_sentences"] > 0
        assert stats["total_words"] > 0
        assert stats["avg_sentence_length"] > 0
        assert stats["vocab_size"] > 0

        train_corpus, test_corpus = split_corpus(corpus)
        train_stats = get_corpus_stats(train_corpus)
        test_stats = get_corpus_stats(test_corpus)

        assert train_stats["total_sentences"] + test_stats["total_sentences"] == stats["total_sentences"]

    def test_tokenize_detokenize_integration(self):
        """测试分词还原集成"""
        test_texts = [
            "今天天气真好",
            "明天会下雨吗",
            "春天来了花儿都开了",
            "这是一个测试句子"
        ]

        for text in test_texts:
            tokens = tokenize_text(text)
            restored = detokenize_text(tokens)
            assert restored == text

    def test_multiple_train_calls(self):
        """测试多次训练调用"""
        logger = setup_logging(LoggingConfig(level="WARNING"))
        corpus1 = generate_corpus(CorpusConfig(sentences=["天气真好", "今天很开心"]))
        corpus2 = generate_corpus(CorpusConfig(sentences=["明天会更好", "努力工作加油"]))

        model = NGramModel(logger=logger)

        model.train(corpus1)
        vocab_size1 = model.vocab_size

        model.train(corpus2)
        vocab_size2 = model.vocab_size

        assert model._is_trained is True
        assert vocab_size2 >= vocab_size1

    def test_model_info_consistency(self):
        """测试模型信息一致性"""
        logger = setup_logging(LoggingConfig(level="WARNING"))
        corpus = generate_corpus()
        train_corpus, _ = split_corpus(corpus)

        model = NGramModel(logger=logger)
        info_before = model.get_model_info()
        assert info_before["is_trained"] is False
        assert info_before["vocab_size"] == 0

        model.train(train_corpus)
        info_after = model.get_model_info()
        assert info_after["is_trained"] is True
        assert info_after["vocab_size"] > 0
        assert info_after["total_tokens"] > 0
        assert info_after["ngram_count"] > 0
        assert info_after["context_count"] > 0

    def test_perplexity_with_different_test_sets(self):
        """测试不同测试集的困惑度计算"""
        logger = setup_logging(LoggingConfig(level="WARNING"))
        corpus = generate_corpus()
        train_corpus, _ = split_corpus(corpus)

        model = NGramModel(logger=logger)
        model.train(train_corpus)

        test_sets = [
            train_corpus[:5],
            train_corpus[5:10],
            [list("测试句子一"), list("测试句子二")],
        ]

        for test_set in test_sets:
            perplexity = model.calculate_perplexity(test_set)
            assert isinstance(perplexity, float)
            assert perplexity > 0

    def test_full_workflow_no_errors(self):
        """验证全流程无报错"""
        try:
            corpus = generate_corpus()
            train_corpus, test_corpus = split_corpus(corpus)

            model = NGramModel()
            model.train(train_corpus)

            next_word, prob = model.predict_next(["今"])
            generated = model.generate_text(max_length=20)
            perplexity = model.calculate_perplexity(test_corpus)
            info = model.get_model_info()

            assert True
        except Exception as e:
            pytest.fail(f"全流程执行出现异常: {e}")
