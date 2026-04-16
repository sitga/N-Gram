#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
端到端集成测试

测试完整流程：生成语料→划分数据集→训练模型→预测下一个词→生成文本→计算困惑度
覆盖不同 N 值、平滑方法、采样策略的组合
"""

import pytest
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
from utils import (
    generate_corpus,
    split_corpus,
    setup_logging,
    get_corpus_stats,
)
from ngram_model import NGramModel


class TestFullPipeline:
    """完整流程集成测试"""

    def test_full_pipeline_basic(self, synthetic_large_corpus):
        """
        测试基本完整流程

        流程：生成语料→划分数据集→训练模型→预测下一个词→生成文本→计算困惑度
        """
        # 1. 使用 fixture 提供的合成语料库
        corpus = synthetic_large_corpus
        stats = get_corpus_stats(corpus)
        assert stats["total_sentences"] == 100

        # 2. 划分数据集
        data_config = DataConfig(train_ratio=0.8, random_seed=42)
        train_corpus, test_corpus = split_corpus(corpus, data_config=data_config)
        assert len(train_corpus) > 0
        assert len(test_corpus) > 0
        assert len(train_corpus) + len(test_corpus) == 100

        # 3. 创建并训练模型
        logging_config = LoggingConfig(level="WARNING")
        logger = setup_logging(logging_config)
        model_config = ModelConfig(n=2, smoothing=SmoothingMethod.ADD_ONE)
        generation_config = GenerationConfig(max_length=15)

        model = NGramModel(
            model_config=model_config,
            generation_config=generation_config,
            data_config=data_config,
            logger=logger
        )
        model.train(train_corpus)
        assert model._is_trained is True
        assert model.vocab_size > 0

        # 4. 预测下一个词
        next_word, prob = model.predict_next(["今", "天"])
        assert isinstance(next_word, str)
        assert isinstance(prob, float)
        assert 0 < prob <= 1

        # 5. 生成文本
        generated = model.generate_text(max_length=10)
        assert isinstance(generated, str)
        assert len(generated) <= 10

        # 6. 计算困惑度
        perplexity = model.calculate_perplexity(test_corpus)
        assert isinstance(perplexity, float)
        assert perplexity > 0

        # 7. 获取模型信息
        info = model.get_model_info()
        assert info["is_trained"] is True
        assert info["n"] == 2

    def test_full_pipeline_with_seed_generation(self, synthetic_large_corpus):
        """测试带种子的文本生成完整流程"""
        # 划分数据集
        train_corpus, test_corpus = split_corpus(synthetic_large_corpus)

        # 训练模型
        logging_config = LoggingConfig(level="WARNING")
        logger = setup_logging(logging_config)
        model = NGramModel(
            model_config=ModelConfig(n=2),
            generation_config=GenerationConfig(max_length=15),
            logger=logger
        )
        model.train(train_corpus)

        # 带种子生成
        seed = ["今", "天"]
        generated = model.generate_text(seed=seed, max_length=10)
        assert isinstance(generated, str)

        # 计算困惑度
        perplexity = model.calculate_perplexity(test_corpus)
        assert perplexity > 0


class TestDifferentNValues:
    """不同 N 值的全流程测试"""

    @pytest.mark.parametrize("n", [1, 2, 3])
    def test_pipeline_different_n_values(self, n, synthetic_large_corpus):
        """测试 N=1/2/3 的全流程可用性"""
        # 划分数据集
        train_corpus, test_corpus = split_corpus(synthetic_large_corpus)

        # 创建模型
        logging_config = LoggingConfig(level="WARNING")
        logger = setup_logging(logging_config)
        model_config = ModelConfig(n=n, smoothing=SmoothingMethod.ADD_ONE)
        generation_config = GenerationConfig(max_length=10)

        model = NGramModel(
            model_config=model_config,
            generation_config=generation_config,
            logger=logger
        )

        # 训练
        model.train(train_corpus)
        assert model.n == n

        # 预测
        context = ["今"] * (n - 1) if n > 1 else []
        next_word, prob = model.predict_next(context)
        assert isinstance(next_word, str)

        # 生成
        generated = model.generate_text(max_length=5)
        assert isinstance(generated, str)

        # 困惑度
        perplexity = model.calculate_perplexity(test_corpus)
        assert perplexity > 0


class TestDifferentSmoothingMethods:
    """不同平滑方法的全流程测试"""

    def test_pipeline_add_one_smoothing(self, synthetic_large_corpus):
        """测试 Add-1 平滑全流程"""
        train_corpus, test_corpus = split_corpus(synthetic_large_corpus)

        logging_config = LoggingConfig(level="WARNING")
        logger = setup_logging(logging_config)
        model = NGramModel(
            model_config=ModelConfig(n=2, smoothing=SmoothingMethod.ADD_ONE),
            logger=logger
        )
        model.train(train_corpus)

        generated = model.generate_text(max_length=5)
        assert isinstance(generated, str)

        perplexity = model.calculate_perplexity(test_corpus)
        assert perplexity > 0

    def test_pipeline_add_k_smoothing(self, synthetic_large_corpus):
        """测试 Add-k 平滑全流程"""
        train_corpus, test_corpus = split_corpus(synthetic_large_corpus)

        logging_config = LoggingConfig(level="WARNING")
        logger = setup_logging(logging_config)
        model = NGramModel(
            model_config=ModelConfig(n=2, smoothing=SmoothingMethod.ADD_K, smoothing_k=0.5),
            logger=logger
        )
        model.train(train_corpus)

        generated = model.generate_text(max_length=5)
        assert isinstance(generated, str)

        perplexity = model.calculate_perplexity(test_corpus)
        assert perplexity > 0

    def test_pipeline_kneser_ney_smoothing(self, synthetic_large_corpus):
        """测试 Kneser-Ney 平滑全流程"""
        train_corpus, test_corpus = split_corpus(synthetic_large_corpus)

        logging_config = LoggingConfig(level="WARNING")
        logger = setup_logging(logging_config)
        model = NGramModel(
            model_config=ModelConfig(n=2, smoothing=SmoothingMethod.KNESER_NEY),
            logger=logger
        )
        model.train(train_corpus)

        generated = model.generate_text(max_length=5)
        assert isinstance(generated, str)

        perplexity = model.calculate_perplexity(test_corpus)
        assert perplexity > 0


class TestDifferentSamplingStrategies:
    """不同采样策略的全流程测试"""

    def test_pipeline_weighted_random_sampling(self, synthetic_large_corpus):
        """测试加权随机采样全流程"""
        train_corpus, test_corpus = split_corpus(synthetic_large_corpus)

        logging_config = LoggingConfig(level="WARNING")
        logger = setup_logging(logging_config)
        model = NGramModel(
            model_config=ModelConfig(n=2),
            generation_config=GenerationConfig(
                sampling_strategy=SamplingStrategy.WEIGHTED_RANDOM,
                max_length=10
            ),
            logger=logger
        )
        model.train(train_corpus)

        # 多次生成验证随机性
        generated_texts = []
        for _ in range(3):
            generated = model.generate_text(max_length=5)
            generated_texts.append(generated)
            assert isinstance(generated, str)

        perplexity = model.calculate_perplexity(test_corpus)
        assert perplexity > 0

    def test_pipeline_greedy_sampling(self, synthetic_large_corpus):
        """测试贪婪采样全流程"""
        train_corpus, test_corpus = split_corpus(synthetic_large_corpus)

        logging_config = LoggingConfig(level="WARNING")
        logger = setup_logging(logging_config)
        model = NGramModel(
            model_config=ModelConfig(n=2),
            generation_config=GenerationConfig(
                sampling_strategy=SamplingStrategy.GREEDY,
                max_length=10
            ),
            logger=logger
        )
        model.train(train_corpus)

        generated = model.generate_text(max_length=5)
        assert isinstance(generated, str)

        perplexity = model.calculate_perplexity(test_corpus)
        assert perplexity > 0


class TestCustomCorpus:
    """自定义语料库全流程测试"""

    def test_custom_corpus_full_pipeline(self):
        """测试自定义语料库的全流程适配性"""
        # 自定义语料库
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
            "算力支撑大规模训练",
            "模型需要大量数据",
            "训练需要计算资源",
            "预测基于概率统计",
            "生成创造新的内容",
            "评估衡量模型效果",
        ]
        corpus = [list(s) for s in custom_sentences]

        # 划分数据集
        train_corpus, test_corpus = split_corpus(corpus)

        # 训练模型
        logging_config = LoggingConfig(level="WARNING")
        logger = setup_logging(logging_config)
        model = NGramModel(
            model_config=ModelConfig(n=2),
            generation_config=GenerationConfig(max_length=10),
            logger=logger
        )
        model.train(train_corpus)

        # 预测下一个词
        test_contexts = [["人", "工"], ["机", "器"], ["学", "习"]]
        for context in test_contexts:
            next_word, prob = model.predict_next(context)
            assert isinstance(next_word, str)
            assert 0 < prob <= 1

        # 生成文本
        for _ in range(5):
            generated = model.generate_text(max_length=8)
            assert isinstance(generated, str)

        # 计算困惑度
        perplexity = model.calculate_perplexity(test_corpus)
        assert perplexity > 0

    def test_custom_corpus_with_domain_specific_content(self):
        """测试领域特定内容的自定义语料库"""
        # 科技领域语料
        tech_sentences = [
            "Python是编程语言",
            "Java用于企业开发",
            "JavaScript运行在浏览器",
            "Go语言适合并发编程",
            "Rust注重内存安全",
            "C语言性能高效",
            "C++支持面向对象",
            "Swift用于iOS开发",
            "Kotlin是Android首选",
            "TypeScript添加了类型",
        ]
        corpus = [list(s) for s in tech_sentences]

        train_corpus, test_corpus = split_corpus(corpus)

        logging_config = LoggingConfig(level="WARNING")
        logger = setup_logging(logging_config)
        model = NGramModel(
            model_config=ModelConfig(n=2),
            logger=logger
        )
        model.train(train_corpus)

        # 验证模型能够学习领域特征
        info = model.get_model_info()
        assert info["is_trained"] is True
        assert info["vocab_size"] > 0

        # 生成文本
        generated = model.generate_text(max_length=10)
        assert isinstance(generated, str)

        # 困惑度
        perplexity = model.calculate_perplexity(test_corpus)
        assert perplexity > 0


class TestPipelineOutputValidation:
    """全流程输出结果验证"""

    def test_generated_text_reasonable_length(self, synthetic_large_corpus):
        """验证生成文本长度合理"""
        train_corpus, _ = split_corpus(synthetic_large_corpus)

        logging_config = LoggingConfig(level="WARNING")
        logger = setup_logging(logging_config)
        model = NGramModel(
            model_config=ModelConfig(n=2),
            generation_config=GenerationConfig(max_length=20),
            logger=logger
        )
        model.train(train_corpus)

        # 测试不同长度限制
        for max_len in [5, 10, 15, 20]:
            generated = model.generate_text(max_length=max_len)
            assert len(generated) <= max_len

    def test_perplexity_reasonable_range(self, synthetic_large_corpus):
        """验证困惑度数值在合理范围"""
        train_corpus, test_corpus = split_corpus(synthetic_large_corpus)

        logging_config = LoggingConfig(level="WARNING")
        logger = setup_logging(logging_config)

        # 测试不同 N 值的困惑度
        for n in [1, 2, 3]:
            model = NGramModel(
                model_config=ModelConfig(n=n),
                logger=logger
            )
            model.train(train_corpus)

            perplexity = model.calculate_perplexity(test_corpus)
            # 困惑度应该大于 1（随机猜测的困惑度等于词汇表大小）
            assert perplexity > 0
            # 困惑度不应该过大（相对于词汇表大小）
            assert perplexity < model.vocab_size * 10

    def test_prediction_probability_sum_approx_one(self, synthetic_large_corpus):
        """验证预测概率分布近似归一化"""
        train_corpus, _ = split_corpus(synthetic_large_corpus)

        logging_config = LoggingConfig(level="WARNING")
        logger = setup_logging(logging_config)
        model = NGramModel(
            model_config=ModelConfig(n=2),
            logger=logger
        )
        model.train(train_corpus)

        # 计算给定上下文下所有词的概率和
        context = ("今",)
        prob_sum = sum(
            model._get_probability(word, context)
            for word in model.vocab
        )

        # 概率和应该近似等于 1（由于浮点精度，允许小误差）
        assert 0.99 <= prob_sum <= 1.01


class TestPipelineNoErrors:
    """全流程无报错测试"""

    def test_complete_pipeline_no_exceptions(self, synthetic_large_corpus):
        """验证全流程无异常抛出"""
        try:
            # 划分数据
            train_corpus, test_corpus = split_corpus(synthetic_large_corpus)

            # 配置
            logging_config = LoggingConfig(level="WARNING")
            logger = setup_logging(logging_config)

            # 创建模型
            model = NGramModel(
                model_config=ModelConfig(n=2, smoothing=SmoothingMethod.ADD_ONE),
                generation_config=GenerationConfig(
                    sampling_strategy=SamplingStrategy.WEIGHTED_RANDOM,
                    max_length=10
                ),
                logger=logger
            )

            # 训练
            model.train(train_corpus)

            # 预测
            next_word, prob = model.predict_next(["今", "天"])

            # 生成
            generated = model.generate_text(max_length=5)

            # 困惑度
            perplexity = model.calculate_perplexity(test_corpus)

            # 模型信息
            info = model.get_model_info()

            # 如果执行到这里，说明没有异常
            assert True

        except Exception as e:
            pytest.fail(f"全流程不应抛出异常，但抛出了: {type(e).__name__}: {e}")

    @pytest.mark.parametrize("n", [1, 2, 3])
    @pytest.mark.parametrize("smoothing", [
        SmoothingMethod.ADD_ONE,
        SmoothingMethod.ADD_K,
    ])
    @pytest.mark.parametrize("sampling", [
        SamplingStrategy.WEIGHTED_RANDOM,
        SamplingStrategy.GREEDY,
    ])
    def test_all_combinations_no_errors(self, n, smoothing, sampling, synthetic_large_corpus):
        """测试所有配置组合无报错"""
        try:
            train_corpus, test_corpus = split_corpus(synthetic_large_corpus)

            logging_config = LoggingConfig(level="WARNING")
            logger = setup_logging(logging_config)

            if smoothing == SmoothingMethod.ADD_K:
                model_config = ModelConfig(n=n, smoothing=smoothing, smoothing_k=0.5)
            else:
                model_config = ModelConfig(n=n, smoothing=smoothing)

            generation_config = GenerationConfig(sampling_strategy=sampling, max_length=5)

            model = NGramModel(
                model_config=model_config,
                generation_config=generation_config,
                logger=logger
            )

            model.train(train_corpus)
            context = ["今"] * (n - 1) if n > 1 else []
            model.predict_next(context)
            model.generate_text(max_length=3)
            model.calculate_perplexity(test_corpus)

            assert True

        except Exception as e:
            pytest.fail(f"配置组合 (n={n}, smoothing={smoothing}, sampling={sampling}) "
                       f"不应抛出异常，但抛出了: {type(e).__name__}: {e}")
