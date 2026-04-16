#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pytest 全局 Fixtures

提供测试所需的公共资源，包括语料库、模型实例、配置对象等
"""

import pytest
import random
from typing import List

import sys
sys.path.insert(0, r'd:\sanqi\gram\kimi\N-Gram')

from config import (
    ModelConfig,
    GenerationConfig,
    DataConfig,
    LoggingConfig,
    CorpusConfig,
    SmoothingMethod,
    SamplingStrategy
)
from utils import setup_logging
from ngram_model import NGramModel


@pytest.fixture(scope="session")
def small_corpus() -> List[List[str]]:
    """
    小型测试语料库 fixture

    包含 8 个短句，用于快速单元测试

    Returns:
        分词后的语料库列表
    """
    return [
        list("今天天气很好"),
        list("明天会下雨"),
        list("天气真不错"),
        list("今天出去玩"),
        list("明天要上班"),
        list("后天去旅行"),
        list("昨天下雨了"),
        list("前天天气好"),
    ]


@pytest.fixture(scope="session")
def medium_corpus() -> List[List[str]]:
    """
    中型测试语料库 fixture

    包含 20 个句子，用于中等规模的测试

    Returns:
        分词后的语料库列表
    """
    sentences = [
        "今天天气真好",
        "阳光明媚适合外出",
        "天空湛蓝没有云朵",
        "气温适宜非常舒服",
        "微风拂面感觉很棒",
        "天气预报说会下雨",
        "记得带伞出门",
        "雨后空气清新",
        "彩虹出现在天边",
        "乌云密布快要下雨了",
        "早上好你吃了吗",
        "我刚吃完早餐",
        "今天工作很忙",
        "会议持续到下午",
        "午饭吃什么好呢",
        "附近有新餐厅",
        "一起去尝尝吧",
        "这部电影很好看",
        "周末有什么安排",
        "打算去公园散步",
    ]
    return [list(s) for s in sentences]


@pytest.fixture(scope="function")
def synthetic_large_corpus() -> List[List[str]]:
    """
    合成大型语料库 fixture（function 级，确保每次测试独立）

    模拟真实场景，包含 100 个句子，用于集成测试

    Returns:
        分词后的语料库列表
    """
    random.seed(42)
    templates = [
        "今天天气{}",
        "明天会{}",
        "后天要去{}",
        "昨天{}",
        "周末打算{}",
        "早上{}",
        "晚上{}",
        "中午{}",
        "最近{}",
        "明年{}",
    ]
    endings = [
        "很好", "不错", "晴朗", "下雨", "阴天",
        "出去玩", "上班", "学习", "休息", "运动",
        "看电影", "吃饭", "购物", "旅行", "聚会",
        "很开心", "有点累", "很充实", "很无聊", "很忙碌",
    ]

    corpus = []
    for i in range(100):
        template = templates[i % len(templates)]
        ending = endings[i % len(endings)]
        if "{}" in template:
            sentence = template.format(ending)
        else:
            sentence = template + ending
        corpus.append(list(sentence))

    return corpus


@pytest.fixture(scope="function")
def trained_bigram_model(small_corpus) -> NGramModel:
    """
    预训练的 2-Gram 模型 fixture

    使用 Add-1 平滑训练，可直接用于预测/生成/评估测试

    Args:
        small_corpus: 小型测试语料库

    Returns:
        训练好的 NGramModel 实例
    """
    model_config = ModelConfig(n=2, smoothing=SmoothingMethod.ADD_ONE)
    generation_config = GenerationConfig(max_length=10)
    logging_config = LoggingConfig(level="WARNING")
    logger = setup_logging(logging_config)

    model = NGramModel(
        model_config=model_config,
        generation_config=generation_config,
        logger=logger
    )
    model.train(small_corpus)
    return model


@pytest.fixture(scope="function")
def trained_trigram_model(medium_corpus) -> NGramModel:
    """
    预训练的 3-Gram 模型 fixture

    使用 Add-1 平滑训练

    Args:
        medium_corpus: 中型测试语料库

    Returns:
        训练好的 NGramModel 实例
    """
    model_config = ModelConfig(n=3, smoothing=SmoothingMethod.ADD_ONE)
    generation_config = GenerationConfig(max_length=10)
    logging_config = LoggingConfig(level="WARNING")
    logger = setup_logging(logging_config)

    model = NGramModel(
        model_config=model_config,
        generation_config=generation_config,
        logger=logger
    )
    model.train(medium_corpus)
    return model


@pytest.fixture(scope="session")
def default_model_config() -> ModelConfig:
    """默认模型配置 fixture"""
    return ModelConfig()


@pytest.fixture(scope="session")
def default_generation_config() -> GenerationConfig:
    """默认生成配置 fixture"""
    return GenerationConfig()


@pytest.fixture(scope="session")
def default_data_config() -> DataConfig:
    """默认数据配置 fixture"""
    return DataConfig()


@pytest.fixture(scope="session")
def default_logging_config() -> LoggingConfig:
    """默认日志配置 fixture（WARNING 级别，减少测试输出）"""
    return LoggingConfig(level="WARNING")


@pytest.fixture(scope="session")
def corpus_config() -> CorpusConfig:
    """语料库配置 fixture"""
    return CorpusConfig()


@pytest.fixture(scope="session")
def add_k_model_config() -> ModelConfig:
    """Add-k 平滑模型配置 fixture"""
    return ModelConfig(n=2, smoothing=SmoothingMethod.ADD_K, smoothing_k=0.5)


@pytest.fixture(scope="session")
def kneser_ney_model_config() -> ModelConfig:
    """Kneser-Ney 平滑模型配置 fixture"""
    return ModelConfig(n=2, smoothing=SmoothingMethod.KNESER_NEY)


@pytest.fixture(scope="session")
def greedy_generation_config() -> GenerationConfig:
    """贪婪采样生成配置 fixture"""
    return GenerationConfig(sampling_strategy=SamplingStrategy.GREEDY, max_length=10)


@pytest.fixture(scope="session")
def weighted_random_generation_config() -> GenerationConfig:
    """加权随机采样生成配置 fixture"""
    return GenerationConfig(
        sampling_strategy=SamplingStrategy.WEIGHTED_RANDOM,
        max_length=10,
        temperature=1.0
    )


@pytest.fixture(scope="function")
def logger(default_logging_config):
    """日志记录器 fixture"""
    return setup_logging(default_logging_config)


@pytest.fixture(autouse=True)
def reset_random_seed():
    """
    自动使用的 fixture，在每个测试前重置随机种子

    确保测试结果的可重复性
    """
    random.seed(42)
    yield
