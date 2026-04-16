#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pytest 公共 fixtures
"""

import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    ModelConfig,
    GenerationConfig,
    DataConfig,
    LoggingConfig,
    CorpusConfig,
    SmoothingMethod,
    SamplingStrategy,
    DEFAULT_DATA_CONFIG,
    DEFAULT_LOGGING_CONFIG
)
from utils import generate_corpus, setup_logging
from ngram_model import NGramModel


@pytest.fixture(scope="function")
def small_corpus():
    """小型测试语料库 fixture (5个短句)"""
    return [
        list("今天天气很好"),
        list("明天会下雨"),
        list("天气真不错"),
        list("今天出去玩"),
        list("明天要上班")
    ]


@pytest.fixture(scope="module")
def large_corpus():
    """合成大型语料库 fixture (用于集成测试)"""
    return generate_corpus()


@pytest.fixture(scope="module")
def trained_bigram_model():
    """预训练的 2-Gram 模型 fixture"""
    logger = setup_logging(LoggingConfig(level="WARNING"))
    corpus = generate_corpus()
    model = NGramModel(
        model_config=ModelConfig(n=2),
        logger=logger
    )
    model.train(corpus)
    return model


@pytest.fixture(scope="function")
def base_model_config():
    """基础模型配置实例 fixture"""
    return ModelConfig(n=2)


@pytest.fixture(scope="function")
def base_generation_config():
    """基础生成配置实例 fixture"""
    return GenerationConfig(max_length=20)


@pytest.fixture(scope="function")
def base_data_config():
    """基础数据配置实例 fixture"""
    return DataConfig(train_ratio=0.8)


@pytest.fixture(scope="function")
def base_logging_config():
    """基础日志配置实例 fixture"""
    return LoggingConfig(level="INFO")


@pytest.fixture(scope="function")
def untrained_model():
    """未训练的模型 fixture"""
    logger = setup_logging(LoggingConfig(level="WARNING"))
    return NGramModel(
        model_config=ModelConfig(n=2),
        logger=logger
    )


@pytest.fixture(scope="function")
def add_k_config():
    """Add-k 平滑配置 fixture"""
    return ModelConfig(
        n=2,
        smoothing=SmoothingMethod.ADD_K,
        smoothing_k=0.5
    )


@pytest.fixture(scope="function")
def greedy_sampling_config():
    """贪婪采样配置 fixture"""
    return GenerationConfig(
        sampling_strategy=SamplingStrategy.GREEDY,
        max_length=10
    )
