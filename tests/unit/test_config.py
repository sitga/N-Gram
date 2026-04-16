#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
配置模块单元测试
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
    SamplingStrategy,
    DEFAULT_MODEL_CONFIG,
    DEFAULT_GENERATION_CONFIG,
    DEFAULT_DATA_CONFIG,
    DEFAULT_LOGGING_CONFIG,
    DEFAULT_CORPUS_CONFIG
)


class TestModelConfig:
    """ModelConfig 测试类"""

    def test_default_config(self):
        """测试默认配置正确性"""
        config = ModelConfig()
        assert config.n == 2
        assert config.smoothing == SmoothingMethod.ADD_ONE
        assert config.smoothing_k == 1.0

    def test_valid_n_values(self):
        """测试合法的 N 值"""
        for n in [1, 2, 3, 5, 10]:
            config = ModelConfig(n=n)
            assert config.n == n

    def test_invalid_n_value(self):
        """测试非法的 N 值"""
        with pytest.raises(ValueError, match="N-Gram 阶数 n 必须 >= 1"):
            ModelConfig(n=0)

        with pytest.raises(ValueError, match="N-Gram 阶数 n 必须 >= 1"):
            ModelConfig(n=-1)

    def test_valid_smoothing_k(self):
        """测试合法的 smoothing_k 值"""
        for k in [0.1, 0.5, 1.0, 2.0, 10.0]:
            config = ModelConfig(smoothing_k=k)
            assert config.smoothing_k == k

    def test_invalid_smoothing_k(self):
        """测试非法的 smoothing_k 值"""
        with pytest.raises(ValueError, match="平滑参数 k 必须 > 0"):
            ModelConfig(smoothing_k=0)

        with pytest.raises(ValueError, match="平滑参数 k 必须 > 0"):
            ModelConfig(smoothing_k=-0.5)


class TestGenerationConfig:
    """GenerationConfig 测试类"""

    def test_default_config(self):
        """测试默认配置正确性"""
        config = GenerationConfig()
        assert config.max_length == 20
        assert config.sampling_strategy == SamplingStrategy.WEIGHTED_RANDOM
        assert config.beam_width == 3
        assert config.temperature == 1.0

    def test_valid_max_length(self):
        """测试合法的 max_length 值"""
        for length in [1, 10, 50, 100]:
            config = GenerationConfig(max_length=length)
            assert config.max_length == length

    def test_invalid_max_length(self):
        """测试非法的 max_length 值"""
        with pytest.raises(ValueError, match="最大长度必须 >= 1"):
            GenerationConfig(max_length=0)

        with pytest.raises(ValueError, match="最大长度必须 >= 1"):
            GenerationConfig(max_length=-5)

    def test_valid_beam_width(self):
        """测试合法的 beam_width 值"""
        for width in [1, 3, 5, 10]:
            config = GenerationConfig(beam_width=width)
            assert config.beam_width == width

    def test_invalid_beam_width(self):
        """测试非法的 beam_width 值"""
        with pytest.raises(ValueError, match="束搜索宽度必须 >= 1"):
            GenerationConfig(beam_width=0)

        with pytest.raises(ValueError, match="束搜索宽度必须 >= 1"):
            GenerationConfig(beam_width=-1)

    def test_valid_temperature(self):
        """测试合法的 temperature 值"""
        for temp in [0.1, 0.5, 1.0, 2.0]:
            config = GenerationConfig(temperature=temp)
            assert config.temperature == temp

    def test_invalid_temperature(self):
        """测试非法的 temperature 值"""
        with pytest.raises(ValueError, match="温度参数必须 > 0"):
            GenerationConfig(temperature=0)

        with pytest.raises(ValueError, match="温度参数必须 > 0"):
            GenerationConfig(temperature=-0.5)


class TestDataConfig:
    """DataConfig 测试类"""

    def test_default_config(self):
        """测试默认配置正确性"""
        config = DataConfig()
        assert config.train_ratio == 0.8
        assert config.random_seed == 42
        assert config.start_token == "<START>"
        assert config.end_token == "<END>"

    def test_valid_train_ratio(self):
        """测试合法的 train_ratio 值"""
        for ratio in [0.1, 0.5, 0.7, 0.9, 0.99]:
            config = DataConfig(train_ratio=ratio)
            assert config.train_ratio == ratio

    def test_invalid_train_ratio(self):
        """测试非法的 train_ratio 值"""
        with pytest.raises(ValueError, match="训练集比例必须在 \\(0, 1\\) 之间"):
            DataConfig(train_ratio=0)

        with pytest.raises(ValueError, match="训练集比例必须在 \\(0, 1\\) 之间"):
            DataConfig(train_ratio=1.0)

        with pytest.raises(ValueError, match="训练集比例必须在 \\(0, 1\\) 之间"):
            DataConfig(train_ratio=-0.1)

        with pytest.raises(ValueError, match="训练集比例必须在 \\(0, 1\\) 之间"):
            DataConfig(train_ratio=1.1)


class TestLoggingConfig:
    """LoggingConfig 测试类"""

    def test_default_config(self):
        """测试默认配置正确性"""
        config = LoggingConfig()
        assert config.level == "INFO"
        assert config.format == "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        assert config.file_path is None
        assert config.console_output is True

    def test_valid_log_levels(self):
        """测试合法的日志级别"""
        for level in ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]:
            config = LoggingConfig(level=level)
            assert config.level == level

    def test_valid_log_levels_case_insensitive(self):
        """测试日志级别大小写不敏感"""
        for level in ["debug", "info", "warning", "error", "critical"]:
            config = LoggingConfig(level=level)
            assert config.level.upper() in ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]

    def test_invalid_log_level(self):
        """测试非法的日志级别"""
        with pytest.raises(ValueError, match="日志级别必须是"):
            LoggingConfig(level="INVALID")

        with pytest.raises(ValueError, match="日志级别必须是"):
            LoggingConfig(level="")


class TestCorpusConfig:
    """CorpusConfig 测试类"""

    def test_default_config(self):
        """测试默认配置正确性"""
        config = CorpusConfig()
        assert isinstance(config.sentences, list)
        assert len(config.sentences) > 0
        for sentence in config.sentences:
            assert isinstance(sentence, str)
            assert len(sentence) > 0

    def test_custom_sentences(self):
        """测试自定义语料库"""
        custom_sentences = ["测试句子1", "测试句子2", "测试句子3"]
        config = CorpusConfig(sentences=custom_sentences)
        assert config.sentences == custom_sentences
        assert len(config.sentences) == 3


class TestSmoothingMethod:
    """SmoothingMethod 枚举测试类"""

    def test_enum_values(self):
        """测试枚举取值合法性"""
        assert SmoothingMethod.ADD_ONE.value == "add_one"
        assert SmoothingMethod.ADD_K.value == "add_k"
        assert SmoothingMethod.KNESER_NEY.value == "kneser_ney"

    def test_enum_count(self):
        """测试枚举数量"""
        assert len(list(SmoothingMethod)) == 3

    def test_enum_iterable(self):
        """测试枚举可迭代"""
        methods = list(SmoothingMethod)
        assert SmoothingMethod.ADD_ONE in methods
        assert SmoothingMethod.ADD_K in methods
        assert SmoothingMethod.KNESER_NEY in methods


class TestSamplingStrategy:
    """SamplingStrategy 枚举测试类"""

    def test_enum_values(self):
        """测试枚举取值合法性"""
        assert SamplingStrategy.WEIGHTED_RANDOM.value == "weighted_random"
        assert SamplingStrategy.GREEDY.value == "greedy"
        assert SamplingStrategy.BEAM_SEARCH.value == "beam_search"

    def test_enum_count(self):
        """测试枚举数量"""
        assert len(list(SamplingStrategy)) == 3

    def test_enum_iterable(self):
        """测试枚举可迭代"""
        strategies = list(SamplingStrategy)
        assert SamplingStrategy.WEIGHTED_RANDOM in strategies
        assert SamplingStrategy.GREEDY in strategies
        assert SamplingStrategy.BEAM_SEARCH in strategies


class TestDefaultConfigs:
    """默认配置实例测试类"""

    def test_default_model_config(self):
        """测试默认模型配置实例"""
        assert isinstance(DEFAULT_MODEL_CONFIG, ModelConfig)
        assert DEFAULT_MODEL_CONFIG.n == 2

    def test_default_generation_config(self):
        """测试默认可生成配置实例"""
        assert isinstance(DEFAULT_GENERATION_CONFIG, GenerationConfig)
        assert DEFAULT_GENERATION_CONFIG.max_length == 20

    def test_default_data_config(self):
        """测试默认数据配置实例"""
        assert isinstance(DEFAULT_DATA_CONFIG, DataConfig)
        assert DEFAULT_DATA_CONFIG.train_ratio == 0.8

    def test_default_logging_config(self):
        """测试默认日志配置实例"""
        assert isinstance(DEFAULT_LOGGING_CONFIG, LoggingConfig)
        assert DEFAULT_LOGGING_CONFIG.level == "INFO"

    def test_default_corpus_config(self):
        """测试默认语料库配置实例"""
        assert isinstance(DEFAULT_CORPUS_CONFIG, CorpusConfig)
        assert len(DEFAULT_CORPUS_CONFIG.sentences) > 0
