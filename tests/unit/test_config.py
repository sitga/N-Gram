#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
config.py 单元测试

测试配置类的参数验证逻辑、枚举类取值合法性、默认配置实例正确性
"""

import sys
import os
import pytest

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
    DEFAULT_CORPUS_CONFIG,
)


class TestSmoothingMethod:
    """平滑方法枚举测试类"""

    def test_smoothing_method_values(self):
        """测试平滑方法枚举取值合法性"""
        assert SmoothingMethod.ADD_ONE.value == "add_one"
        assert SmoothingMethod.ADD_K.value == "add_k"
        assert SmoothingMethod.KNESER_NEY.value == "kneser_ney"

    def test_smoothing_method_count(self):
        """测试平滑方法枚举数量"""
        methods = list(SmoothingMethod)
        assert len(methods) == 3

    def test_smoothing_method_from_string(self):
        """测试从字符串创建枚举"""
        method = SmoothingMethod("add_one")
        assert method == SmoothingMethod.ADD_ONE


class TestSamplingStrategy:
    """采样策略枚举测试类"""

    def test_sampling_strategy_values(self):
        """测试采样策略枚举取值合法性"""
        assert SamplingStrategy.WEIGHTED_RANDOM.value == "weighted_random"
        assert SamplingStrategy.GREEDY.value == "greedy"
        assert SamplingStrategy.BEAM_SEARCH.value == "beam_search"

    def test_sampling_strategy_count(self):
        """测试采样策略枚举数量"""
        strategies = list(SamplingStrategy)
        assert len(strategies) == 3

    def test_sampling_strategy_from_string(self):
        """测试从字符串创建枚举"""
        strategy = SamplingStrategy("greedy")
        assert strategy == SamplingStrategy.GREEDY


class TestModelConfig:
    """模型配置测试类"""

    def test_model_config_default_values(self):
        """测试模型配置默认值"""
        config = ModelConfig()
        assert config.n == 2
        assert config.smoothing == SmoothingMethod.ADD_ONE
        assert config.smoothing_k == 1.0

    def test_model_config_custom_values(self):
        """测试模型配置自定义值"""
        config = ModelConfig(n=3, smoothing=SmoothingMethod.ADD_K, smoothing_k=0.5)
        assert config.n == 3
        assert config.smoothing == SmoothingMethod.ADD_K
        assert config.smoothing_k == 0.5

    def test_model_config_n_validation_positive(self):
        """测试 N 值验证：有效值"""
        config = ModelConfig(n=1)
        assert config.n == 1
        
        config = ModelConfig(n=5)
        assert config.n == 5

    def test_model_config_n_validation_zero(self):
        """测试 N 值验证：零值异常"""
        with pytest.raises(ValueError) as excinfo:
            ModelConfig(n=0)
        assert "N-Gram 阶数 n 必须 >= 1" in str(excinfo.value)

    def test_model_config_n_validation_negative(self):
        """测试 N 值验证：负值异常"""
        with pytest.raises(ValueError) as excinfo:
            ModelConfig(n=-1)
        assert "N-Gram 阶数 n 必须 >= 1" in str(excinfo.value)

    def test_model_config_smoothing_k_validation_positive(self):
        """测试平滑参数 k 验证：有效值"""
        config = ModelConfig(smoothing_k=0.1)
        assert config.smoothing_k == 0.1
        
        config = ModelConfig(smoothing_k=10.0)
        assert config.smoothing_k == 10.0

    def test_model_config_smoothing_k_validation_zero(self):
        """测试平滑参数 k 验证：零值异常"""
        with pytest.raises(ValueError) as excinfo:
            ModelConfig(smoothing_k=0)
        assert "平滑参数 k 必须 > 0" in str(excinfo.value)

    def test_model_config_smoothing_k_validation_negative(self):
        """测试平滑参数 k 验证：负值异常"""
        with pytest.raises(ValueError) as excinfo:
            ModelConfig(smoothing_k=-0.5)
        assert "平滑参数 k 必须 > 0" in str(excinfo.value)


class TestGenerationConfig:
    """生成配置测试类"""

    def test_generation_config_default_values(self):
        """测试生成配置默认值"""
        config = GenerationConfig()
        assert config.max_length == 20
        assert config.sampling_strategy == SamplingStrategy.WEIGHTED_RANDOM
        assert config.beam_width == 3
        assert config.temperature == 1.0

    def test_generation_config_custom_values(self):
        """测试生成配置自定义值"""
        config = GenerationConfig(
            max_length=50,
            sampling_strategy=SamplingStrategy.GREEDY,
            beam_width=5,
            temperature=0.5
        )
        assert config.max_length == 50
        assert config.sampling_strategy == SamplingStrategy.GREEDY
        assert config.beam_width == 5
        assert config.temperature == 0.5

    def test_generation_config_max_length_validation_positive(self):
        """测试最大长度验证：有效值"""
        config = GenerationConfig(max_length=1)
        assert config.max_length == 1
        
        config = GenerationConfig(max_length=100)
        assert config.max_length == 100

    def test_generation_config_max_length_validation_zero(self):
        """测试最大长度验证：零值异常"""
        with pytest.raises(ValueError) as excinfo:
            GenerationConfig(max_length=0)
        assert "最大长度必须 >= 1" in str(excinfo.value)

    def test_generation_config_max_length_validation_negative(self):
        """测试最大长度验证：负值异常"""
        with pytest.raises(ValueError) as excinfo:
            GenerationConfig(max_length=-10)
        assert "最大长度必须 >= 1" in str(excinfo.value)

    def test_generation_config_beam_width_validation_positive(self):
        """测试束搜索宽度验证：有效值"""
        config = GenerationConfig(beam_width=1)
        assert config.beam_width == 1
        
        config = GenerationConfig(beam_width=10)
        assert config.beam_width == 10

    def test_generation_config_beam_width_validation_zero(self):
        """测试束搜索宽度验证：零值异常"""
        with pytest.raises(ValueError) as excinfo:
            GenerationConfig(beam_width=0)
        assert "束搜索宽度必须 >= 1" in str(excinfo.value)

    def test_generation_config_beam_width_validation_negative(self):
        """测试束搜索宽度验证：负值异常"""
        with pytest.raises(ValueError) as excinfo:
            GenerationConfig(beam_width=-5)
        assert "束搜索宽度必须 >= 1" in str(excinfo.value)

    def test_generation_config_temperature_validation_positive(self):
        """测试温度参数验证：有效值"""
        config = GenerationConfig(temperature=0.1)
        assert config.temperature == 0.1
        
        config = GenerationConfig(temperature=2.0)
        assert config.temperature == 2.0

    def test_generation_config_temperature_validation_zero(self):
        """测试温度参数验证：零值异常"""
        with pytest.raises(ValueError) as excinfo:
            GenerationConfig(temperature=0)
        assert "温度参数必须 > 0" in str(excinfo.value)

    def test_generation_config_temperature_validation_negative(self):
        """测试温度参数验证：负值异常"""
        with pytest.raises(ValueError) as excinfo:
            GenerationConfig(temperature=-1.0)
        assert "温度参数必须 > 0" in str(excinfo.value)


class TestDataConfig:
    """数据配置测试类"""

    def test_data_config_default_values(self):
        """测试数据配置默认值"""
        config = DataConfig()
        assert config.train_ratio == 0.8
        assert config.random_seed == 42
        assert config.start_token == "<START>"
        assert config.end_token == "<END>"

    def test_data_config_custom_values(self):
        """测试数据配置自定义值"""
        config = DataConfig(
            train_ratio=0.7,
            random_seed=123,
            start_token="<S>",
            end_token="<E>"
        )
        assert config.train_ratio == 0.7
        assert config.random_seed == 123
        assert config.start_token == "<S>"
        assert config.end_token == "<E>"

    def test_data_config_train_ratio_validation_valid(self):
        """测试训练集比例验证：有效值"""
        config = DataConfig(train_ratio=0.1)
        assert config.train_ratio == 0.1
        
        config = DataConfig(train_ratio=0.5)
        assert config.train_ratio == 0.5
        
        config = DataConfig(train_ratio=0.9)
        assert config.train_ratio == 0.9

    def test_data_config_train_ratio_validation_zero(self):
        """测试训练集比例验证：零值异常"""
        with pytest.raises(ValueError) as excinfo:
            DataConfig(train_ratio=0)
        assert "训练集比例必须在 (0, 1) 之间" in str(excinfo.value)

    def test_data_config_train_ratio_validation_one(self):
        """测试训练集比例验证：等于 1 异常"""
        with pytest.raises(ValueError) as excinfo:
            DataConfig(train_ratio=1.0)
        assert "训练集比例必须在 (0, 1) 之间" in str(excinfo.value)

    def test_data_config_train_ratio_validation_negative(self):
        """测试训练集比例验证：负值异常"""
        with pytest.raises(ValueError) as excinfo:
            DataConfig(train_ratio=-0.5)
        assert "训练集比例必须在 (0, 1) 之间" in str(excinfo.value)

    def test_data_config_train_ratio_validation_greater_than_one(self):
        """测试训练集比例验证：大于 1 异常"""
        with pytest.raises(ValueError) as excinfo:
            DataConfig(train_ratio=1.5)
        assert "训练集比例必须在 (0, 1) 之间" in str(excinfo.value)


class TestLoggingConfig:
    """日志配置测试类"""

    def test_logging_config_default_values(self):
        """测试日志配置默认值"""
        config = LoggingConfig()
        assert config.level == "INFO"
        assert "%(asctime)s" in config.format
        assert config.file_path is None
        assert config.console_output is True

    def test_logging_config_custom_values(self):
        """测试日志配置自定义值"""
        config = LoggingConfig(
            level="DEBUG",
            format="%(message)s",
            file_path="test.log",
            console_output=False
        )
        assert config.level == "DEBUG"
        assert config.format == "%(message)s"
        assert config.file_path == "test.log"
        assert config.console_output is False

    def test_logging_config_level_validation_valid(self):
        """测试日志级别验证：有效值"""
        valid_levels = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
        for level in valid_levels:
            config = LoggingConfig(level=level)
            assert config.level == level

    def test_logging_config_level_validation_case_insensitive(self):
        """测试日志级别验证：大小写不敏感"""
        config = LoggingConfig(level="debug")
        assert config.level == "debug"

    def test_logging_config_level_validation_invalid(self):
        """测试日志级别验证：无效值异常"""
        with pytest.raises(ValueError) as excinfo:
            LoggingConfig(level="INVALID")
        assert "日志级别必须是" in str(excinfo.value)


class TestCorpusConfig:
    """语料库配置测试类"""

    def test_corpus_config_default_values(self):
        """测试语料库配置默认值"""
        config = CorpusConfig()
        assert isinstance(config.sentences, list)
        assert len(config.sentences) > 0

    def test_corpus_config_custom_values(self):
        """测试语料库配置自定义值"""
        custom_sentences = ["测试句子一", "测试句子二"]
        config = CorpusConfig(sentences=custom_sentences)
        assert config.sentences == custom_sentences

    def test_corpus_config_sentences_are_strings(self):
        """测试默认语料库句子都是字符串"""
        config = CorpusConfig()
        for sentence in config.sentences:
            assert isinstance(sentence, str)


class TestDefaultConfigInstances:
    """默认配置实例测试类"""

    def test_default_model_config(self):
        """测试默认模型配置实例正确性"""
        assert DEFAULT_MODEL_CONFIG.n == 2
        assert DEFAULT_MODEL_CONFIG.smoothing == SmoothingMethod.ADD_ONE
        assert DEFAULT_MODEL_CONFIG.smoothing_k == 1.0

    def test_default_generation_config(self):
        """测试默认生成配置实例正确性"""
        assert DEFAULT_GENERATION_CONFIG.max_length == 20
        assert DEFAULT_GENERATION_CONFIG.sampling_strategy == SamplingStrategy.WEIGHTED_RANDOM
        assert DEFAULT_GENERATION_CONFIG.beam_width == 3
        assert DEFAULT_GENERATION_CONFIG.temperature == 1.0

    def test_default_data_config(self):
        """测试默认数据配置实例正确性"""
        assert DEFAULT_DATA_CONFIG.train_ratio == 0.8
        assert DEFAULT_DATA_CONFIG.random_seed == 42
        assert DEFAULT_DATA_CONFIG.start_token == "<START>"
        assert DEFAULT_DATA_CONFIG.end_token == "<END>"

    def test_default_logging_config(self):
        """测试默认日志配置实例正确性"""
        assert DEFAULT_LOGGING_CONFIG.level == "INFO"
        assert DEFAULT_LOGGING_CONFIG.file_path is None
        assert DEFAULT_LOGGING_CONFIG.console_output is True

    def test_default_corpus_config(self):
        """测试默认语料库配置实例正确性"""
        assert isinstance(DEFAULT_CORPUS_CONFIG.sentences, list)
        assert len(DEFAULT_CORPUS_CONFIG.sentences) > 0
