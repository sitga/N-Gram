#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
配置模块单元测试

测试各配置类的参数验证逻辑、枚举类取值合法性、默认配置实例正确性
"""

import pytest
import sys
sys.path.insert(0, r'd:\sanqi\gram\kimi\N-Gram')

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
    """平滑方法枚举类测试"""

    def test_smoothing_method_values(self):
        """测试平滑方法枚举取值合法性"""
        assert SmoothingMethod.ADD_ONE.value == "add_one"
        assert SmoothingMethod.ADD_K.value == "add_k"
        assert SmoothingMethod.KNESER_NEY.value == "kneser_ney"

    def test_smoothing_method_members(self):
        """测试平滑方法枚举成员存在性"""
        assert hasattr(SmoothingMethod, "ADD_ONE")
        assert hasattr(SmoothingMethod, "ADD_K")
        assert hasattr(SmoothingMethod, "KNESER_NEY")

    def test_smoothing_method_comparison(self):
        """测试平滑方法枚举比较"""
        assert SmoothingMethod.ADD_ONE == SmoothingMethod.ADD_ONE
        assert SmoothingMethod.ADD_ONE != SmoothingMethod.ADD_K


class TestSamplingStrategy:
    """采样策略枚举类测试"""

    def test_sampling_strategy_values(self):
        """测试采样策略枚举取值合法性"""
        assert SamplingStrategy.WEIGHTED_RANDOM.value == "weighted_random"
        assert SamplingStrategy.GREEDY.value == "greedy"
        assert SamplingStrategy.BEAM_SEARCH.value == "beam_search"

    def test_sampling_strategy_members(self):
        """测试采样策略枚举成员存在性"""
        assert hasattr(SamplingStrategy, "WEIGHTED_RANDOM")
        assert hasattr(SamplingStrategy, "GREEDY")
        assert hasattr(SamplingStrategy, "BEAM_SEARCH")


class TestModelConfig:
    """ModelConfig 配置类测试"""

    def test_valid_model_config_default(self):
        """测试默认模型配置正确性"""
        config = ModelConfig()
        assert config.n == 2
        assert config.smoothing == SmoothingMethod.ADD_ONE
        assert config.smoothing_k == 1.0

    def test_valid_model_config_custom(self):
        """测试自定义有效模型配置"""
        config = ModelConfig(n=3, smoothing=SmoothingMethod.ADD_K, smoothing_k=0.5)
        assert config.n == 3
        assert config.smoothing == SmoothingMethod.ADD_K
        assert config.smoothing_k == 0.5

    @pytest.mark.parametrize("n_value", [1, 2, 3, 5, 10])
    def test_valid_n_values(self, n_value):
        """测试有效 N 值（N >= 1）"""
        config = ModelConfig(n=n_value)
        assert config.n == n_value

    @pytest.mark.parametrize("n_value", [0, -1, -5])
    def test_invalid_n_values_raise_error(self, n_value):
        """测试无效 N 值抛出 ValueError（N < 1）"""
        with pytest.raises(ValueError) as exc_info:
            ModelConfig(n=n_value)
        assert "N-Gram 阶数 n 必须 >= 1" in str(exc_info.value)

    @pytest.mark.parametrize("k_value", [0.1, 0.5, 1.0, 2.0, 5.0])
    def test_valid_smoothing_k_values(self, k_value):
        """测试有效平滑参数 k（k > 0）"""
        config = ModelConfig(smoothing=SmoothingMethod.ADD_K, smoothing_k=k_value)
        assert config.smoothing_k == k_value

    @pytest.mark.parametrize("k_value", [0, -0.5, -1.0])
    def test_invalid_smoothing_k_values_raise_error(self, k_value):
        """测试无效平滑参数 k 抛出 ValueError（k <= 0）"""
        with pytest.raises(ValueError) as exc_info:
            ModelConfig(smoothing=SmoothingMethod.ADD_K, smoothing_k=k_value)
        assert "平滑参数 k 必须 > 0" in str(exc_info.value)

    def test_default_model_config_instance(self):
        """测试默认配置实例正确性"""
        assert DEFAULT_MODEL_CONFIG.n == 2
        assert DEFAULT_MODEL_CONFIG.smoothing == SmoothingMethod.ADD_ONE
        assert DEFAULT_MODEL_CONFIG.smoothing_k == 1.0


class TestGenerationConfig:
    """GenerationConfig 配置类测试"""

    def test_valid_generation_config_default(self):
        """测试默认生成配置正确性"""
        config = GenerationConfig()
        assert config.max_length == 20
        assert config.sampling_strategy == SamplingStrategy.WEIGHTED_RANDOM
        assert config.beam_width == 3
        assert config.temperature == 1.0

    def test_valid_generation_config_custom(self):
        """测试自定义有效生成配置"""
        config = GenerationConfig(
            max_length=50,
            sampling_strategy=SamplingStrategy.GREEDY,
            beam_width=5,
            temperature=0.8
        )
        assert config.max_length == 50
        assert config.sampling_strategy == SamplingStrategy.GREEDY
        assert config.beam_width == 5
        assert config.temperature == 0.8

    @pytest.mark.parametrize("max_len", [1, 5, 10, 100, 1000])
    def test_valid_max_length_values(self, max_len):
        """测试有效最大长度值（max_length >= 1）"""
        config = GenerationConfig(max_length=max_len)
        assert config.max_length == max_len

    @pytest.mark.parametrize("max_len", [0, -1, -10])
    def test_invalid_max_length_values_raise_error(self, max_len):
        """测试无效最大长度值抛出 ValueError（max_length < 1）"""
        with pytest.raises(ValueError) as exc_info:
            GenerationConfig(max_length=max_len)
        assert "最大长度必须 >= 1" in str(exc_info.value)

    @pytest.mark.parametrize("beam_width", [1, 2, 3, 5, 10])
    def test_valid_beam_width_values(self, beam_width):
        """测试有效束搜索宽度（beam_width >= 1）"""
        config = GenerationConfig(beam_width=beam_width)
        assert config.beam_width == beam_width

    @pytest.mark.parametrize("beam_width", [0, -1, -5])
    def test_invalid_beam_width_values_raise_error(self, beam_width):
        """测试无效束搜索宽度抛出 ValueError（beam_width < 1）"""
        with pytest.raises(ValueError) as exc_info:
            GenerationConfig(beam_width=beam_width)
        assert "束搜索宽度必须 >= 1" in str(exc_info.value)

    @pytest.mark.parametrize("temp", [0.1, 0.5, 1.0, 2.0, 5.0])
    def test_valid_temperature_values(self, temp):
        """测试有效温度参数（temperature > 0）"""
        config = GenerationConfig(temperature=temp)
        assert config.temperature == temp

    @pytest.mark.parametrize("temp", [0, -0.5, -1.0])
    def test_invalid_temperature_values_raise_error(self, temp):
        """测试无效温度参数抛出 ValueError（temperature <= 0）"""
        with pytest.raises(ValueError) as exc_info:
            GenerationConfig(temperature=temp)
        assert "温度参数必须 > 0" in str(exc_info.value)

    def test_default_generation_config_instance(self):
        """测试默认生成配置实例正确性"""
        assert DEFAULT_GENERATION_CONFIG.max_length == 20
        assert DEFAULT_GENERATION_CONFIG.sampling_strategy == SamplingStrategy.WEIGHTED_RANDOM
        assert DEFAULT_GENERATION_CONFIG.beam_width == 3
        assert DEFAULT_GENERATION_CONFIG.temperature == 1.0


class TestDataConfig:
    """DataConfig 配置类测试"""

    def test_valid_data_config_default(self):
        """测试默认数据配置正确性"""
        config = DataConfig()
        assert config.train_ratio == 0.8
        assert config.random_seed == 42
        assert config.start_token == "<START>"
        assert config.end_token == "<END>"

    def test_valid_data_config_custom(self):
        """测试自定义有效数据配置"""
        config = DataConfig(
            train_ratio=0.7,
            random_seed=123,
            start_token="[START]",
            end_token="[END]"
        )
        assert config.train_ratio == 0.7
        assert config.random_seed == 123
        assert config.start_token == "[START]"
        assert config.end_token == "[END]"

    @pytest.mark.parametrize("ratio", [0.01, 0.1, 0.5, 0.8, 0.99])
    def test_valid_train_ratio_values(self, ratio):
        """测试有效训练集比例（0 < train_ratio < 1）"""
        config = DataConfig(train_ratio=ratio)
        assert config.train_ratio == ratio

    @pytest.mark.parametrize("ratio", [0, 1.0, -0.1, 1.1])
    def test_invalid_train_ratio_values_raise_error(self, ratio):
        """测试无效训练集比例抛出 ValueError"""
        with pytest.raises(ValueError) as exc_info:
            DataConfig(train_ratio=ratio)
        assert "训练集比例必须在 (0, 1) 之间" in str(exc_info.value)

    def test_default_data_config_instance(self):
        """测试默认数据配置实例正确性"""
        assert DEFAULT_DATA_CONFIG.train_ratio == 0.8
        assert DEFAULT_DATA_CONFIG.random_seed == 42
        assert DEFAULT_DATA_CONFIG.start_token == "<START>"
        assert DEFAULT_DATA_CONFIG.end_token == "<END>"


class TestLoggingConfig:
    """LoggingConfig 配置类测试"""

    def test_valid_logging_config_default(self):
        """测试默认日志配置正确性"""
        config = LoggingConfig()
        assert config.level == "INFO"
        assert config.format == "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        assert config.file_path is None
        assert config.console_output is True

    def test_valid_logging_config_custom(self):
        """测试自定义有效日志配置"""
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

    @pytest.mark.parametrize("level", ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"])
    def test_valid_log_levels(self, level):
        """测试有效日志级别"""
        config = LoggingConfig(level=level)
        assert config.level == level

    @pytest.mark.parametrize("level", ["debug", "info", "warning", "error", "critical"])
    def test_valid_log_levels_case_insensitive(self, level):
        """测试日志级别不区分大小写"""
        config = LoggingConfig(level=level)
        # 配置会保留原始值，但验证时会转换为大写
        assert config.level == level

    @pytest.mark.parametrize("level", ["invalid", "TRACE", "WARN", "FATAL", "NOTICE"])
    def test_invalid_log_levels_raise_error(self, level):
        """测试无效日志级别抛出 ValueError"""
        with pytest.raises(ValueError) as exc_info:
            LoggingConfig(level=level)
        assert "日志级别必须是" in str(exc_info.value)

    def test_default_logging_config_instance(self):
        """测试默认日志配置实例正确性"""
        assert DEFAULT_LOGGING_CONFIG.level == "INFO"
        assert DEFAULT_LOGGING_CONFIG.console_output is True


class TestCorpusConfig:
    """CorpusConfig 配置类测试"""

    def test_valid_corpus_config_default(self):
        """测试默认语料库配置正确性"""
        config = CorpusConfig()
        assert isinstance(config.sentences, list)
        assert len(config.sentences) > 0
        assert all(isinstance(s, str) for s in config.sentences)

    def test_valid_corpus_config_custom(self):
        """测试自定义有效语料库配置"""
        custom_sentences = ["句子一", "句子二", "句子三"]
        config = CorpusConfig(sentences=custom_sentences)
        assert config.sentences == custom_sentences

    def test_default_corpus_config_instance(self):
        """测试默认语料库配置实例正确性"""
        assert isinstance(DEFAULT_CORPUS_CONFIG.sentences, list)
        assert len(DEFAULT_CORPUS_CONFIG.sentences) > 0
