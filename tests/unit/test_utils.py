#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
工具函数模块单元测试
"""

import pytest
import sys
import os
import logging

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from config import DataConfig, CorpusConfig, LoggingConfig
from utils import (
    generate_corpus,
    split_corpus,
    validate_corpus,
    tokenize_text,
    detokenize_text,
    get_corpus_stats,
    setup_logging
)


class TestGenerateCorpus:
    """generate_corpus 函数测试类"""

    def test_corpus_format(self):
        """测试生成语料的格式合法性"""
        corpus = generate_corpus()

        assert isinstance(corpus, list)
        assert len(corpus) > 0

        for sentence in corpus:
            assert isinstance(sentence, list)
            for token in sentence:
                assert isinstance(token, str)

    def test_corpus_size(self):
        """测试生成语料的规模合理性"""
        corpus = generate_corpus()
        assert len(corpus) >= 100

    def test_custom_corpus_config(self):
        """测试自定义语料库配置"""
        custom_config = CorpusConfig(sentences=["测试1", "测试2", "测试3"])
        corpus = generate_corpus(corpus_config=custom_config)
        assert len(corpus) == 3
        assert corpus[0] == ["测", "试", "1"]

    def test_empty_corpus_config(self):
        """测试空语料库配置异常"""
        empty_config = CorpusConfig(sentences=[])
        with pytest.raises(ValueError, match="语料库不能为空"):
            generate_corpus(corpus_config=empty_config)

    def test_with_custom_data_config(self):
        """测试使用自定义数据配置"""
        data_config = DataConfig(random_seed=123)
        corpus1 = generate_corpus(data_config=data_config)
        corpus2 = generate_corpus(data_config=data_config)
        assert corpus1 == corpus2


class TestSplitCorpus:
    """split_corpus 函数测试类"""

    @pytest.fixture
    def test_corpus(self):
        """测试用语料库"""
        return [
            list("句子" + str(i)) for i in range(10)
        ]

    def test_split_ratio_correctness(self, test_corpus):
        """测试数据集划分比例正确性"""
        data_config = DataConfig(train_ratio=0.8)
        train, test = split_corpus(test_corpus, data_config)

        expected_train_size = int(len(test_corpus) * 0.8)
        assert len(train) == expected_train_size
        assert len(test) == len(test_corpus) - expected_train_size

    def test_no_data_leakage(self, test_corpus):
        """测试无数据泄露"""
        train, test = split_corpus(test_corpus)

        train_set = set("".join(s) for s in train)
        test_set = set("".join(s) for s in test)

        assert train_set.isdisjoint(test_set)

    def test_total_size_preserved(self, test_corpus):
        """测试总数据量不变"""
        train, test = split_corpus(test_corpus)
        assert len(train) + len(test) == len(test_corpus)

    def test_empty_corpus_exception(self):
        """测试空语料异常处理"""
        with pytest.raises(ValueError, match="语料库不能为空"):
            split_corpus([])

    def test_non_list_input_exception(self):
        """测试非列表输入异常处理"""
        with pytest.raises(TypeError, match="语料库必须是列表类型"):
            split_corpus("not a list")

    def test_invalid_sentence_type(self):
        """测试无效句子类型异常处理"""
        invalid_corpus = [["合", "法"], "非法"]
        with pytest.raises(TypeError, match="第 1 个句子必须是列表类型"):
            split_corpus(invalid_corpus)

    def test_different_split_ratios(self):
        """测试不同划分比例"""
        corpus = [list("句子" + str(i)) for i in range(100)]

        for ratio in [0.5, 0.7, 0.9]:
            data_config = DataConfig(train_ratio=ratio)
            train, test = split_corpus(corpus, data_config)
            assert len(train) == int(100 * ratio)
            assert len(test) == 100 - int(100 * ratio)


class TestValidateCorpus:
    """validate_corpus 函数测试类"""

    def test_valid_corpus(self):
        """测试有效语料库验证"""
        valid_corpus = [
            list("今天天气很好"),
            list("明天会下雨")
        ]
        validate_corpus(valid_corpus)

    def test_empty_corpus(self):
        """测试空语料库异常"""
        with pytest.raises(ValueError, match="语料库不能为空"):
            validate_corpus([])

    def test_non_list_corpus(self):
        """测试非列表类型异常"""
        with pytest.raises(TypeError, match="语料库必须是列表类型"):
            validate_corpus("invalid")

    def test_empty_sentence(self):
        """测试空句子异常"""
        corpus_with_empty = [
            list("今天天气很好"),
            []
        ]
        with pytest.raises(ValueError, match="第 1 个句子不能为空"):
            validate_corpus(corpus_with_empty)

    def test_non_string_element(self):
        """测试非字符串元素异常"""
        corpus_with_invalid = [
            ["今", "天", 123]
        ]
        with pytest.raises(TypeError, match="第 0 个句子的第 2 个词必须是字符串类型"):
            validate_corpus(corpus_with_invalid)

    def test_non_list_sentence(self):
        """测试非列表句子异常"""
        corpus_with_invalid = [
            "这不是列表"
        ]
        with pytest.raises(TypeError, match="第 0 个句子必须是列表类型"):
            validate_corpus(corpus_with_invalid)


class TestTokenizeText:
    """tokenize_text 函数测试类"""

    def test_tokenize_correctness(self):
        """测试分词正确性"""
        text = "今天天气很好"
        tokens = tokenize_text(text)
        assert tokens == ["今", "天", "天", "气", "很", "好"]
        assert len(tokens) == len(text)

    def test_tokenize_with_whitespace(self):
        """测试带空白字符的文本分词"""
        text = "  今天天气 很好  "
        tokens = tokenize_text(text)
        assert "".join(tokens) == "今天天气 很好"

    def test_non_string_input(self):
        """测试非字符串输入异常"""
        with pytest.raises(TypeError, match="输入必须是字符串类型"):
            tokenize_text(123)

    def test_empty_string_input(self):
        """测试空字符串输入异常"""
        with pytest.raises(ValueError, match="输入文本不能为空"):
            tokenize_text("")

    def test_whitespace_only_input(self):
        """测试仅空白字符输入异常"""
        with pytest.raises(ValueError, match="输入文本不能为空"):
            tokenize_text("   ")

    def test_single_character(self):
        """测试单字符分词"""
        text = "好"
        tokens = tokenize_text(text)
        assert tokens == ["好"]


class TestDetokenizeText:
    """detokenize_text 函数测试类"""

    def test_detokenize_correctness(self):
        """测试还原正确性"""
        tokens = ["今", "天", "天", "气", "很", "好"]
        text = detokenize_text(tokens)
        assert text == "今天天气很好"

    def test_detokenize_empty_list(self):
        """测试空列表还原"""
        text = detokenize_text([])
        assert text == ""

    def test_non_list_input(self):
        """测试非列表输入异常"""
        with pytest.raises(TypeError, match="输入必须是列表类型"):
            detokenize_text("not a list")

    def test_tokenize_detokenize_roundtrip(self):
        """测试分词-还原往返一致性"""
        original = "今天天气真好适合出去玩"
        tokens = tokenize_text(original)
        restored = detokenize_text(tokens)
        assert restored == original

    def test_mixed_type_tokens(self):
        """测试混合类型token还原"""
        tokens = ["数", "字", 1, 2, 3]
        text = detokenize_text(tokens)
        assert text == "数字123"

    def test_single_token(self):
        """测试单token还原"""
        tokens = ["好"]
        text = detokenize_text(tokens)
        assert text == "好"


class TestGetCorpusStats:
    """get_corpus_stats 函数测试类"""

    def test_stats_calculation_accuracy(self):
        """测试统计信息计算准确性"""
        corpus = [
            list("今天天气很好"),
            list("明天会下雨")
        ]
        stats = get_corpus_stats(corpus)

        assert stats["total_sentences"] == 2
        assert stats["total_words"] == 6 + 5
        assert stats["avg_sentence_length"] == 11 / 2

        vocab = set("今天天气很好明天会下雨")
        assert stats["vocab_size"] == len(vocab)

    def test_single_sentence_stats(self):
        """测试单句子统计"""
        corpus = [list("今天天气很好")]
        stats = get_corpus_stats(corpus)
        assert stats["total_sentences"] == 1
        assert stats["total_words"] == 6
        assert stats["avg_sentence_length"] == 6.0

    def test_stats_keys(self):
        """测试返回字典包含所有必要键"""
        corpus = [list("测试句子")]
        stats = get_corpus_stats(corpus)
        required_keys = [
            "total_sentences",
            "total_words",
            "avg_sentence_length",
            "vocab_size"
        ]
        for key in required_keys:
            assert key in stats

    def test_invalid_corpus_raises_exception(self):
        """测试无效语料库抛出异常"""
        with pytest.raises(ValueError, match="语料库不能为空"):
            get_corpus_stats([])


class TestSetupLogging:
    """setup_logging 函数测试类"""

    def test_returns_logger_instance(self):
        """测试返回 Logger 实例"""
        logger = setup_logging()
        assert isinstance(logger, logging.Logger)
        assert logger.name == "ngram_model"

    def test_with_custom_config(self):
        """测试使用自定义配置"""
        config = LoggingConfig(level="WARNING", console_output=True)
        logger = setup_logging(config)
        assert logger.level == logging.WARNING

    def test_none_config_uses_default(self):
        """测试 None 配置使用默认值"""
        logger = setup_logging(None)
        assert isinstance(logger, logging.Logger)

    def test_log_levels_properly_set(self):
        """测试日志级别正确设置"""
        levels = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
        for level in levels:
            config = LoggingConfig(level=level)
            logger = setup_logging(config)
            assert logger.level == getattr(logging, level)

    def test_handlers_cleared_and_set(self):
        """测试处理器被正确清除和设置"""
        config = LoggingConfig(level="INFO", console_output=True)
        logger = setup_logging(config)
        assert len(logger.handlers) > 0
