#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
utils.py 单元测试

测试工具函数模块：语料生成、数据集划分、日志配置、文本分词/还原、语料统计等
"""

import sys
import os
import pytest
import logging

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from config import DataConfig, LoggingConfig, CorpusConfig
from utils import (
    setup_logging,
    generate_corpus,
    split_corpus,
    validate_corpus,
    tokenize_text,
    detokenize_text,
    get_corpus_stats,
)


class TestSetupLogging:
    """日志配置测试类"""

    def test_setup_logging_default(self):
        """测试默认日志配置"""
        logger = setup_logging()
        assert logger is not None
        assert isinstance(logger, logging.Logger)
        assert logger.name == "ngram_model"

    def test_setup_logging_custom_config(self):
        """测试自定义日志配置"""
        config = LoggingConfig(level="DEBUG", console_output=True)
        logger = setup_logging(config)
        assert logger.level == logging.DEBUG

    def test_setup_logging_with_file(self, tmp_path):
        """测试文件日志配置"""
        log_file = tmp_path / "test.log"
        config = LoggingConfig(
            level="INFO",
            file_path=str(log_file),
            console_output=False
        )
        logger = setup_logging(config)
        logger.info("测试日志消息")
        assert log_file.exists()

    def test_setup_logging_handlers_cleared(self):
        """测试日志处理器清除"""
        config = LoggingConfig(level="INFO")
        logger = setup_logging(config)
        initial_handler_count = len(logger.handlers)
        
        logger = setup_logging(config)
        assert len(logger.handlers) == initial_handler_count


class TestGenerateCorpus:
    """语料生成测试类"""

    def test_generate_corpus_default(self):
        """测试默认语料生成"""
        corpus = generate_corpus()
        assert isinstance(corpus, list)
        assert len(corpus) > 0

    def test_generate_corpus_format(self):
        """测试生成语料的格式合法性"""
        corpus = generate_corpus()
        
        assert isinstance(corpus, list)
        for sentence in corpus:
            assert isinstance(sentence, list)
            for word in sentence:
                assert isinstance(word, str)

    def test_generate_corpus_scale(self):
        """测试生成语料的规模合理性"""
        corpus = generate_corpus()
        assert len(corpus) >= 10

    def test_generate_corpus_custom_config(self):
        """测试自定义配置语料生成"""
        custom_sentences = ["测试句子一", "测试句子二", "测试句子三"]
        corpus_config = CorpusConfig(sentences=custom_sentences)
        data_config = DataConfig(random_seed=42)
        
        corpus = generate_corpus(corpus_config=corpus_config, data_config=data_config)
        assert len(corpus) == 3

    def test_generate_corpus_empty_sentences(self):
        """测试空语料库异常"""
        corpus_config = CorpusConfig(sentences=[])
        
        with pytest.raises(ValueError) as excinfo:
            generate_corpus(corpus_config=corpus_config)
        assert "语料库不能为空" in str(excinfo.value)


class TestSplitCorpus:
    """数据集划分测试类"""

    def test_split_corpus_default_ratio(self):
        """测试默认比例划分"""
        corpus = [list("句子" + str(i)) for i in range(10)]
        train, test = split_corpus(corpus)
        
        assert len(train) + len(test) == len(corpus)

    def test_split_corpus_custom_ratio(self):
        """测试自定义比例划分"""
        corpus = [list("句子" + str(i)) for i in range(10)]
        data_config = DataConfig(train_ratio=0.7)
        
        train, test = split_corpus(corpus, data_config=data_config)
        
        assert len(train) == 7
        assert len(test) == 3

    def test_split_corpus_no_data_leakage(self):
        """测试数据集划分无数据泄露"""
        corpus = [list("句子" + str(i)) for i in range(10)]
        train, test = split_corpus(corpus)
        
        all_data = train + test
        assert len(all_data) == len(corpus)
        
        corpus_set = set(tuple(s) for s in corpus)
        result_set = set(tuple(s) for s in all_data)
        
        assert corpus_set == result_set

    def test_split_corpus_empty_corpus(self):
        """测试空语料库异常"""
        with pytest.raises(ValueError) as excinfo:
            split_corpus([])
        assert "语料库不能为空" in str(excinfo.value)

    def test_split_corpus_not_list(self):
        """测试非列表输入异常"""
        with pytest.raises(TypeError) as excinfo:
            split_corpus("不是列表")
        assert "语料库必须是列表类型" in str(excinfo.value)

    def test_split_corpus_sentence_not_list(self):
        """测试句子非列表异常"""
        corpus = [["今", "天"], "不是列表", ["明", "天"]]
        
        with pytest.raises(TypeError) as excinfo:
            split_corpus(corpus)
        assert "必须是列表类型" in str(excinfo.value)

    def test_split_corpus_reproducible(self):
        """测试划分结果可重现"""
        import random
        corpus = [list("句子" + str(i)) for i in range(10)]
        
        random.seed(42)
        train1, test1 = split_corpus(corpus)
        
        random.seed(42)
        train2, test2 = split_corpus(corpus)
        
        assert train1 == train2
        assert test1 == test2


class TestValidateCorpus:
    """语料验证测试类"""

    def test_validate_corpus_valid(self):
        """测试有效语料库验证"""
        corpus = [
            list("今天天气很好"),
            list("明天会下雨")
        ]
        validate_corpus(corpus)

    def test_validate_corpus_empty(self):
        """测试空语料库验证异常"""
        with pytest.raises(ValueError) as excinfo:
            validate_corpus([])
        assert "语料库不能为空" in str(excinfo.value)

    def test_validate_corpus_not_list(self):
        """测试非列表类型验证异常"""
        with pytest.raises(TypeError) as excinfo:
            validate_corpus("不是列表")
        assert "语料库必须是列表类型" in str(excinfo.value)

    def test_validate_corpus_sentence_not_list(self):
        """测试句子非列表验证异常"""
        corpus = [["今", "天"], "不是列表"]
        
        with pytest.raises(TypeError) as excinfo:
            validate_corpus(corpus)
        assert "必须是列表类型" in str(excinfo.value)

    def test_validate_corpus_empty_sentence(self):
        """测试空句子验证异常"""
        corpus = [["今", "天"], [], ["明", "天"]]
        
        with pytest.raises(ValueError) as excinfo:
            validate_corpus(corpus)
        assert "句子不能为空" in str(excinfo.value)

    def test_validate_corpus_non_string_element(self):
        """测试非字符串元素验证异常"""
        corpus = [["今", "天"], [1, 2, 3]]
        
        with pytest.raises(TypeError) as excinfo:
            validate_corpus(corpus)
        assert "必须是字符串类型" in str(excinfo.value)


class TestTokenizeText:
    """文本分词测试类"""

    def test_tokenize_text_basic(self):
        """测试基本分词功能"""
        text = "今天天气很好"
        tokens = tokenize_text(text)
        
        assert isinstance(tokens, list)
        assert len(tokens) == len(text)
        assert tokens == list(text)

    def test_tokenize_text_with_spaces(self):
        """测试带空格文本分词"""
        text = "今天 天气 很好"
        tokens = tokenize_text(text)
        
        assert isinstance(tokens, list)
        assert " " in tokens

    def test_tokenize_text_empty(self):
        """测试空文本异常"""
        with pytest.raises(ValueError) as excinfo:
            tokenize_text("")
        assert "输入文本不能为空" in str(excinfo.value)

    def test_tokenize_text_whitespace_only(self):
        """测试仅空白字符文本异常"""
        with pytest.raises(ValueError) as excinfo:
            tokenize_text("   ")
        assert "输入文本不能为空" in str(excinfo.value)

    def test_tokenize_text_not_string(self):
        """测试非字符串输入异常"""
        with pytest.raises(TypeError) as excinfo:
            tokenize_text(123)
        assert "输入必须是字符串类型" in str(excinfo.value)

    def test_tokenize_text_none_input(self):
        """测试 None 输入异常"""
        with pytest.raises(TypeError):
            tokenize_text(None)

    def test_tokenize_text_strips_whitespace(self):
        """测试分词去除首尾空白"""
        text = "  今天天气很好  "
        tokens = tokenize_text(text)
        
        assert tokens[0] == "今"
        assert tokens[-1] == "好"


class TestDetokenizeText:
    """文本还原测试类"""

    def test_detokenize_text_basic(self):
        """测试基本还原功能"""
        tokens = ["今", "天", "天", "气", "很", "好"]
        text = detokenize_text(tokens)
        
        assert isinstance(text, str)
        assert text == "今天天气很好"

    def test_detokenize_text_empty_list(self):
        """测试空列表还原"""
        text = detokenize_text([])
        assert text == ""

    def test_detokenize_text_not_list(self):
        """测试非列表输入异常"""
        with pytest.raises(TypeError) as excinfo:
            detokenize_text("不是列表")
        assert "输入必须是列表类型" in str(excinfo.value)

    def test_detokenize_text_with_numbers(self):
        """测试包含数字的还原"""
        tokens = ["第", "1", "天"]
        text = detokenize_text(tokens)
        assert text == "第1天"

    def test_detokenize_text_mixed_types(self):
        """测试混合类型元素还原"""
        tokens = ["今", "天", 1, 2]
        text = detokenize_text(tokens)
        assert "今" in text
        assert "天" in text


class TestGetCorpusStats:
    """语料统计测试类"""

    def test_get_corpus_stats_basic(self):
        """测试基本统计功能"""
        corpus = [
            list("今天天气很好"),
            list("明天会下雨")
        ]
        stats = get_corpus_stats(corpus)
        
        assert isinstance(stats, dict)
        assert "total_sentences" in stats
        assert "total_words" in stats
        assert "avg_sentence_length" in stats
        assert "vocab_size" in stats

    def test_get_corpus_stats_sentence_count(self):
        """测试句子数统计准确性"""
        corpus = [
            list("今天天气很好"),
            list("明天会下雨"),
            list("天气真不错")
        ]
        stats = get_corpus_stats(corpus)
        
        assert stats["total_sentences"] == 3

    def test_get_corpus_stats_word_count(self):
        """测试总词数统计准确性"""
        corpus = [
            list("今天天气很好"),
            list("明天会下雨")
        ]
        stats = get_corpus_stats(corpus)
        
        expected_count = len("今天天气很好") + len("明天会下雨")
        assert stats["total_words"] == expected_count

    def test_get_corpus_stats_avg_length(self):
        """测试平均句长统计准确性"""
        corpus = [
            list("今天天气很好"),
            list("明天会下雨")
        ]
        stats = get_corpus_stats(corpus)
        
        total_len = len("今天天气很好") + len("明天会下雨")
        expected_avg = total_len / 2
        assert abs(stats["avg_sentence_length"] - expected_avg) < 0.01

    def test_get_corpus_stats_vocab_size(self):
        """测试词汇表大小统计准确性"""
        corpus = [
            list("今天天气很好"),
            list("明天会下雨")
        ]
        stats = get_corpus_stats(corpus)
        
        all_chars = set("今天天气很好" + "明天会下雨")
        assert stats["vocab_size"] == len(all_chars)

    def test_get_corpus_stats_invalid_corpus(self):
        """测试无效语料库统计异常"""
        with pytest.raises(TypeError):
            get_corpus_stats("不是列表")


class TestTokenizeDetokenizeRoundTrip:
    """分词/还原往返测试类"""

    def test_round_trip_basic(self):
        """测试基本往返转换"""
        original = "今天天气很好"
        tokens = tokenize_text(original)
        restored = detokenize_text(tokens)
        
        assert restored == original

    def test_round_trip_with_punctuation(self):
        """测试带标点符号往返转换"""
        original = "今天天气很好！"
        tokens = tokenize_text(original)
        restored = detokenize_text(tokens)
        
        assert restored == original

    def test_round_trip_mixed_content(self):
        """测试混合内容往返转换"""
        original = "第1天，天气很好。"
        tokens = tokenize_text(original)
        restored = detokenize_text(tokens)
        
        assert restored == original
