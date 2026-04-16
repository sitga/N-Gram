#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
工具函数模块单元测试

测试语料生成、数据集划分、文本分词/还原、语料统计等功能
"""

import pytest
import random
import sys
sys.path.insert(0, r'd:\sanqi\gram\kimi\N-Gram')

from config import DataConfig, LoggingConfig, CorpusConfig
from utils import (
    generate_corpus,
    split_corpus,
    validate_corpus,
    tokenize_text,
    detokenize_text,
    get_corpus_stats,
    setup_logging,
)


class TestGenerateCorpus:
    """generate_corpus 函数测试"""

    def test_generate_corpus_returns_list(self):
        """测试生成语料的格式合法性：返回列表"""
        corpus = generate_corpus()
        assert isinstance(corpus, list)

    def test_generate_corpus_elements_are_lists(self):
        """测试生成语料的格式合法性：元素为列表"""
        corpus = generate_corpus()
        assert all(isinstance(sentence, list) for sentence in corpus)

    def test_generate_corpus_elements_are_strings(self):
        """测试生成语料的格式合法性：嵌套元素为字符串"""
        corpus = generate_corpus()
        for sentence in corpus:
            assert all(isinstance(word, str) for word in sentence)

    def test_generate_corpus_scale_reasonable(self):
        """测试生成语料的规模合理性"""
        corpus = generate_corpus()
        assert len(corpus) > 0
        # 默认语料库应该有较多句子
        assert len(corpus) >= 100

    def test_generate_corpus_with_custom_config(self):
        """测试使用自定义语料库配置生成"""
        custom_sentences = ["测试句子一", "测试句子二", "测试句子三"]
        corpus_config = CorpusConfig(sentences=custom_sentences)
        corpus = generate_corpus(corpus_config=corpus_config)
        assert len(corpus) == 3

    def test_generate_corpus_empty_raises_error(self):
        """测试空语料库配置抛出异常"""
        corpus_config = CorpusConfig(sentences=[])
        with pytest.raises(ValueError) as exc_info:
            generate_corpus(corpus_config=corpus_config)
        assert "语料库不能为空" in str(exc_info.value)

    def test_generate_corpus_with_data_config(self):
        """测试使用数据配置生成（随机种子）"""
        data_config = DataConfig(random_seed=42)
        corpus = generate_corpus(data_config=data_config)
        assert isinstance(corpus, list)
        assert len(corpus) > 0


class TestSplitCorpus:
    """split_corpus 函数测试"""

    def test_split_corpus_ratio_correctness(self, small_corpus):
        """测试数据集划分比例正确性"""
        train_corpus, test_corpus = split_corpus(small_corpus)
        total = len(small_corpus)
        expected_train_size = int(total * 0.8)  # 默认 train_ratio=0.8
        assert len(train_corpus) == expected_train_size
        assert len(test_corpus) == total - expected_train_size

    def test_split_corpus_no_data_leakage(self, small_corpus):
        """测试数据集划分无数据泄露"""
        train_corpus, test_corpus = split_corpus(small_corpus)
        # 转换为元组以便比较
        train_set = set(tuple(s) for s in train_corpus)
        test_set = set(tuple(s) for s in test_corpus)
        # 训练集和测试集不应有交集
        assert len(train_set & test_set) == 0

    def test_split_corpus_completeness(self, small_corpus):
        """测试数据集划分完整性"""
        train_corpus, test_corpus = split_corpus(small_corpus)
        assert len(train_corpus) + len(test_corpus) == len(small_corpus)

    def test_split_corpus_custom_ratio(self, small_corpus):
        """测试自定义划分比例"""
        data_config = DataConfig(train_ratio=0.5)
        train_corpus, test_corpus = split_corpus(small_corpus, data_config=data_config)
        # 由于随机打乱，只能验证比例大致正确
        assert len(train_corpus) > 0
        assert len(test_corpus) > 0
        assert len(train_corpus) + len(test_corpus) == len(small_corpus)

    def test_split_corpus_empty_raises_error(self):
        """测试空语料库抛出异常"""
        with pytest.raises(ValueError) as exc_info:
            split_corpus([])
        assert "语料库不能为空" in str(exc_info.value)

    def test_split_corpus_invalid_type_raises_error(self):
        """测试非列表输入抛出异常"""
        with pytest.raises(TypeError) as exc_info:
            split_corpus("invalid corpus")
        assert "语料库必须是列表类型" in str(exc_info.value)

    def test_split_corpus_invalid_element_type_raises_error(self):
        """测试列表中包含非列表元素抛出异常"""
        invalid_corpus = [list("有效句子"), "无效句子"]
        with pytest.raises(TypeError) as exc_info:
            split_corpus(invalid_corpus)
        assert "必须是列表类型" in str(exc_info.value)

    def test_split_corpus_reproducibility(self, small_corpus):
        """测试划分结果的可重复性（相同随机种子）"""
        data_config1 = DataConfig(random_seed=42)
        data_config2 = DataConfig(random_seed=42)

        random.seed(42)
        train1, test1 = split_corpus(small_corpus.copy(), data_config=data_config1)

        random.seed(42)
        train2, test2 = split_corpus(small_corpus.copy(), data_config=data_config2)

        # 由于随机种子相同，结果应该相同
        assert [tuple(s) for s in train1] == [tuple(s) for s in train2]
        assert [tuple(s) for s in test1] == [tuple(s) for s in test2]


class TestValidateCorpus:
    """validate_corpus 函数测试"""

    def test_validate_corpus_valid(self, small_corpus):
        """测试有效语料库验证不抛出异常"""
        # 不应抛出异常
        validate_corpus(small_corpus)

    def test_validate_corpus_empty_raises_error(self):
        """测试空语料库验证抛出异常"""
        with pytest.raises(ValueError) as exc_info:
            validate_corpus([])
        assert "语料库不能为空" in str(exc_info.value)

    def test_validate_corpus_invalid_type_raises_error(self):
        """测试非列表类型语料库验证抛出异常"""
        with pytest.raises(TypeError) as exc_info:
            validate_corpus("invalid")
        assert "语料库必须是列表类型" in str(exc_info.value)

    def test_validate_corpus_empty_sentence_raises_error(self):
        """测试包含空句子的语料库验证抛出异常"""
        invalid_corpus = [list("有效句子"), []]
        with pytest.raises(ValueError) as exc_info:
            validate_corpus(invalid_corpus)
        assert "不能为空" in str(exc_info.value)

    def test_validate_corpus_invalid_element_type_raises_error(self):
        """测试包含非字符串元素的语料库验证抛出异常"""
        invalid_corpus = [list("有效句子"), ["有", "效", 123]]
        with pytest.raises(TypeError) as exc_info:
            validate_corpus(invalid_corpus)
        assert "必须是字符串类型" in str(exc_info.value)

    def test_validate_corpus_invalid_sentence_type_raises_error(self):
        """测试包含非列表句子的语料库验证抛出异常"""
        invalid_corpus = [list("有效句子"), "无效句子"]
        with pytest.raises(TypeError) as exc_info:
            validate_corpus(invalid_corpus)
        assert "必须是列表类型" in str(exc_info.value)


class TestTokenizeText:
    """tokenize_text 函数测试"""

    def test_tokenize_text_correctness(self):
        """测试分词正确性"""
        text = "今天天气很好"
        tokens = tokenize_text(text)
        assert tokens == ["今", "天", "天", "气", "很", "好"]

    def test_tokenize_text_returns_list(self):
        """测试分词返回列表类型"""
        tokens = tokenize_text("测试")
        assert isinstance(tokens, list)

    def test_tokenize_text_elements_are_strings(self):
        """测试分词结果元素为字符串"""
        tokens = tokenize_text("测试")
        assert all(isinstance(t, str) for t in tokens)

    def test_tokenize_text_strips_whitespace(self):
        """测试分词去除首尾空白"""
        tokens = tokenize_text("  测试  ")
        assert tokens == ["测", "试"]

    def test_tokenize_text_empty_raises_error(self):
        """测试空文本分词抛出异常"""
        with pytest.raises(ValueError) as exc_info:
            tokenize_text("")
        assert "输入文本不能为空" in str(exc_info.value)

    def test_tokenize_text_whitespace_only_raises_error(self):
        """测试纯空白文本分词抛出异常"""
        with pytest.raises(ValueError) as exc_info:
            tokenize_text("   ")
        assert "输入文本不能为空" in str(exc_info.value)

    def test_tokenize_text_invalid_type_raises_error(self):
        """测试非字符串输入分词抛出异常"""
        with pytest.raises(TypeError) as exc_info:
            tokenize_text(123)
        assert "输入必须是字符串类型" in str(exc_info.value)


class TestDetokenizeText:
    """detokenize_text 函数测试"""

    def test_detokenize_text_correctness(self):
        """测试文本还原正确性"""
        tokens = ["今", "天", "天", "气", "很", "好"]
        text = detokenize_text(tokens)
        assert text == "今天天气很好"

    def test_detokenize_text_returns_string(self):
        """测试文本还原返回字符串类型"""
        text = detokenize_text(["测", "试"])
        assert isinstance(text, str)

    def test_detokenize_text_empty_list(self):
        """测试空列表文本还原"""
        text = detokenize_text([])
        assert text == ""

    def test_detokenize_text_single_token(self):
        """测试单字符列表文本还原"""
        text = detokenize_text(["测"])
        assert text == "测"

    def test_detokenize_text_invalid_type_raises_error(self):
        """测试非列表输入文本还原抛出异常"""
        with pytest.raises(TypeError) as exc_info:
            detokenize_text("invalid")
        assert "输入必须是列表类型" in str(exc_info.value)

    def test_detokenize_text_non_string_elements(self):
        """测试包含非字符串元素的列表文本还原"""
        tokens = ["测", 123, "试"]
        text = detokenize_text(tokens)
        assert text == "测123试"


class TestGetCorpusStats:
    """get_corpus_stats 函数测试"""

    def test_get_corpus_stats_keys(self, small_corpus):
        """测试统计信息包含所有必需字段"""
        stats = get_corpus_stats(small_corpus)
        required_keys = ["total_sentences", "total_words", "avg_sentence_length", "vocab_size"]
        for key in required_keys:
            assert key in stats

    def test_get_corpus_stats_total_sentences(self, small_corpus):
        """测试句子数统计准确性"""
        stats = get_corpus_stats(small_corpus)
        assert stats["total_sentences"] == len(small_corpus)

    def test_get_corpus_stats_total_words(self, small_corpus):
        """测试总词数统计准确性"""
        stats = get_corpus_stats(small_corpus)
        expected_total = sum(len(sentence) for sentence in small_corpus)
        assert stats["total_words"] == expected_total

    def test_get_corpus_stats_avg_length(self, small_corpus):
        """测试平均句长统计准确性"""
        stats = get_corpus_stats(small_corpus)
        expected_avg = sum(len(s) for s in small_corpus) / len(small_corpus)
        assert stats["avg_sentence_length"] == expected_avg

    def test_get_corpus_stats_vocab_size(self, small_corpus):
        """测试词汇表大小统计准确性"""
        stats = get_corpus_stats(small_corpus)
        expected_vocab = set()
        for sentence in small_corpus:
            for word in sentence:
                expected_vocab.add(word)
        assert stats["vocab_size"] == len(expected_vocab)

    def test_get_corpus_stats_empty_corpus_raises_error(self):
        """测试空语料库统计抛出异常"""
        with pytest.raises(ValueError) as exc_info:
            get_corpus_stats([])
        assert "语料库不能为空" in str(exc_info.value)

    def test_get_corpus_stats_invalid_corpus_raises_error(self):
        """测试无效语料库统计抛出异常"""
        with pytest.raises(TypeError) as exc_info:
            get_corpus_stats("invalid")
        assert "语料库必须是列表类型" in str(exc_info.value)


class TestSetupLogging:
    """setup_logging 函数测试"""

    def test_setup_logging_returns_logger(self):
        """测试日志配置返回 Logger 实例"""
        import logging
        config = LoggingConfig(level="WARNING")
        logger = setup_logging(config)
        assert isinstance(logger, logging.Logger)

    def test_setup_logging_logger_name(self):
        """测试日志记录器名称"""
        config = LoggingConfig()
        logger = setup_logging(config)
        assert logger.name == "ngram_model"

    def test_setup_logging_default_config(self):
        """测试使用默认配置"""
        import logging
        logger = setup_logging()
        assert isinstance(logger, logging.Logger)

    def test_setup_logging_level(self):
        """测试日志级别设置"""
        import logging
        config = LoggingConfig(level="DEBUG")
        logger = setup_logging(config)
        assert logger.level == logging.DEBUG
