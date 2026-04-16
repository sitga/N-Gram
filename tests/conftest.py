#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pytest 公共 fixtures 定义

提供测试所需的公共资源：语料库、配置、预训练模型等
"""

import sys
import os
import pytest
import logging

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    ModelConfig,
    GenerationConfig,
    DataConfig,
    LoggingConfig,
    CorpusConfig,
    SmoothingMethod,
    SamplingStrategy,
)
from utils import setup_logging
from ngram_model import NGramModel


@pytest.fixture(scope="function")
def small_corpus():
    """
    小型测试语料库 fixture
    
    包含 5-10 个短句，满足快速运行需求
    """
    return [
        list("今天天气很好"),
        list("明天会下雨"),
        list("天气真不错"),
        list("今天出去玩"),
        list("明天要上班"),
        list("后天去旅行"),
        list("昨天下雨了"),
    ]


@pytest.fixture(scope="module")
def large_corpus():
    """
    合成大型语料库 fixture
    
    模拟真实场景，用于集成测试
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
        "晚上一起看电影",
        "明天记得带文件",
        "谢谢你的帮助",
        "不客气应该的",
        "最近身体好吗",
        "一切都很顺利",
        "祝你生日快乐",
        "收到你的礼物了",
        "非常喜欢谢谢你",
        "好久不见甚是想念",
        "从前有座山",
        "山里有座庙",
        "庙里有个老和尚",
        "正在给小和尚讲故事",
        "故事的内容很有趣",
        "小和尚听得入迷",
        "夜幕降临星星出现",
        "月亮高挂在天空",
        "小河静静流淌着",
        "鱼儿在水中游动",
        "鸟儿归巢休息了",
        "花儿散发着香气",
        "小草随风摇摆",
        "大树提供阴凉",
        "孩子们在玩耍",
        "笑声回荡在田野",
        "农夫辛勤地耕作",
        "庄稼长得很好",
        "秋天收获的季节",
        "果实累累挂满枝头",
    ]
    return [list(s) for s in sentences]


@pytest.fixture(scope="function")
def model_config():
    """基础模型配置 fixture"""
    return ModelConfig(n=2, smoothing=SmoothingMethod.ADD_ONE)


@pytest.fixture(scope="function")
def generation_config():
    """基础生成配置 fixture"""
    return GenerationConfig(max_length=20, sampling_strategy=SamplingStrategy.WEIGHTED_RANDOM)


@pytest.fixture(scope="function")
def data_config():
    """基础数据配置 fixture"""
    return DataConfig(train_ratio=0.8, random_seed=42)


@pytest.fixture(scope="function")
def logging_config():
    """基础日志配置 fixture（WARNING 级别，减少测试输出）"""
    return LoggingConfig(level="WARNING", console_output=True)


@pytest.fixture(scope="function")
def logger(logging_config):
    """日志记录器 fixture"""
    return setup_logging(logging_config)


@pytest.fixture(scope="function")
def trained_bigram_model(model_config, generation_config, data_config, logger, small_corpus):
    """
    预训练的 2-Gram 模型 fixture
    
    直接用于预测/生成/评估测试
    """
    model = NGramModel(
        model_config=model_config,
        generation_config=generation_config,
        data_config=data_config,
        logger=logger
    )
    model.train(small_corpus)
    return model


@pytest.fixture(scope="function")
def untrained_model(model_config, generation_config, data_config, logger):
    """未训练的模型 fixture（用于测试异常场景）"""
    return NGramModel(
        model_config=model_config,
        generation_config=generation_config,
        data_config=data_config,
        logger=logger
    )


@pytest.fixture(scope="function")
def empty_corpus():
    """空语料库 fixture（用于测试异常场景）"""
    return []


@pytest.fixture(scope="function")
def invalid_corpus_not_list():
    """非列表类型语料库 fixture（用于测试异常场景）"""
    return "这不是一个列表"


@pytest.fixture(scope="function")
def invalid_corpus_with_empty_sentence():
    """包含空句子的语料库 fixture（用于测试异常场景）"""
    return [
        list("今天天气很好"),
        [],
        list("明天会下雨"),
    ]


@pytest.fixture(scope="function")
def invalid_corpus_with_non_string():
    """包含非字符串元素的语料库 fixture（用于测试异常场景）"""
    return [
        list("今天天气很好"),
        [1, 2, 3],
        list("明天会下雨"),
    ]


@pytest.fixture(scope="function")
def custom_corpus_config():
    """自定义语料库配置 fixture"""
    return CorpusConfig(sentences=[
        "人工智能改变世界",
        "机器学习是人工智能的分支",
        "深度学习是机器学习的一种方法",
        "神经网络模拟人脑结构",
        "自然语言处理让机器理解语言",
    ])
