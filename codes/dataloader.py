#!/usr/bin/python3
"""
数据加载器模块

本模块实现了知识图谱训练和测试的数据加载功能，包括：
- 训练数据集的负采样
- 测试数据集的过滤评估
- 双向批处理迭代器

主要类:
    TrainDataset: 训练数据集类，支持负采样
    TestDataset: 测试数据集类，支持过滤评估
    BidirectionalOneShotIterator: 双向迭代器，交替生成head-batch和tail-batch

作者: KG4Ex团队  
日期: 2023
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import numpy as np
import torch
from torch.utils.data import Dataset


class TrainDataset(Dataset):
    """
    训练数据集类
    
    为知识图谱嵌入学习提供训练数据，主要功能包括：
    1. 对每个正样本三元组生成负样本
    2. 计算子采样权重（类似Word2Vec的频率采样）
    3. 过滤掉已存在的真实三元组（避免将真实三元组作为负样本）
    
    Attributes:
        len (int): 数据集大小（三元组数量）
        triples (list): 三元组列表，每个元素为(head, relation, tail)
        triple_set (set): 三元组集合，用于快速查找
        nentity (int): 实体总数
        nrelation (int): 关系总数
        negative_sample_size (int): 每个正样本对应的负样本数量
        mode (str): 采样模式，'head-batch'或'tail-batch'
        count (dict): 三元组频率统计
        true_head (dict): 真实的头实体字典
        true_tail (dict): 真实的尾实体字典
    """
    
    def __init__(self, triples, nentity, nrelation, negative_sample_size, mode):
        """
        初始化训练数据集
        
        Args:
            triples (list): 三元组列表，每个元素为(head_id, relation_id, tail_id)
            nentity (int): 知识图谱中实体的总数
            nrelation (int): 知识图谱中关系的总数
            negative_sample_size (int): 为每个正样本生成的负样本数量
            mode (str): 负采样模式
                - 'head-batch': 替换头实体生成负样本
                - 'tail-batch': 替换尾实体生成负样本
        """
        self.len = len(triples)
        self.triples = triples
        self.triple_set = set(triples)  # 用于快速查找三元组是否存在
        self.nentity = nentity
        self.nrelation = nrelation
        self.negative_sample_size = negative_sample_size
        self.mode = mode
        
        # 计算三元组频率，用于子采样权重
        self.count = self.count_frequency(triples)
        
        # 构建真实头实体和尾实体的字典，用于过滤负采样
        self.true_head, self.true_tail = self.get_true_head_and_tail(self.triples)
        
    def __len__(self):
        """
        返回数据集大小
        
        Returns:
            int: 训练三元组的数量
        """
        return self.len
    
    def __getitem__(self, idx):
        """
        获取指定索引的训练样本
        
        该方法为每个正样本生成对应的负样本，并计算子采样权重。
        
        Args:
            idx (int): 样本索引
            
        Returns:
            tuple: 包含以下元素的元组
                - positive_sample (torch.LongTensor): 正样本三元组 [3]
                - negative_sample (torch.LongTensor): 负样本实体ID [negative_sample_size]
                - subsampling_weight (torch.Tensor): 子采样权重 [1]
                - mode (str): 采样模式
                
        Sampling Process:
            1. 随机采样实体作为候选负样本
            2. 过滤掉会形成真实三元组的实体
            3. 重复直到获得足够数量的负样本
        """
        # 获取正样本三元组
        positive_sample = self.triples[idx]

        head, relation, tail = positive_sample

        # 计算子采样权重
        # 使用(head, relation)和(tail, -relation-1)的出现频率
        # 频率越高的三元组权重越低，类似Word2Vec的负采样策略
        subsampling_weight = self.count[(head, relation)] + self.count[(tail, -relation-1)]
        subsampling_weight = torch.sqrt(1 / torch.Tensor([subsampling_weight]))
        
        # 负采样：生成negative_sample_size个负样本
        negative_sample_list = []
        negative_sample_size = 0

        while negative_sample_size < self.negative_sample_size:
            # 随机采样实体ID作为候选
            # 采样数量为negative_sample_size*2，因为会有一部分被过滤掉
            negative_sample = np.random.randint(self.nentity, size=self.negative_sample_size*2)
            
            if self.mode == 'head-batch':
                # head-batch模式：替换头实体
                # 过滤掉会形成真实三元组(?, relation, tail)的实体
                mask = np.in1d(
                    negative_sample, 
                    self.true_head[(relation, tail)],  # 获取所有真实的头实体
                    assume_unique=True, 
                    invert=True  # 反转mask，保留不在真实头实体中的候选
                )
            elif self.mode == 'tail-batch':
                # tail-batch模式：替换尾实体
                # 过滤掉会形成真实三元组(head, relation, ?)的实体
                mask = np.in1d(
                    negative_sample, 
                    self.true_tail[(head, relation)],  # 获取所有真实的尾实体
                    assume_unique=True, 
                    invert=True  # 反转mask，保留不在真实尾实体中的候选
                )
            else:
                raise ValueError('Training batch mode %s not supported' % self.mode)
            
            # 应用mask过滤
            negative_sample = negative_sample[mask]
            negative_sample_list.append(negative_sample)
            negative_sample_size += negative_sample.size
        
        # 合并所有负样本并截取到所需数量
        negative_sample = np.concatenate(negative_sample_list)[:self.negative_sample_size]

        # 转换为PyTorch张量
        negative_sample = torch.LongTensor(negative_sample)
        positive_sample = torch.LongTensor(positive_sample)
            
        return positive_sample, negative_sample, subsampling_weight, self.mode
    
    @staticmethod
    def collate_fn(data):
        """
        数据批处理函数
        
        将多个样本合并成一个批次，供DataLoader使用。
        
        Args:
            data (list): 样本列表，每个样本是__getitem__返回的tuple
            
        Returns:
            tuple: 批处理后的数据
                - positive_sample (torch.Tensor): [batch_size, 3]
                - negative_sample (torch.Tensor): [batch_size, negative_sample_size]
                - subsample_weight (torch.Tensor): [batch_size]
                - mode (str): 采样模式
        """
        positive_sample = torch.stack([_[0] for _ in data], dim=0)
        negative_sample = torch.stack([_[1] for _ in data], dim=0)
        subsample_weight = torch.cat([_[2] for _ in data], dim=0)
        mode = data[0][3]
        return positive_sample, negative_sample, subsample_weight, mode
    
    @staticmethod
    def count_frequency(triples, start=4):
        """
        统计三元组频率
        
        计算部分三元组（如(head, relation)或(tail, -relation)）的出现频率，
        用于计算子采样权重。频率统计从start开始，避免权重过大。
        
        Args:
            triples (list): 三元组列表
            start (int): 初始计数值，默认为4
            
        Returns:
            dict: 频率字典
                - key: (head, relation) 或 (tail, -relation-1)
                - value: 出现频率（整数）
                
        Note:
            使用-relation-1表示反向关系，这是知识图谱中常用的技巧。
            例如，如果relation=0表示"father_of"，则-1表示"son_of"。
        """
        count = {}
        for head, relation, tail in triples:
            # 统计(head, relation)的频率
            if (head, relation) not in count:
                count[(head, relation)] = start
            else:
                count[(head, relation)] += 1

            # 统计(tail, -relation-1)的频率（反向关系）
            if (tail, -relation-1) not in count:
                count[(tail, -relation-1)] = start
            else:
                count[(tail, -relation-1)] += 1
        return count
    
    @staticmethod
    def get_true_head_and_tail(triples):
        """
        构建真实头实体和尾实体的索引
        
        为每个(relation, tail)对构建所有可能的真实头实体集合，
        为每个(head, relation)对构建所有可能的真实尾实体集合。
        这些集合用于在负采样时过滤掉真实存在的三元组。
        
        Args:
            triples (list): 三元组列表，每个元素为(head, relation, tail)
            
        Returns:
            tuple: (true_head, true_tail)
                - true_head (dict): 
                    - key: (relation, tail)
                    - value: np.array，所有真实的头实体ID
                - true_tail (dict):
                    - key: (head, relation)  
                    - value: np.array，所有真实的尾实体ID
                    
        Example:
            如果有三元组: (0, 1, 2), (3, 1, 2)
            则 true_head[(1, 2)] = [0, 3]
            
            如果有三元组: (0, 1, 2), (0, 1, 4)
            则 true_tail[(0, 1)] = [2, 4]
        """
        
        true_head = {}
        true_tail = {}

        # 第一遍遍历：收集所有的头实体和尾实体
        for head, relation, tail in triples:
            # 为(head, relation)对记录所有可能的尾实体
            if (head, relation) not in true_tail:
                true_tail[(head, relation)] = []
            true_tail[(head, relation)].append(tail)
            
            # 为(relation, tail)对记录所有可能的头实体
            if (relation, tail) not in true_head:
                true_head[(relation, tail)] = []
            true_head[(relation, tail)].append(head)

        # 第二遍遍历：去重并转换为numpy数组（提高查找效率）
        for relation, tail in true_head:
            true_head[(relation, tail)] = np.array(list(set(true_head[(relation, tail)])))
        for head, relation in true_tail:
            true_tail[(head, relation)] = np.array(list(set(true_tail[(head, relation)])))                 

        return true_head, true_tail

    
class TestDataset(Dataset):
    """
    测试数据集类
    
    用于知识图谱链接预测的评估。对于每个测试三元组，生成所有可能的候选实体，
    并标记出哪些是真实存在的三元组（需要过滤）。
    
    Attributes:
        len (int): 测试三元组数量
        triple_set (set): 所有真实三元组的集合（训练+验证+测试）
        triples (list): 测试三元组列表
        nentity (int): 实体总数
        nrelation (int): 关系总数
        mode (str): 评估模式，'head-batch'或'tail-batch'
    """
    
    def __init__(self, triples, all_true_triples, nentity, nrelation, mode):
        """
        初始化测试数据集
        
        Args:
            triples (list): 测试三元组列表
            all_true_triples (list): 所有真实三元组（训练+验证+测试）
            nentity (int): 实体总数
            nrelation (int): 关系总数
            mode (str): 评估模式
                - 'head-batch': 预测头实体
                - 'tail-batch': 预测尾实体
        """
        self.len = len(triples)
        self.triple_set = set(all_true_triples)  # 用于过滤真实三元组
        self.triples = triples
        self.nentity = nentity
        self.nrelation = nrelation
        self.mode = mode

    def __len__(self):
        """
        返回测试集大小
        
        Returns:
            int: 测试三元组的数量
        """
        return self.len
    
    def __getitem__(self, idx):
        """
        获取测试样本
        
        对于一个测试三元组，生成所有可能的候选实体，并标记哪些是真实三元组。
        
        Args:
            idx (int): 样本索引
            
        Returns:
            tuple: 包含以下元素
                - positive_sample (torch.LongTensor): 测试三元组 [3]
                - negative_sample (torch.LongTensor): 所有候选实体ID [nentity]
                - filter_bias (torch.Tensor): 过滤标记 [nentity]
                    - 0: 该实体可以用于评估
                    - -1: 该实体会形成真实三元组，需要过滤
                - mode (str): 评估模式
                
        Evaluation Process:
            1. 对于head-batch: 枚举所有实体作为头实体候选
            2. 对于tail-batch: 枚举所有实体作为尾实体候选
            3. 标记会形成真实三元组的候选（filter_bias=-1）
            4. 这些被标记的候选在计算排名指标时会被过滤掉
        """
        head, relation, tail = self.triples[idx]

        if self.mode == 'head-batch':
            # head-batch模式：预测头实体
            # 枚举所有可能的头实体
            tmp = [(0, rand_head) if (rand_head, relation, tail) not in self.triple_set
                   else (-1, head) for rand_head in range(self.nentity)]
            # 确保真实的头实体被包含且不被过滤
            tmp[head] = (0, head)
            
        elif self.mode == 'tail-batch':
            # tail-batch模式：预测尾实体
            # 枚举所有可能的尾实体
            tmp = [(0, rand_tail) if (head, relation, rand_tail) not in self.triple_set
                   else (-1, tail) for rand_tail in range(self.nentity)]
            # 确保真实的尾实体被包含且不被过滤
            tmp[tail] = (0, tail)
        else:
            raise ValueError('negative batch mode %s not supported' % self.mode)
            
        # 转换为张量
        tmp = torch.LongTensor(tmp)            
        filter_bias = tmp[:, 0].float()  # 过滤标记：0表示可评估，-1表示需要过滤
        negative_sample = tmp[:, 1]      # 候选实体ID

        positive_sample = torch.LongTensor((head, relation, tail))
            
        return positive_sample, negative_sample, filter_bias, self.mode
    
    @staticmethod
    def collate_fn(data):
        """
        测试数据批处理函数
        
        Args:
            data (list): 样本列表
            
        Returns:
            tuple: 批处理后的数据
                - positive_sample (torch.Tensor): [batch_size, 3]
                - negative_sample (torch.Tensor): [batch_size, nentity]
                - filter_bias (torch.Tensor): [batch_size, nentity]
                - mode (str): 评估模式
        """
        positive_sample = torch.stack([_[0] for _ in data], dim=0)
        negative_sample = torch.stack([_[1] for _ in data], dim=0)
        filter_bias = torch.stack([_[2] for _ in data], dim=0)
        mode = data[0][3]
        return positive_sample, negative_sample, filter_bias, mode
    

class BidirectionalOneShotIterator(object):
    """
    双向单次迭代器
    
    该迭代器交替从head-batch和tail-batch数据加载器中获取数据，
    确保模型在训练时能够均衡地学习头实体和尾实体的预测。
    
    Attributes:
        iterator_head (generator): head-batch数据迭代器
        iterator_tail (generator): tail-batch数据迭代器
        step (int): 当前步数，用于决定使用哪个迭代器
        
    Example:
        >>> dataloader_head = DataLoader(train_dataset_head, ...)
        >>> dataloader_tail = DataLoader(train_dataset_tail, ...)
        >>> iterator = BidirectionalOneShotIterator(dataloader_head, dataloader_tail)
        >>> for i in range(100):
        ...     batch = next(iterator)  # 交替获取head和tail批次
    """
    
    def __init__(self, dataloader_head, dataloader_tail):
        """
        初始化双向迭代器
        
        Args:
            dataloader_head (DataLoader): head-batch数据加载器
            dataloader_tail (DataLoader): tail-batch数据加载器
        """
        self.iterator_head = self.one_shot_iterator(dataloader_head)
        self.iterator_tail = self.one_shot_iterator(dataloader_tail)
        self.step = 0
        
    def __next__(self):
        """
        获取下一个批次数据
        
        交替返回head-batch和tail-batch数据。
        偶数步返回head-batch，奇数步返回tail-batch。
        
        Returns:
            tuple: 训练批次数据
                - positive_sample: 正样本三元组
                - negative_sample: 负样本实体
                - subsampling_weight: 子采样权重
                - mode: 'head-batch' 或 'tail-batch'
        """
        self.step += 1
        if self.step % 2 == 0:
            # 偶数步：使用head-batch
            data = next(self.iterator_head)
        else:
            # 奇数步：使用tail-batch
            data = next(self.iterator_tail)
        return data
    
    @staticmethod
    def one_shot_iterator(dataloader):
        """
        将PyTorch DataLoader转换为无限迭代器
        
        当DataLoader的一个epoch结束后，自动开始新的epoch，
        实现无限循环迭代，适用于训练过程。
        
        Args:
            dataloader (DataLoader): PyTorch数据加载器
            
        Yields:
            任何DataLoader产生的数据批次
            
        Note:
            这是一个生成器函数，会无限循环产生数据。
            使用时通过next()函数获取下一个批次。
        """
        while True:
            for data in dataloader:
                yield data
