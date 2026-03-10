#!/usr/bin/python3
"""
知识图谱嵌入模型模块

本模块实现了知识图谱嵌入学习的核心模型，包括：
- TransE: 基于平移的知识图谱嵌入模型
- RotatE: 基于旋转的知识图谱嵌入模型

主要类:
    KGEModel: 知识图谱嵌入模型的主类

作者: KG4Ex团队
日期: 2023
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import logging
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader
from dataloader import TestDataset


class KGEModel(nn.Module):
    """
    知识图谱嵌入模型类
    
    支持多种知识图谱嵌入方法，包括TransE和RotatE。模型通过学习实体和关系的低维稠密向量表示，
    来捕捉知识图谱中的结构信息，用于链接预测、实体对齐等下游任务。
    
    Attributes:
        model_name (str): 模型名称，如'TransE'或'RotatE'
        nentity (int): 实体总数
        nrelation (int): 关系总数
        hidden_dim (int): 嵌入向量维度
        gamma (nn.Parameter): margin参数，控制正负样本的距离
        epsilon (float): 数值稳定性参数
        entity_embedding (nn.Parameter): 实体嵌入矩阵 [nentity, entity_dim]
        relation_embedding (nn.Parameter): 关系嵌入矩阵 [nrelation, relation_dim]
    """
    
    def __init__(self, model_name, nentity, nrelation, hidden_dim, gamma, triplere_u,
                 double_entity_embedding=False, double_relation_embedding=False):
        """
        初始化知识图谱嵌入模型
        
        Args:
            model_name (str): 模型名称，可选'TransE'或'RotatE'
            nentity (int): 知识图谱中实体的总数
            nrelation (int): 知识图谱中关系的总数
            hidden_dim (int): 嵌入向量的维度大小
            gamma (float): margin参数，用于评分函数中
            triplere_u (float): TripleRE模型的参数（保留）
            double_entity_embedding (bool): 是否使用双倍维度的实体嵌入（用于RotatE）
            double_relation_embedding (bool): 是否使用双倍维度的关系嵌入
            
        Raises:
            ValueError: 如果model_name不在支持的模型列表中
            ValueError: 如果RotatE模型没有启用double_entity_embedding
        """
        super(KGEModel, self).__init__()
        self.model_name = model_name
        self.nentity = nentity
        self.nrelation = nrelation
        self.hidden_dim = hidden_dim
        self.epsilon = 2.0  # 用于初始化的数值稳定性参数
        self.u = triplere_u
        
        # gamma作为固定参数，不参与训练
        self.gamma = nn.Parameter(
            torch.Tensor([gamma]), 
            requires_grad=False
        )
        
        # 计算嵌入向量的初始化范围
        self.embedding_range = nn.Parameter(
            torch.Tensor([(self.gamma.item() + self.epsilon) / hidden_dim]), 
            requires_grad=False
        )
        
        # 根据是否使用双倍嵌入确定实际维度
        self.entity_dim = hidden_dim * 2 if double_entity_embedding else hidden_dim
        self.relation_dim = hidden_dim * 2 if double_relation_embedding else hidden_dim

        # 初始化实体嵌入矩阵
        self.entity_embedding = nn.Parameter(torch.zeros(nentity, self.entity_dim))
        nn.init.uniform_(
            tensor=self.entity_embedding,
            a=-self.embedding_range.item(),
            b=self.embedding_range.item()
        )

        # 初始化关系嵌入矩阵
        self.relation_embedding = nn.Parameter(torch.zeros(nrelation, self.relation_dim))
        nn.init.uniform_(
            tensor=self.relation_embedding,
            a=-self.embedding_range.item(),
            b=self.embedding_range.item()
        )

        # 验证模型名称是否支持
        if model_name not in ['TransE', 'RotatE']:
            raise ValueError('model %s not supported' % model_name)
            
        # RotatE模型必须使用双倍实体嵌入
        if model_name == 'RotatE' and (not double_entity_embedding or double_relation_embedding):
            raise ValueError('RotatE should use --double_entity_embedding')

    def forward(self, sample, mode='single'):
        """
        前向传播函数，计算三元组的评分
        
        Args:
            sample: 输入样本
                - 在'single'模式下: 形状为[batch_size, 3]的张量，每行为[head, relation, tail]
                - 在'head-batch'或'tail-batch'模式下: 元组(positive_sample, negative_sample)
                    - positive_sample: [batch_size, 3]
                    - negative_sample: [batch_size, negative_sample_size]
            mode (str): 批处理模式
                - 'single': 单个三元组评分
                - 'head-batch': 批量替换头实体（用于负采样）
                - 'tail-batch': 批量替换尾实体（用于负采样）
                
        Returns:
            torch.Tensor: 三元组的评分张量
                - 'single'模式: [batch_size, 1]
                - 'head-batch'/'tail-batch'模式: [batch_size, negative_sample_size]
                评分越高表示三元组越可能为真
                
        Raises:
            ValueError: 如果mode不在支持的模式列表中
        """

        if mode == 'single':
            # 单个三元组模式：直接评分
            batch_size, negative_sample_size = sample.size(0), 1
            
            # 根据索引选取头实体嵌入 [batch_size, 1, hidden_dim]
            head = torch.index_select(
                self.entity_embedding, 
                dim=0, 
                index=sample[:, 0]
            ).unsqueeze(1)
            
            # 根据索引选取关系嵌入 [batch_size, 1, hidden_dim]
            relation = torch.index_select(
                self.relation_embedding, 
                dim=0, 
                index=sample[:, 1]
            ).unsqueeze(1)
            
            # 根据索引选取尾实体嵌入 [batch_size, 1, hidden_dim]
            tail = torch.index_select(
                self.entity_embedding, 
                dim=0, 
                index=sample[:, 2]
            ).unsqueeze(1)
            
        elif mode == 'head-batch':
            # 头实体批处理模式：固定关系和尾实体，批量测试不同的头实体
            tail_part, head_part = sample
            batch_size, negative_sample_size = head_part.size(0), head_part.size(1)
            
            # 批量获取头实体嵌入 [batch_size, negative_sample_size, hidden_dim]
            head = torch.index_select(
                self.entity_embedding, 
                dim=0, 
                index=head_part.view(-1)
            ).view(batch_size, negative_sample_size, -1)
            
            # 获取关系嵌入 [batch_size, 1, hidden_dim]
            relation = torch.index_select(
                self.relation_embedding, 
                dim=0, 
                index=tail_part[:, 1]
            ).unsqueeze(1)
            
            # 获取尾实体嵌入 [batch_size, 1, hidden_dim]
            tail = torch.index_select(
                self.entity_embedding, 
                dim=0, 
                index=tail_part[:, 2]
            ).unsqueeze(1)
            
        elif mode == 'tail-batch':
            # 尾实体批处理模式：固定头实体和关系，批量测试不同的尾实体
            head_part, tail_part = sample
            batch_size, negative_sample_size = tail_part.size(0), tail_part.size(1)
            
            # 获取头实体嵌入 [batch_size, 1, hidden_dim]
            head = torch.index_select(
                self.entity_embedding, 
                dim=0, 
                index=head_part[:, 0]
            ).unsqueeze(1)
            
            # 获取关系嵌入 [batch_size, 1, hidden_dim]
            relation = torch.index_select(
                self.relation_embedding,
                dim=0,
                index=head_part[:, 1]
            ).unsqueeze(1)
            
            # 批量获取尾实体嵌入 [batch_size, negative_sample_size, hidden_dim]
            tail = torch.index_select(
                self.entity_embedding, 
                dim=0, 
                index=tail_part.view(-1)
            ).view(batch_size, negative_sample_size, -1)
            
        else:
            raise ValueError('mode %s not supported' % mode)
            
        # 根据模型类型调用相应的评分函数
        model_func = {
            'TransE': self.TransE,
            'RotatE': self.RotatE,
        }
        
        if self.model_name in model_func:
            score = model_func[self.model_name](head, relation, tail, mode)
        else:
            raise ValueError('model %s not supported' % self.model_name)
        
        return score
    
    def TransE(self, head, relation, tail, mode):
        """
        TransE评分函数
        
        TransE假设关系是实体空间中的平移操作：head + relation ≈ tail
        评分函数为：γ - ||head + relation - tail||₁
        
        Args:
            head (torch.Tensor): 头实体嵌入 [batch_size, negative_sample_size, hidden_dim]
            relation (torch.Tensor): 关系嵌入 [batch_size, 1, hidden_dim]
            tail (torch.Tensor): 尾实体嵌入 [batch_size, negative_sample_size, hidden_dim]
            mode (str): 批处理模式
            
        Returns:
            torch.Tensor: 评分张量 [batch_size, negative_sample_size]
                评分越高表示三元组越可能为真
        """
        if mode == 'head-batch':
            # head-batch模式：计算 head + (relation - tail)
            score = head + (relation - tail)
        else:
            # single和tail-batch模式：计算 (head + relation) - tail
            score = (head + relation) - tail

        # 计算L1范数距离，并用gamma减去得到最终评分
        # gamma是一个固定的margin参数，距离越小，评分越高
        score = self.gamma.item() - torch.norm(score, p=1, dim=2)
        return score

    def RotatE(self, head, relation, tail, mode):
        """
        RotatE评分函数
        
        RotatE将关系建模为复数空间中的旋转操作。
        实体和尾实体都用复数表示，关系表示为旋转角度。
        
        数学表示：tail = head ∘ relation （复数乘法）
        其中 ∘ 表示复数的Hadamard乘积
        
        Args:
            head (torch.Tensor): 头实体嵌入 [batch_size, negative_sample_size, hidden_dim*2]
                前半部分是实部，后半部分是虚部
            relation (torch.Tensor): 关系嵌入 [batch_size, 1, hidden_dim*2]
                表示为相位角度
            tail (torch.Tensor): 尾实体嵌入 [batch_size, negative_sample_size, hidden_dim*2]
                前半部分是实部，后半部分是虚部
            mode (str): 批处理模式
            
        Returns:
            torch.Tensor: 评分张量 [batch_size, negative_sample_size]
                评分越高表示三元组越可能为真
        """
        pi = 3.14159265358979323846
        
        # 将头实体嵌入分为实部和虚部
        re_head, im_head = torch.chunk(head, 2, dim=2)
        # 将尾实体嵌入分为实部和虚部
        re_tail, im_tail = torch.chunk(tail, 2, dim=2)

        # 将关系的相位角度归一化到[-π, π]区间
        phase_relation = relation / (self.embedding_range.item() / pi)

        # 将相位转换为复数的实部和虚部（欧拉公式：e^(iθ) = cos(θ) + i*sin(θ)）
        re_relation = torch.cos(phase_relation)
        im_relation = torch.sin(phase_relation)

        if mode == 'head-batch':
            # head-batch模式：已知relation和tail，求head
            # head = tail ∘ relation^(-1)
            # 复数除法等价于乘以共轭
            re_score = re_relation * re_tail + im_relation * im_tail
            im_score = re_relation * im_tail - im_relation * re_tail
            re_score = re_score - re_head
            im_score = im_score - im_head
        else:
            # single和tail-batch模式：已知head和relation，求tail
            # tail = head ∘ relation
            # 复数乘法：(a+bi)(c+di) = (ac-bd) + (ad+bc)i
            re_score = re_head * re_relation - im_head * im_relation
            im_score = re_head * im_relation + im_head * re_relation
            re_score = re_score - re_tail
            im_score = im_score - im_tail

        # 计算复数的模（距离）
        score = torch.stack([re_score, im_score], dim=0)
        score = score.norm(dim=0)

        # 用gamma减去距离得到最终评分
        score = self.gamma.item() - score.sum(dim=2)
        return score

    @staticmethod
    def train_step(model, optimizer, train_iterator, args):
        """
        执行一次训练步骤
        
        该函数执行一个完整的训练迭代，包括：
        1. 获取一个批次的训练数据
        2. 前向传播计算损失
        3. 反向传播更新参数
        
        Args:
            model (KGEModel): 要训练的模型实例
            optimizer (torch.optim.Optimizer): 优化器（如Adam）
            train_iterator (Iterator): 训练数据迭代器
            args (argparse.Namespace): 训练配置参数，包含：
                - cuda (bool): 是否使用GPU
                - negative_adversarial_sampling (bool): 是否使用对抗负采样
                - adversarial_temperature (float): 对抗采样温度参数
                - uni_weight (bool): 是否使用均匀权重
                - regularization (float): 正则化系数
                
        Returns:
            dict: 包含训练日志信息的字典
                - 'positive_sample_loss': 正样本损失
                - 'negative_sample_loss': 负样本损失  
                - 'loss': 总损失
                - 'regularization': 正则化损失（如果使用）
                
        Training Process:
            损失函数 = -(log σ(正样本得分) + log σ(-负样本得分))
            其中 σ 是sigmoid函数
        """

        # 设置模型为训练模式
        model.train()

        # 梯度清零
        optimizer.zero_grad()

        # 从迭代器获取下一批数据
        # positive_sample: [batch_size, 3] 正样本三元组
        # negative_sample: [batch_size, negative_sample_size] 负样本实体ID
        # subsampling_weight: [batch_size] 子采样权重
        # mode: 'head-batch' 或 'tail-batch'
        positive_sample, negative_sample, subsampling_weight, mode = next(train_iterator)

        # 将数据移到GPU（如果可用）
        if args.cuda:
            positive_sample = positive_sample.cuda()
            negative_sample = negative_sample.cuda()
            subsampling_weight = subsampling_weight.cuda()

        # 计算负样本的评分
        negative_score = model((positive_sample, negative_sample), mode=mode)

        if args.negative_adversarial_sampling:
            # 自适应负采样：给难分的负样本更高的权重
            # 使用softmax将负样本评分转换为权重分布
            # temperature参数控制分布的尖锐程度
            negative_score = (F.softmax(negative_score * args.adversarial_temperature, dim=1).detach() 
                              * F.logsigmoid(-negative_score)).sum(dim=1)
        else:
            # 普通负采样：所有负样本权重相等
            negative_score = F.logsigmoid(-negative_score).mean(dim=1)

        # 计算正样本的评分
        positive_score = model(positive_sample)

        # 应用sigmoid激活函数
        positive_score = F.logsigmoid(positive_score).squeeze(dim=1)

        if args.uni_weight:
            # 使用均匀权重：直接计算平均损失
            positive_sample_loss = -positive_score.mean()
            negative_sample_loss = -negative_score.mean()
        else:
            # 使用子采样权重：类似Word2Vec的频率采样
            # 常见的三元组会被降权，稀有的三元组会被增权
            positive_sample_loss = -(subsampling_weight * positive_score).sum() / subsampling_weight.sum()
            negative_sample_loss = -(subsampling_weight * negative_score).sum() / subsampling_weight.sum()

        # 总损失 = 正样本损失 + 负样本损失
        loss = (positive_sample_loss + negative_sample_loss) / 2
        
        if args.regularization != 0.0:
            # 添加L3正则化（用于ComplEx和DistMult模型）
            # 防止嵌入向量过大，提高模型泛化能力
            regularization = args.regularization * (
                model.entity_embedding.norm(p=3)**3 + 
                model.relation_embedding.norm(p=3).norm(p=3)**3
            )
            loss = loss + regularization
            regularization_log = {'regularization': regularization.item()}
        else:
            regularization_log = {}
            
        # 反向传播计算梯度
        loss.backward()

        # 更新模型参数
        optimizer.step()

        # 构建日志字典
        log = {
            **regularization_log,
            'positive_sample_loss': positive_sample_loss.item(),
            'negative_sample_loss': negative_sample_loss.item(),
            'loss': loss.item()
        }

        return log
