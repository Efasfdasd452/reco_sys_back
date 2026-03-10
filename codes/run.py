#!/usr/bin/python3
"""
知识图谱嵌入模型训练主程序

本脚本用于训练知识图谱嵌入模型（如TransE、RotatE）。
主要功能包括：
- 命令行参数解析
- 数据加载和预处理
- 模型训练和checkpoint保存
- 训练日志记录

使用示例:
    python run.py --do_train --cuda --data_path ../data/algebra2005 \\
                  --model TransE -b 1024 -d 1000 -g 12.0 -a 1.0 \\
                  -lr 0.001 -adv -save models/algebra2005/TransE_adv

作者: KG4Ex团队
日期: 2023
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import json
import logging
import os
import random

import numpy as np
import torch
import pandas as pd
from torch.utils.data import DataLoader

from model import KGEModel
from dataloader import TrainDataset, TestDataset
from dataloader import BidirectionalOneShotIterator


def parse_args(args=None):
    """
    解析命令行参数
    
    Args:
        args (list, optional): 参数列表。如果为None，则从sys.argv读取
        
    Returns:
        argparse.Namespace: 解析后的参数对象，包含所有配置
        
    配置参数说明:
        模型参数:
            --model: 模型类型，'TransE'或'RotatE'
            -d/--hidden_dim: 嵌入向量维度
            -g/--gamma: margin参数
            -de/--double_entity_embedding: 是否使用双倍实体嵌入（RotatE需要）
            -dr/--double_relation_embedding: 是否使用双倍关系嵌入
            
        训练参数:
            -b/--batch_size: 批次大小
            -n/--negative_sample_size: 负采样数量
            -lr/--learning_rate: 学习率
            --max_steps: 最大训练步数
            --warm_up_steps: 学习率预热步数
            -adv/--negative_adversarial_sampling: 是否使用对抗负采样
            -a/--adversarial_temperature: 对抗采样温度
            --uni_weight: 是否使用均匀权重
            -r/--regularization: 正则化系数
            
        数据参数:
            --data_path: 数据文件路径
            --countries: 是否使用Countries数据集
            
        其他:
            --cuda: 是否使用GPU
            --do_train: 执行训练
            --do_valid: 执行验证
            --do_test: 执行测试
            -save/--save_path: 模型保存路径
            -init/--init_checkpoint: 从checkpoint恢复训练
    """
    parser = argparse.ArgumentParser(
        description='Training and Testing Knowledge Graph Embedding Models',
        usage='train.py [<args>] [-h | --help]'
    )

    # 硬件配置
    parser.add_argument('--cuda', action='store_true', help='use GPU')
    
    # 运行模式
    parser.add_argument('--do_train', action='store_true', help='执行训练')
    parser.add_argument('--do_valid', action='store_true', help='执行验证')
    parser.add_argument('--do_test', action='store_true', help='执行测试')
    parser.add_argument('--evaluate_train', action='store_true', help='在训练数据上评估')
    
    # 数据集配置
    parser.add_argument('--countries', action='store_true', help='使用Countries S1/S2/S3数据集')
    parser.add_argument('--regions', type=int, nargs='+', default=None, 
                        help='Countries数据集的区域ID，不要手动设置')
    parser.add_argument('--data_path', type=str, default=None, help='数据文件路径')
    
    # 模型配置
    parser.add_argument('--model', default='TransE', type=str, 
                        help='模型类型: TransE或RotatE')
    parser.add_argument('-de', '--double_entity_embedding', action='store_true',
                        help='使用双倍实体嵌入维度（RotatE必需）')
    parser.add_argument('-dr', '--double_relation_embedding', action='store_true',
                        help='使用双倍关系嵌入维度')
    
    # 训练超参数
    parser.add_argument('-n', '--negative_sample_size', default=256, type=int,
                        help='每个正样本的负样本数量')
    parser.add_argument('-d', '--hidden_dim', default=500, type=int,
                        help='嵌入向量维度')
    parser.add_argument('-g', '--gamma', default=12.0, type=float,
                        help='margin参数，用于评分函数')
    parser.add_argument('-adv', '--negative_adversarial_sampling', action='store_true',
                        help='使用自适应负采样策略')
    parser.add_argument('-a', '--adversarial_temperature', default=1.0, type=float,
                        help='对抗采样的温度参数，控制采样分布')
    parser.add_argument('-b', '--batch_size', default=1024, type=int,
                        help='训练批次大小')
    parser.add_argument('-r', '--regularization', default=0.0, type=float,
                        help='L3正则化系数')
    parser.add_argument('-3u', '--triplere_u', default=1.0, type=float,
                        help='TripleRE模型参数（保留）')
    parser.add_argument('--test_batch_size', default=4, type=int, 
                        help='验证/测试的批次大小')
    parser.add_argument('--uni_weight', action='store_true', 
                        help='使用均匀权重，否则使用类似word2vec的子采样权重')
    
    # 优化器配置
    parser.add_argument('-lr', '--learning_rate', default=0.0001, type=float,
                        help='初始学习率')
    parser.add_argument('-cpu', '--cpu_num', default=10, type=int,
                        help='CPU线程数，用于数据加载')
    
    # Checkpoint配置
    parser.add_argument('-init', '--init_checkpoint', default=None, type=str,
                        help='从checkpoint恢复训练的路径')
    parser.add_argument('-save', '--save_path', default=None, type=str,
                        help='模型保存路径')
    parser.add_argument('--max_steps', default=30000, type=int,
                        help='最大训练步数')
    parser.add_argument('--warm_up_steps', default=None, type=int,
                        help='学习率预热步数，默认为max_steps的一半')
    
    # 日志配置
    parser.add_argument('--save_checkpoint_steps', default=100, type=int,
                        help='每隔多少步保存checkpoint')
    parser.add_argument('--valid_steps', default=10000, type=int,
                        help='每隔多少步进行验证')
    parser.add_argument('--log_steps', default=100, type=int, 
                        help='每隔多少步记录训练日志')
    parser.add_argument('--test_log_steps', default=1000, type=int, 
                        help='每隔多少步记录验证/测试日志')
    
    # 自动设置的参数（不要手动设置）
    parser.add_argument('--nentity', type=int, default=0, 
                        help='实体总数，自动从数据中读取，不要手动设置')
    parser.add_argument('--nrelation', type=int, default=0, 
                        help='关系总数，自动从数据中读取，不要手动设置')
    
    return parser.parse_args(args)


def override_config(args):
    """
    从checkpoint覆盖模型配置
    
    当从checkpoint恢复训练时，需要使用与原始训练相同的模型配置。
    该函数从checkpoint目录的config.json中读取配置并覆盖当前参数。
    
    Args:
        args (argparse.Namespace): 当前命令行参数
        
    Side Effects:
        直接修改args对象的以下属性：
        - countries: 数据集类型
        - data_path: 数据路径（如果未指定）
        - model: 模型类型
        - double_entity_embedding: 嵌入配置
        - double_relation_embedding: 嵌入配置
        - hidden_dim: 嵌入维度
        - test_batch_size: 测试批次大小
    """
    
    # 读取保存的配置文件
    with open(os.path.join(args.init_checkpoint, 'config.json'), 'r') as fjson:
        argparse_dict = json.load(fjson)
    
    # 覆盖模型配置
    args.countries = argparse_dict['countries']
    if args.data_path is None:
        args.data_path = argparse_dict['data_path']
    args.model = argparse_dict['model']
    args.double_entity_embedding = argparse_dict['double_entity_embedding']
    args.double_relation_embedding = argparse_dict['double_relation_embedding']
    args.hidden_dim = argparse_dict['hidden_dim']
    args.test_batch_size = argparse_dict['test_batch_size']


def save_model(model, optimizer, save_variable_list, args):
    """
    保存模型checkpoint
    
    保存模型参数、优化器状态、训练配置和嵌入向量到指定目录。
    
    Args:
        model (KGEModel): 要保存的模型实例
        optimizer (torch.optim.Optimizer): 优化器实例
        save_variable_list (dict): 要保存的其他变量，包括：
            - step: 当前训练步数
            - current_learning_rate: 当前学习率
            - warm_up_steps: 预热步数
        args (argparse.Namespace): 训练配置参数
        
    保存的文件:
        {save_path}/config.json: 训练配置（JSON格式）
        {save_path}/checkpoint: 模型和优化器状态（PyTorch格式）
        {save_path}/entity_embedding.npy: 实体嵌入矩阵（NumPy格式）
        {save_path}/relation_embedding.npy: 关系嵌入矩阵（NumPy格式）
        
    Note:
        实体和关系嵌入单独保存为.npy文件，方便后续使用（如推荐系统）
    """
    
    # 保存训练配置为JSON
    argparse_dict = vars(args)
    with open(os.path.join(args.save_path, 'config.json'), 'w') as fjson:
        json.dump(argparse_dict, fjson)

    # 保存模型和优化器状态
    torch.save({
        **save_variable_list,  # 包含step, learning_rate等
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict()},
        os.path.join(args.save_path, 'checkpoint')
    )
    
    # 单独保存实体嵌入（转换为numpy数组）
    entity_embedding = model.entity_embedding.detach().cpu().numpy()
    np.save(
        os.path.join(args.save_path, 'entity_embedding'), 
        entity_embedding
    )
    
    # 单独保存关系嵌入（转换为numpy数组）
    relation_embedding = model.relation_embedding.detach().cpu().numpy()
    np.save(
        os.path.join(args.save_path, 'relation_embedding'), 
        relation_embedding
    )


def read_triple(file_path, entity2id, relation2id):
    """
    读取三元组文件并转换为ID表示
    
    Args:
        file_path (str): 三元组文件路径，格式为：head\trelation\ttail
        entity2id (dict): 实体名到ID的映射字典
        relation2id (dict): 关系名到ID的映射字典
        
    Returns:
        list: 三元组列表，每个元素为(head_id, relation_id, tail_id)的元组
        
    文件格式示例:
        entity1\trelation1\tentity2
        entity3\trelation2\tentity4
        ...
    """
    triples = []
    with open(file_path) as fin:
        for line in fin:
            h, r, t = line.strip().split('\t')
            # 将实体和关系名转换为ID
            triples.append((entity2id[h], relation2id[r], entity2id[t]))
    return triples


def set_logger(args):
    """
    配置日志系统
    
    设置日志输出到文件和控制台，支持训练和测试两种模式。
    
    Args:
        args (argparse.Namespace): 训练配置参数，需要包含：
            - do_train: 是否为训练模式
            - save_path: 模型保存路径
            - init_checkpoint: checkpoint路径
            
    日志配置:
        - 格式: 时间戳 日志级别 消息内容
        - 级别: INFO
        - 输出: 文件和控制台
        - 文件名: train.log（训练）或test.log（测试）
    """

    # 根据运行模式确定日志文件名
    if args.do_train:
        log_file = os.path.join(args.save_path or args.init_checkpoint, 'train.log')
    else:
        log_file = os.path.join(args.save_path or args.init_checkpoint, 'test.log')

    # 配置文件日志
    logging.basicConfig(
        format='%(asctime)s %(levelname)-8s %(message)s',
        level=logging.INFO,
        datefmt='%Y-%m-%d %H:%M:%S',
        filename=log_file,
        filemode='w'  # 覆盖写入
    )
    
    # 配置控制台日志
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s %(levelname)-8s %(message)s')
    console.setFormatter(formatter)
    logging.getLogger('').addHandler(console)


def log_metrics(mode, step, metrics):
    """
    记录评估指标
    
    将评估指标格式化后写入日志。
    
    Args:
        mode (str): 评估模式，如'Training average', 'Valid', 'Test'
        step (int): 当前训练步数
        metrics (dict): 指标字典
            - key: 指标名称（如'loss', 'mrr', 'hits@1'）
            - value: 指标值（float）
            
    日志格式:
        {mode} {metric} at step {step}: {value}
        
    示例:
        Training average loss at step 1000: 2.345
        Valid MRR at step 5000: 0.432
    """
    for metric in metrics:
        logging.info('%s %s at step %d: %f' % (mode, metric, step, metrics[metric]))


def run_evaluation(model, test_triples, all_true_triples, entity2id, relation2id, args):
    """
    在测试集或验证集上评估模型，计算 MRR 和 Hits@k。
    
    Args:
        model: KGEModel 实例
        test_triples: 测试/验证三元组列表 [(h,r,t), ...]
        all_true_triples: 用于过滤的真实三元组集合（训练+验证+测试）
        entity2id, relation2id: 实体/关系映射
        args: 配置参数
        
    Returns:
        dict: {'MRR', 'Hits@1', 'Hits@3', 'Hits@10'}
    """
    model.eval()
    nentity = args.nentity
    nrelation = args.nrelation
    
    test_dataset_head = TestDataset(test_triples, all_true_triples, nentity, nrelation, 'head-batch')
    test_dataset_tail = TestDataset(test_triples, all_true_triples, nentity, nrelation, 'tail-batch')
    
    test_dataloader_head = DataLoader(
        test_dataset_head,
        batch_size=args.test_batch_size,
        num_workers=max(1, args.cpu_num // 2),
        collate_fn=TestDataset.collate_fn
    )
    test_dataloader_tail = DataLoader(
        test_dataset_tail,
        batch_size=args.test_batch_size,
        num_workers=max(1, args.cpu_num // 2),
        collate_fn=TestDataset.collate_fn
    )
    
    ranks = []  # 每个三元组对应 (1/rank_head + 1/rank_tail) / 2 的 MRR 贡献，这里先存 rank 再统一算
    rank_head_list = []
    rank_tail_list = []
    
    with torch.no_grad():
        for (pos_h, neg_h, bias_h, _), (pos_t, neg_t, bias_t, _) in zip(
            test_dataloader_head, test_dataloader_tail
        ):
            if args.cuda:
                pos_h  = pos_h.cuda();  neg_h  = neg_h.cuda();  bias_h = bias_h.cuda()
                pos_t  = pos_t.cuda();  neg_t  = neg_t.cuda();  bias_t = bias_t.cuda()

            # head-batch: 固定 relation+tail，预测头实体
            score_head = model((pos_h, neg_h), mode='head-batch')
            score_head += bias_h * 1e10
            rank_head = (score_head > score_head.gather(
                1, pos_h[:, 0].unsqueeze(1)).expand_as(score_head)).sum(dim=1) + 1

            # tail-batch: 固定 head+relation，预测尾实体
            score_tail = model((pos_t, neg_t), mode='tail-batch')
            score_tail += bias_t * 1e10
            rank_tail = (score_tail > score_tail.gather(
                1, pos_t[:, 2].unsqueeze(1)).expand_as(score_tail)).sum(dim=1) + 1

            rank_head_list.extend(rank_head.cpu().numpy().tolist())
            rank_tail_list.extend(rank_tail.cpu().numpy().tolist())
    
    for i in range(len(rank_head_list)):
        r_h, r_t = rank_head_list[i], rank_tail_list[i]
        ranks.append((1.0 / r_h + 1.0 / r_t) / 2)
    
    ranks = np.array(ranks)
    mrr = np.mean(ranks)
    rank_head_arr = np.array(rank_head_list)
    rank_tail_arr = np.array(rank_tail_list)
    hits_at_1  = (np.mean(rank_head_arr <= 1)  + np.mean(rank_tail_arr <= 1))  / 2
    hits_at_3  = (np.mean(rank_head_arr <= 3)  + np.mean(rank_tail_arr <= 3))  / 2
    hits_at_10 = (np.mean(rank_head_arr <= 10) + np.mean(rank_tail_arr <= 10)) / 2

    return {'MRR': mrr, 'Hits@1': hits_at_1, 'Hits@3': hits_at_3, 'Hits@10': hits_at_10}


def main(args):
    """
    主训练函数
    
    执行完整的模型训练流程，包括：
    1. 数据加载和预处理
    2. 模型初始化
    3. 训练循环
    4. Checkpoint保存
    
    Args:
        args (argparse.Namespace): 命令行参数
        
    Raises:
        ValueError: 当参数配置不正确时抛出异常
        
    训练流程:
        1. 验证参数配置
        2. 加载实体和关系字典
        3. 读取训练三元组
        4. 初始化模型和优化器
        5. 训练循环：
           - 前向传播
           - 计算损失
           - 反向传播
           - 更新参数
           - 定期保存checkpoint
           - 定期记录日志
        6. 保存最终模型
    """
    
    # ========== 参数验证 ==========
    if (not args.do_train) and (not args.do_valid) and (not args.do_test):
        raise ValueError('至少选择一种模式: train/valid/test')
    
    if args.init_checkpoint:
        # 从checkpoint恢复训练
        override_config(args)
    elif args.data_path is None:
        raise ValueError('必须指定--data_path或--init_checkpoint')

    if args.do_train and args.save_path is None:
        raise ValueError('训练模式下必须指定--save_path')
    
    # 创建保存目录
    if args.save_path and not os.path.exists(args.save_path):
        os.makedirs(args.save_path)
    
    # 配置日志系统
    set_logger(args)

    # ========== 数据加载 ==========
    logging.info('Loading entity and relation dictionaries...')
    
    # 加载实体字典: {entity_name: entity_id}
    with open(os.path.join(args.data_path, 'entities.dict')) as fin:
        entity2id = dict()
        for line in fin:
            eid, entity = line.strip().split('\t')
            entity2id[entity] = int(eid)

    # 加载关系字典: {relation_name: relation_id}
    with open(os.path.join(args.data_path, 'relations.dict')) as fin:
        relation2id = dict()
        for line in fin:
            rid, relation = line.strip().split('\t')
            relation2id[relation] = int(rid)
    
    # 特殊处理：Countries数据集的区域信息
    if args.countries:
        regions = list()
        with open(os.path.join(args.data_path, 'regions.list')) as fin:
            for line in fin:
                region = line.strip()
                regions.append(entity2id[region])
        args.regions = regions

    # 统计实体和关系数量
    nentity = len(entity2id)
    nrelation = len(relation2id)
    
    args.nentity = nentity
    args.nrelation = nrelation
    
    # 记录数据集信息
    logging.info('Model: %s' % args.model)
    logging.info('Data Path: %s' % args.data_path)
    logging.info('#entity: %d' % nentity)
    logging.info('#relation: %d' % nrelation)

    # 读取训练三元组
    logging.info('Loading training triples...')
    train_triples = read_triple(
        os.path.join(args.data_path, 'triples.txt'), 
        entity2id, 
        relation2id
    )
    logging.info('#train: %d' % len(train_triples))

    # ========== 模型初始化 ==========
    logging.info('Initializing %s model...' % args.model)
    kge_model = KGEModel(
        model_name=args.model,
        nentity=nentity,
        nrelation=nrelation,
        hidden_dim=args.hidden_dim,
        gamma=args.gamma,
        double_entity_embedding=args.double_entity_embedding,
        double_relation_embedding=args.double_relation_embedding,
        triplere_u=args.triplere_u
    )
    
    # 记录模型参数配置
    logging.info('Model Parameter Configuration:')
    for name, param in kge_model.named_parameters():
        logging.info('Parameter %s: %s, require_grad = %s' % 
                     (name, str(param.size()), str(param.requires_grad)))

    # 将模型移到GPU（如果可用）
    if args.cuda:
        kge_model = kge_model.cuda()
    
    # ========== 训练准备 ==========
    if args.do_train:
        logging.info('Preparing training data loaders...')
        
        # 创建head-batch训练数据加载器
        # head-batch: 固定relation和tail，替换head生成负样本
        train_dataloader_head = DataLoader(
            TrainDataset(
                train_triples, 
                nentity, 
                nrelation, 
                args.negative_sample_size, 
                'head-batch'
            ), 
            batch_size=args.batch_size,
            shuffle=True,  # 随机打乱
            num_workers=max(1, args.cpu_num//2),  # 多进程加载
            collate_fn=TrainDataset.collate_fn
        )
        
        # 创建tail-batch训练数据加载器
        # tail-batch: 固定head和relation，替换tail生成负样本
        train_dataloader_tail = DataLoader(
            TrainDataset(
                train_triples, 
                nentity, 
                nrelation, 
                args.negative_sample_size, 
                'tail-batch'
            ), 
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=max(1, args.cpu_num//2),
            collate_fn=TrainDataset.collate_fn
        )
        
        # 创建双向迭代器，交替使用head-batch和tail-batch
        train_iterator = BidirectionalOneShotIterator(
            train_dataloader_head, 
            train_dataloader_tail
        )
        
        # 配置优化器
        current_learning_rate = args.learning_rate
        optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, kge_model.parameters()), 
            lr=current_learning_rate
        )
        
        # 设置学习率预热步数
        if args.warm_up_steps:
            warm_up_steps = args.warm_up_steps
        else:
            # 默认为总步数的一半
            warm_up_steps = args.max_steps // 2

    # ========== 从Checkpoint恢复 ==========
    if args.init_checkpoint:
        logging.info('Loading checkpoint %s...' % args.init_checkpoint)
        checkpoint = torch.load(os.path.join(args.init_checkpoint, 'checkpoint'))
        init_step = checkpoint['step']
        kge_model.load_state_dict(checkpoint['model_state_dict'])
        
        if args.do_train:
            # 恢复优化器状态和学习率
            current_learning_rate = checkpoint['current_learning_rate']
            warm_up_steps = checkpoint['warm_up_steps']
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    else:
        logging.info('Randomly Initializing %s Model...' % args.model)
        init_step = 0
    
    step = init_step
    
    # ========== 训练循环 ==========
    if args.do_train:
        logging.info('Start Training...')
        logging.info('init_step = %d' % init_step)
        logging.info('batch_size = %d' % args.batch_size)
        logging.info('negative_sample_size = %d' % args.negative_sample_size)
        logging.info('hidden_dim = %d' % args.hidden_dim)
        logging.info('gamma = %f' % args.gamma)
        logging.info('negative_adversarial_sampling = %s' % 
                     str(args.negative_adversarial_sampling))
        if args.negative_adversarial_sampling:
            logging.info('adversarial_temperature = %f' % args.adversarial_temperature)
        logging.info('learning_rate = %f' % current_learning_rate)

        training_logs = []
        
        # 主训练循环
        for step in range(init_step, args.max_steps):
            
            # 执行一步训练
            log = kge_model.train_step(kge_model, optimizer, train_iterator, args)
            training_logs.append(log)
            
            # 学习率衰减策略
            if step >= warm_up_steps:
                # 学习率衰减为原来的1/10
                current_learning_rate = current_learning_rate / 10
                logging.info('Change learning_rate to %f at step %d' % 
                             (current_learning_rate, step))
                
                # 重新创建优化器以应用新的学习率
                optimizer = torch.optim.Adam(
                    filter(lambda p: p.requires_grad, kge_model.parameters()), 
                    lr=current_learning_rate
                )
                
                # 更新预热步数（下次衰减的时机）
                warm_up_steps = warm_up_steps * 3
            
            # 定期保存checkpoint
            if step % args.save_checkpoint_steps == 0:
                save_variable_list = {
                    'step': step, 
                    'current_learning_rate': current_learning_rate,
                    'warm_up_steps': warm_up_steps
                }
                save_model(kge_model, optimizer, save_variable_list, args)
                
            # 定期记录训练日志
            if step % args.log_steps == 0:
                # 计算平均指标
                metrics = {}
                for metric in training_logs[0].keys():
                    metrics[metric] = sum([log[metric] for log in training_logs]) / len(training_logs)
                log_metrics('Training average', step, metrics)
                training_logs = []  # 清空日志缓存

        # 训练结束，保存最终模型
        save_variable_list = {
            'step': step, 
            'current_learning_rate': current_learning_rate,
            'warm_up_steps': warm_up_steps
        }
        save_model(kge_model, optimizer, save_variable_list, args)
        logging.info('Training finished!')

    # ========== 测试评估 ==========
    if args.do_test:
        logging.info('Evaluating on test set...')

        # 加载测试三元组
        test_triples = read_triple(
            os.path.join(args.data_path, 'test_triples.txt'),
            entity2id,
            relation2id
        )
        logging.info('#test: %d' % len(test_triples))

        # 过滤集合 = 训练 + 测试，避免把真实三元组当负样本惩罚
        all_true_triples = train_triples + test_triples

        metrics = run_evaluation(
            kge_model, test_triples, all_true_triples,
            entity2id, relation2id, args
        )
        log_metrics('Test', step, metrics)


if __name__ == '__main__':
    # 清空GPU缓存
    torch.cuda.empty_cache()
    # 开始训练
    main(parse_args())
