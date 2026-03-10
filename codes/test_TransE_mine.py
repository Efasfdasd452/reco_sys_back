#!/usr/bin/python3
"""
TransE模型推荐评估脚本

本脚本用于使用训练好的TransE模型进行习题推荐，并计算推荐质量指标。
主要功能包括：
1. 加载训练好的模型嵌入向量
2. 为每个学生计算习题推荐评分
3. 计算推荐质量指标（ACC和NOV）

评估指标:
    - ACC (Accuracy): 推荐习题难度的适配度
    - NOV (Novelty): 推荐习题的新颖性（多样性）

使用示例:
    python test_TransE.py

作者: KG4Ex团队
日期: 2023
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ========== 配置路径 ==========
dict_path = f"../data/algebra2005"  # 数据文件路径
embedding_path = f"./models/algebra2005/TransE_adv"  # 模型嵌入向量路径

# ========== 加载模型嵌入向量 ==========
print("=" * 70)
print("Loading model embeddings...")
print("=" * 70)

# 加载关系嵌入矩阵 [num_relations, embedding_dim]
relation_embedding = np.load(f"{embedding_path}/relation_embedding.npy")
print(f"Relation embedding shape: {relation_embedding.shape}")

# 加载实体嵌入矩阵 [num_entities, embedding_dim]
entity_embedding = np.load(f"{embedding_path}/entity_embedding.npy")
print(f"Entity embedding shape: {entity_embedding.shape}")


# ========== 加载Q矩阵、实体字典和关系字典 ==========
print("\nLoading Q-matrix and dictionaries...")

# 读取Q矩阵（题目-知识点关联矩阵）
# Q[i][j] = 1 表示题目i包含知识点j
Q = []
with open(f"{dict_path}/Q.txt", 'r') as file:
    for i, line in enumerate(file):
        kc = line.strip().split(',')
        kc_int = [int(x) for x in kc]
        Q.append(kc_int)
print(f"Q-matrix loaded: {len(Q)} exercises")

# 读取实体字典 {entity_name: entity_id}
with open(f"{dict_path}/entities.dict", 'r') as fin:
    entity2id = dict()
    for line in fin:
        eid, entity = line.strip().split('\t')
        entity2id[entity] = int(eid)
print(f"Entity dictionary loaded: {len(entity2id)} entities")

# 读取关系字典 {relation_name: relation_id}
with open(f"{dict_path}/relations.dict", 'r') as fin:
    relation2id = dict()
    for line in fin:
        rid, relation = line.strip().split('\t')
        relation2id[relation] = int(rid)
print(f"Relation dictionary loaded: {len(relation2id)} relations")


# ========== 构建嵌入查询字典 ==========
print("\nBuilding embedding lookup dictionaries...")

# 实体名 -> 嵌入向量的映射
dict_entity_embedding = {}
for (k, v) in entity2id.items():
    dict_entity_embedding[k] = entity_embedding[v, :]

# 关系名 -> 嵌入向量的映射
dict_relation_embedding = {}
for (k, v) in relation2id.items():
    dict_relation_embedding[k] = relation_embedding[v, :]

print(f"Embedding dictionaries built successfully!")


def TransE(head, relation, tail, gamma=12.0):
    """
    TransE评分函数
    
    计算三元组(head, relation, tail)的评分。
    TransE假设: head + relation ≈ tail
    评分越高表示三元组越可能为真。
    
    Args:
        head (np.ndarray): 头实体嵌入向量 [embedding_dim]
        relation (np.ndarray): 关系嵌入向量 [embedding_dim]
        tail (np.ndarray): 尾实体嵌入向量 [embedding_dim]
        gamma (float): margin参数，默认12.0
        
    Returns:
        float: 三元组评分，评分 = γ - ||head + relation - tail||₂
        
    数学公式:
        score = γ - ||h + r - t||₂
        其中 ||·||₂ 表示L2范数（欧几里得距离）
    """
    # 计算 (head + relation) - tail
    score = (head + relation) - tail
    
    # 计算L2距离
    distance = np.linalg.norm(score, ord=2)
    
    # 用gamma减去距离得到最终评分
    # 距离越小，评分越高，表示三元组越可能为真
    score = gamma - distance
    
    return score


# ========== 读取测试三元组数据 ==========
print("\n" + "=" * 70)
print("Loading test triples...")
print("=" * 70)

# 存储每个学生的知识掌握度 {uid: {kc: mlkc_value}}
uid_mlkc_dict = {}

# 存储每个学生的知识出现概率 {uid: {kc: pkc_value}}
uid_pkc_dict = {}

# 存储每个学生对每道题的遗忘率 {uid: {ex: exfr_value}}
uid_exfr_dict = {}

# 存储每个学生的推荐习题 {uid: [exercise_ids]}
uid_rec_ex_dict = {}

# 读取测试三元组文件
# 文件格式: entity1\tentity2\tuid
# entity1可能是: kc（知识点）或 ex（习题）
# entity2可能是: mlkc（掌握度）、pkc（出现概率）或 exfr（遗忘率）
with open(f"{dict_path}/test_triples.txt", 'r', encoding="UTF-8") as load_file:
    for line in load_file:
        item1, item2, uid = line.strip().split('\t')
        
        if item2[0] == 'm':
            # mlkc: 知识掌握度
            # 格式: kc\tmlkc0.7\tuid_001
            kc, mlkc, uid = item1, item2, uid
            if uid not in uid_mlkc_dict.keys():
                uid_mlkc_dict[uid] = {}
            # 保留两位小数
            uid_mlkc_dict[uid][kc] = 'mlkc' + str(round(float(mlkc[4:]), 2))
            
        elif item2[0] == 'e':
            # exfr: 习题遗忘率
            # 格式: ex\texfr0.5\tuid_001
            ex, exfr, uid = item1, item2, uid
            if uid not in uid_exfr_dict.keys():
                uid_exfr_dict[uid] = {}
            uid_exfr_dict[uid][ex] = 'exfr' + str(round(float(exfr[4:]), 2))
            
        else:
            # pkc: 知识点出现概率
            # 格式: kc\tpkc0.6\tuid_001
            kc, pkc, uid = item1, item2, uid
            if uid not in uid_pkc_dict.keys():
                uid_pkc_dict[uid] = {}
            uid_pkc_dict[uid][kc] = 'pkc' + str(round(float(pkc[3:]), 2))

print(f"Test data loaded:")
print(f"  - Number of users: {len(uid_mlkc_dict)}")
print(f"  - Users with MLKC: {len(uid_mlkc_dict)}")
print(f"  - Users with PKC: {len(uid_pkc_dict)}")
print(f"  - Users with EXFR: {len(uid_exfr_dict)}")


# ========== 计算每个学生对每道习题的推荐评分 ==========
print("\n" + "=" * 70)
print("Computing recommendation scores for each user...")
print("=" * 70)

# 存储所有学生的推荐结果 [(uid, [scores]), ...]
uid_ex_scores = []

# 用户计数器
user_num = 0

# 获取推荐关系的嵌入向量
rec_embedding = torch.from_numpy(dict_relation_embedding['rec'])

# 获取所有用户ID列表
uid_mlkc_dict_keys_list = [key for key in uid_mlkc_dict.keys()]

print(f"Starting recommendation for {len(uid_mlkc_dict_keys_list)} users...")
print("-" * 70)

# 为每个用户生成推荐
for uid in uid_mlkc_dict_keys_list:
    user_num += 1
    
    # 获取该用户的知识掌握度、出现概率和遗忘率
    uid_mlkc_keys = list(uid_mlkc_dict[uid].keys())  # 该用户掌握的知识点列表
    uid_exfr_keys = list(uid_exfr_dict[uid].keys())  # 该用户做过的习题列表
    uid_pkc_keys = list(uid_pkc_dict[uid].keys())    # 该用户可能遇到的知识点
    
    print(f"{'*' * 25} Processing User {user_num} -- {uid} {'*' * 25}")
    
    # 存储该用户对所有习题的评分
    scores = []
    
    # 预计算知识掌握度和出现概率的状态向量
    # s_mlkc = kc_embedding + mlkc_embedding
    s_mlkc_list = []
    s_pkc_list = []
    s_efr_list = []

    # 构建知识掌握度状态向量列表
    for i in range(len(uid_mlkc_keys)):
        kc_embedding = torch.from_numpy(dict_entity_embedding[uid_mlkc_keys[i]])
        mlkc_embedding = torch.from_numpy(
            dict_relation_embedding[uid_mlkc_dict[uid][uid_mlkc_keys[i]]]
        )
        s_mlkc_list.append(kc_embedding + mlkc_embedding)

    # 构建知识出现概率状态向量列表
    for i in range(len(uid_pkc_keys)):
        kc_embedding = torch.from_numpy(dict_entity_embedding[uid_pkc_keys[i]])
        pkc_embedding = torch.from_numpy(
            dict_relation_embedding[uid_pkc_dict[uid][uid_pkc_keys[i]]]
        )
        s_pkc_list.append(kc_embedding + pkc_embedding)

    # 为每道习题计算推荐评分
    for qid in range(len(Q)):
        # 获取习题嵌入向量
        e = torch.from_numpy(dict_entity_embedding['ex' + str(qid)])
        
        # fr1: 基于知识掌握度和出现概率的评分
        fr1 = 0.0
        
        # 计算所有知识掌握度状态的贡献
        for s_mlkc in s_mlkc_list:
            fr1 += TransE(s_mlkc, rec_embedding, e)

        # 计算所有知识出现概率状态的贡献
        for s_pkc in s_pkc_list:
            fr1 += TransE(s_pkc, rec_embedding, e)

        # 归一化：除以知识点数量，得到平均评分
        if len(uid_mlkc_keys) > 0:
            fr1 = fr1 / len(uid_mlkc_keys)
        
        # fr2: 基于遗忘率的评分
        ej_embedding = torch.from_numpy(dict_entity_embedding[uid_exfr_keys[qid]])
        efr_embedding = torch.from_numpy(
            dict_relation_embedding[uid_exfr_dict[uid][uid_exfr_keys[qid]]]
        )
        s_efr = ej_embedding + efr_embedding
        fr2 = TransE(s_efr, rec_embedding, e)

        # 综合评分: O_sel = fr1 + fr2
        # fr1考虑知识状态，fr2考虑遗忘因素
        O_sel = fr1 + fr2
        scores.append(O_sel)

    # 保存该用户的推荐结果
    uid_ex_scores.append((uid, scores))
    print(f"{'*' * 25} Completed User {user_num} -- {uid} {'*' * 25}\n")

print("=" * 70)
print("Recommendation computation completed!")
print("=" * 70)


def ACC(uid_mlkc_dict, uid_ex_scores, Q, r1, n):
    """
    计算推荐准确性指标（Accuracy）
    
    评估推荐习题的难度是否适合学生当前的知识掌握水平。
    通过比较推荐习题的预期掌握度与目标掌握度r1的差异来衡量。
    
    Args:
        uid_mlkc_dict (dict): 每个用户的知识掌握度
            格式: {uid: {kc: mlkc_value}}
        uid_ex_scores (list): 每个用户的习题评分
            格式: [(uid, [scores]), ...]
        Q (list): Q矩阵，题目-知识点关联
            格式: [[0,1,0,...], [1,0,1,...], ...]
        r1 (float): 目标掌握度（如0.7表示希望学生有70%把握）
        n (int): 推荐列表长度（Top-N）
        
    Returns:
        tuple: (mean_acc, std_acc)
            - mean_acc: 平均准确性
            - std_acc: 准确性标准差
            
    计算过程:
        1. 获取Top-N推荐习题
        2. 对每道题，根据Q矩阵获取涉及的知识点
        3. 计算该题的预期掌握度（多个知识点掌握度的乘积）
        4. 计算与目标掌握度r1的偏差: 1 - |r1 - 预期掌握度|
        5. 平均所有N道题的偏差得到该用户的ACC
        6. 对所有用户求平均和标准差
        
    示例:
        如果r1=0.7，某题预期掌握度=0.75，则偏差=1-|0.7-0.75|=0.95
        偏差越接近1，说明推荐的难度越合适
    """
    acc = []
    
    for item in uid_ex_scores:
        uid, scores = item[0], item[1]
        
        # 按评分排序，获取Top-N习题ID
        sorted_scores = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        uid_ex_score = [item[0] for item in sorted_scores][:n]
        
        # 获取该用户的知识掌握度
        user_mlkc = uid_mlkc_dict[uid]
        
        # 计算准确性
        diff = 0
        for ex_id in uid_ex_score:
            # 获取该习题涉及的知识点
            kc_list = [index for index, value in enumerate(Q[ex_id]) if value == 1]
            
            # 计算该习题的预期掌握度（多个知识点掌握度的乘积）
            ex_ml = 1.0
            for kc in kc_list:
                kc_key = 'kc' + str(kc)
                if kc_key in user_mlkc:
                    # 从'mlkc0.7'中提取数值0.7
                    ex_ml = ex_ml * float(user_mlkc[kc_key][4:])
            
            # 计算与目标掌握度的偏差
            # diff越大，说明推荐的习题难度越接近目标
            diff += 1 - np.abs(r1 - ex_ml)
        
        # 平均准确性
        acc.append(diff / n)
    
    # 返回所有用户的平均准确性和标准差
    return np.mean(acc), np.std(acc)


def Nov(uid_kc_response, uid_ex_scores, Q, n):
    """
    计算推荐新颖性指标（Novelty）
    
    评估推荐习题涉及的知识点与学生已练习知识点的差异程度。
    使用Jaccard距离衡量知识点集合的差异。
    
    Args:
        uid_kc_response (dict): 每个用户已练习过的知识点
            格式: {uid: [kc_id1, kc_id2, ...]}
        uid_ex_scores (list): 每个用户的习题评分
            格式: [(uid, [scores]), ...]
        Q (list): Q矩阵，题目-知识点关联
        n (int): 推荐列表长度（Top-N）
        
    Returns:
        tuple: (mean_nov, std_nov)
            - mean_nov: 平均新颖性
            - std_nov: 新颖性标准差
            
    计算过程:
        1. 获取Top-N推荐习题
        2. 对每道题，获取涉及的知识点集合
        3. 计算与已练习知识点的Jaccard距离:
           Jaccard距离 = 1 - Jaccard相似度
           Jaccard相似度 = |交集| / |并集|
        4. 平均所有N道题的Jaccard距离得到该用户的NOV
        5. 对所有用户求平均和标准差
        
    说明:
        - NOV越大，表示推荐的习题涉及更多新知识点
        - NOV越小，表示推荐的习题大多是已练习过的知识点
    """
    jaccsim = []
    
    for item in uid_ex_scores:
        uid, scores = item[0], item[1]
        
        # 按评分排序，获取Top-N习题ID
        sorted_scores = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        uid_ex_score = [item[0] for item in sorted_scores][:n]
        
        # 获取该用户已练习过的知识点集合
        kc_response = set(uid_kc_response[uid])
        
        # 计算Jaccard相似度
        jaccard_similarity = 0
        for ex_id in uid_ex_score:
            # 获取推荐习题涉及的知识点集合
            rec_ex_kc_set = set()
            kc_list = [index for index, value in enumerate(Q[ex_id]) if value == 1]
            rec_ex_kc_set.update(kc_list)
            
            # 计算Jaccard距离
            intersection = len(kc_response.intersection(rec_ex_kc_set))
            union = len(kc_response.union(rec_ex_kc_set))
            
            if union > 0:
                # Jaccard距离 = 1 - Jaccard相似度
                jaccard_similarity += 1 - intersection / union
            else:
                # 如果并集为空，距离为0
                jaccard_similarity += 0
        
        # 平均新颖性
        jaccsim.append(jaccard_similarity / n)
    
    # 返回所有用户的平均新颖性和标准差
    return np.mean(jaccsim), np.std(jaccsim)


# ========== 评估推荐质量：准确性（ACC）==========
print("\n" + "=" * 70)
print("Evaluating Recommendation Quality: Accuracy (ACC)")
print("=" * 70)

# 目标掌握度：推荐的习题应该让学生有70%的把握
r1 = 0.7

# 评估不同推荐列表长度下的准确性
for n in [10]:
    mean_acc, std_acc = ACC(uid_mlkc_dict, uid_ex_scores, Q, r1, n)
    print(f"\nRecommendation List Length n = {n}:")
    print(f"  Mean ACC = {mean_acc:.4f}")
    print(f"  Std  ACC = {std_acc:.4f}")
    print(f"  Interpretation: 推荐习题的难度{'很合适' if mean_acc > 0.8 else '较合适' if mean_acc > 0.6 else '需要改进'}")


# ========== 评估推荐质量：新颖性（NOV）==========
print("\n" + "=" * 70)
print("Evaluating Recommendation Quality: Novelty (NOV)")
print("=" * 70)

# 加载每个用户已练习过的知识点
all_uid_kc_response = {}
with open(f"{dict_path}/algebra2005_uid_kc_response.txt", 'r') as file:
    for line in file:
        line = line.strip().split('\t')
        uid = line[0]
        # 已正确回答的知识点列表
        correct_kc_response = [int(x) for x in line[1].split(',')]
        all_uid_kc_response[uid] = correct_kc_response

# 筛选出测试集用户的知识点响应
test_uid_kc_response = {}
for uid in uid_mlkc_dict.keys():
    if uid in all_uid_kc_response:
        test_uid_kc_response[uid] = all_uid_kc_response[uid]

# 评估不同推荐列表长度下的新颖性
for n in [10]:
    mean_nov, std_nov = Nov(test_uid_kc_response, uid_ex_scores, Q, n)
    print(f"\nRecommendation List Length n = {n}:")
    print(f"  Mean NOV = {mean_nov:.4f}")
    print(f"  Std  NOV = {std_nov:.4f}")
    print(f"  Interpretation: 推荐习题的新颖性{'很高' if mean_nov > 0.7 else '中等' if mean_nov > 0.5 else '较低'}")

print("\n" + "=" * 70)
print("Evaluation Completed!")
print("=" * 70)
