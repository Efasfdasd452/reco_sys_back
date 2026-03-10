"""
数据集模块

读取 algebra2005_uid_kc_response.txt，格式为：
    uid218\t82,5,4,7,17,...

每行是一个学生的 KC 练习序列（索引）。
由于文件中没有答题正误信息，统一将所有回答视为正确（r=1）。
"""

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

import config


PAD = -1


def load_sequences(data_path=config.DATA_PATH):
    """读取原始文件，返回 (uid_list, q_seqs, r_seqs, num_q)。"""
    uid_list, q_seqs, r_seqs = [], [], []

    src = data_path / "algebra2005_uid_kc_response.txt"
    with open(src, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            uid, kc_str = line.split("\t")
            kcs = [int(x) for x in kc_str.split(",")]
            uid_list.append(uid)
            q_seqs.append(np.array(kcs, dtype=np.int64))
            r_seqs.append(np.ones(len(kcs), dtype=np.float32))  # 全部视为正确

    # 从 Q.txt 推断知识点总数（列数）
    q_txt = data_path / "Q.txt"
    with open(q_txt, encoding="utf-8") as f:
        first_row = f.readline().strip().split(",")
    num_q = len(first_row)

    return uid_list, q_seqs, r_seqs, num_q


def split_seq(q_seq, r_seq, seq_len):
    """将长序列按 seq_len 切片，短序列末尾补 PAD。"""
    proc_q, proc_r = [], []
    i = 0
    while i + seq_len + 1 < len(q_seq):
        proc_q.append(q_seq[i: i + seq_len + 1])
        proc_r.append(r_seq[i: i + seq_len + 1])
        i += seq_len + 1

    # 最后一段（不足时补 PAD）
    tail_len = len(q_seq) - i
    pad_len = seq_len + 1 - tail_len
    proc_q.append(np.concatenate([q_seq[i:], np.full(pad_len, PAD, dtype=np.int64)]))
    proc_r.append(np.concatenate([r_seq[i:], np.full(pad_len, PAD, dtype=np.float32)]))

    return proc_q, proc_r


class KTDataset(Dataset):
    """
    Knowledge Tracing 数据集。

    每个样本为 (q_seq, r_seq)，长度固定为 seq_len+1。
    DataLoader 的 collate_fn 会把序列错位成 (input, target) 对。
    """

    def __init__(self, q_seqs, r_seqs):
        self.q_seqs = q_seqs
        self.r_seqs = r_seqs

    def __len__(self):
        return len(self.q_seqs)

    def __getitem__(self, idx):
        return self.q_seqs[idx], self.r_seqs[idx]


def collate_fn(batch):
    """
    把一个 batch 的 (q_seq, r_seq) 整理成模型输入：
        q      : 输入序列 [0:-1]
        r      : 输入回答 [0:-1]
        qshft  : 目标序列 [1:]  （预测下一步的 KC）
        rshft  : 目标回答 [1:]  （预测下一步是否答对）
        mask   : 有效位掩码
    """
    q_list, r_list, qs_list, rs_list = [], [], [], []

    for q_seq, r_seq in batch:
        q_list.append(torch.tensor(q_seq[:-1], dtype=torch.float32))
        r_list.append(torch.tensor(r_seq[:-1], dtype=torch.float32))
        qs_list.append(torch.tensor(q_seq[1:], dtype=torch.float32))
        rs_list.append(torch.tensor(r_seq[1:], dtype=torch.float32))

    q = pad_sequence(q_list, batch_first=True, padding_value=PAD)
    r = pad_sequence(r_list, batch_first=True, padding_value=PAD)
    qshft = pad_sequence(qs_list, batch_first=True, padding_value=PAD)
    rshft = pad_sequence(rs_list, batch_first=True, padding_value=PAD)

    mask = (q != PAD) & (qshft != PAD)
    q = q * mask
    r = r * mask
    qshft = qshft * mask
    rshft = rshft * mask

    return q, r, qshft, rshft, mask
