"""
数据加载模块
读取 pyKT 格式的 CSV 文件，构造 DKT 训练用的 Dataset
CSV 字段：uid, questions, concepts, timestamps, kc_pre, responses, next_kc_pre, time_interval, frkc
"""
import csv
import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence


def load_csv(csv_path: str):
    """读取 pyKT 格式 CSV，返回 list of (concepts, responses)"""
    import sys
    csv.field_size_limit(sys.maxsize)
    sequences = []
    with open(csv_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            concepts = [int(c) for c in row["concepts"].split(",")]
            responses = [int(r) for r in row["responses"].split(",")]
            sequences.append((concepts, responses))
    return sequences


class DKTDataset(Dataset):
    def __init__(self, sequences, max_seq_len: int = 200, num_c: int = 112):
        """
        Args:
            sequences:    list of (concepts, responses)
            max_seq_len:  超过此长度时，按滑动窗口切成多段
            num_c:        知识点总数（用于校验）
        """
        self.samples = []
        self.num_c = num_c

        for concepts, responses in sequences:
            # 按 max_seq_len 滑动窗口切割（步长=max_seq_len，不重叠）
            for start in range(0, len(concepts), max_seq_len):
                c_seg = concepts[start: start + max_seq_len]
                r_seg = responses[start: start + max_seq_len]
                if len(c_seg) < 2:   # 至少需要2步（1个输入+1个预测）
                    continue
                self.samples.append((c_seg, r_seg))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        concepts, responses = self.samples[idx]
        return (
            torch.tensor(concepts, dtype=torch.long),
            torch.tensor(responses, dtype=torch.long),
        )


def collate_fn(batch):
    """
    将不等长序列 padding 成同一长度的 batch
    padding 值：concepts=0, responses=0
    同时生成 mask（True=真实位置，False=padding）
    """
    concepts_list, responses_list = zip(*batch)

    concepts_padded = pad_sequence(concepts_list, batch_first=True, padding_value=0)
    responses_padded = pad_sequence(responses_list, batch_first=True, padding_value=0)

    # mask：True 表示是真实数据
    mask = torch.zeros_like(concepts_padded, dtype=torch.bool)
    for i, c in enumerate(concepts_list):
        mask[i, :len(c)] = True

    return concepts_padded, responses_padded, mask
