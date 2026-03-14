"""
DKT 在线推理模块

给新学生的答题序列，输出每个 KC 的当前掌握概率（mlkc）。
输出格式与 codes/api.py 的 /recommend 接口直接兼容。

使用示例：
    from dkt_module.inference import DKTInference

    dkt = DKTInference()  # 自动加载 saved_model/dkt.pt

    # 学生做了 3 道题：ex0 对、ex3 对、ex1 错
    # 需要先把题目转成 KC 序列（可能一题多 KC，每个 KC 单独作为一个 interaction）
    interactions = [
        (0, 1),   # (kc_id, is_correct)
        (1, 1),
        (3, 1),
        (6, 1),
        (12, 1),
        (19, 1),
        ...
    ]
    mlkc = dkt.predict_mlkc(interactions)
    # 返回: {"kc0": 0.62, "kc1": 0.58, ...}
"""
import os
import torch
from typing import List, Tuple, Dict

from .model import DKT
from .config import MODEL_PATH, NUM_C, DEVICE


class DKTInference:
    def __init__(self, model_path: str = None):
        path = model_path or MODEL_PATH
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"DKT 模型文件不存在: {path}\n"
                "请先运行 python dkt_module/train.py 训练模型。"
            )

        ckpt = torch.load(path, map_location="cpu")
        self.model = DKT(
            num_c=ckpt["num_c"],
            emb_size=ckpt["emb_size"],
            hidden_size=ckpt["hidden_size"],
            dropout=0.0,  # 推理时关闭 dropout
        )
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()
        self.num_c = ckpt["num_c"]

    def predict_mlkc(self, interactions: List[Tuple[int, int]]) -> Dict[str, float]:
        """
        给定学生的答题序列，预测每个 KC 的当前掌握概率。

        Args:
            interactions: list of (kc_id, is_correct)
                - kc_id:     int，0-indexed（对应 entities.dict 里的 kc0, kc1, ...）
                - is_correct: int，1=答对，0=答错

        Returns:
            dict: {"kc0": 0.62, "kc3": 0.45, ...}
            只返回 interactions 中出现过的 KC 的掌握度
            （未出现的 KC 不预测，由调用方决定是否给默认值）

        一致性说明：
            训练时 TransE 使用的 kc_pre 是 pyKT 的 DKT 对「当前 KC」的预测。
            本函数返回的是「最后一次出现该 KC 时的 DKT 预测值」，
            与 TransE 训练数据的 kc_pre 生成逻辑一致。
        """
        if len(interactions) < 1:
            return {}

        concepts = torch.tensor([[kc for kc, _ in interactions]], dtype=torch.long)
        responses = torch.tensor([[r for _, r in interactions]], dtype=torch.long)

        with torch.no_grad():
            y = self.model(concepts, responses)  # (1, seq_len, num_c)

        # y[0, t, k] = 在见到 interactions[0..t] 后，对 KC k 的掌握概率预测
        # 取最后一个时间步作为「当前知识状态」
        last_state = y[0, -1, :]  # (num_c,)

        # 只返回交互过的 KC
        seen_kcs = set(kc for kc, _ in interactions)
        mlkc = {}
        for kc_id in seen_kcs:
            prob = float(last_state[kc_id].item())
            mlkc[f"kc{kc_id}"] = round(prob, 2)

        return mlkc

    def predict_mlkc_all(self, interactions: List[Tuple[int, int]]) -> Dict[str, float]:
        """
        返回所有 112 个 KC 的掌握概率（包括未交互过的）。
        适合需要完整 mlkc 向量的场景。
        """
        if len(interactions) < 1:
            return {f"kc{i}": 0.0 for i in range(self.num_c)}

        concepts = torch.tensor([[kc for kc, _ in interactions]], dtype=torch.long)
        responses = torch.tensor([[r for _, r in interactions]], dtype=torch.long)

        with torch.no_grad():
            y = self.model(concepts, responses)

        last_state = y[0, -1, :]
        return {f"kc{i}": round(float(last_state[i].item()), 2) for i in range(self.num_c)}


def expand_exercise_to_interactions(
    exercise_id: int,
    is_correct: int,
    Q: list,
) -> List[Tuple[int, int]]:
    """
    将一道题的作答记录展开为多个 KC interactions（一题可能涉及多个 KC）。

    Args:
        exercise_id: 题目 ID（0-indexed）
        is_correct:  1=答对，0=答错
        Q:           Q 矩阵，list of list，Q[i][j]=1 表示 ex_i 涉及 kc_j

    Returns:
        list of (kc_id, is_correct) — 每个 KC 一条记录
    """
    kcs = [j for j, v in enumerate(Q[exercise_id]) if v == 1]
    return [(kc, is_correct) for kc in kcs]
