"""
DKT（Deep Knowledge Tracing）模型

核心结构：
    Embedding → LSTM → Linear → Sigmoid

输入：(KC序列, 回答序列)
输出：每个时间步对所有 KC 的掌握概率预测
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn import metrics


class DKT(nn.Module):
    """
    Args:
        num_q: 知识点（KC）总数
        emb_size: 交互嵌入向量维度
        hidden_size: LSTM 隐藏层维度
    """

    def __init__(self, num_q: int, emb_size: int, hidden_size: int):
        super().__init__()
        self.num_q = num_q
        self.emb_size = emb_size
        self.hidden_size = hidden_size

        # 交互嵌入：将 (KC_id, response) 编码为一个向量
        # 编码方式：x = kc_id + num_q * response
        # → 正确回答的 KC 映射到 [num_q, 2*num_q)
        # → 错误回答的 KC 映射到 [0, num_q)
        self.interaction_emb = nn.Embedding(num_q * 2, emb_size)

        self.lstm = nn.LSTM(emb_size, hidden_size, batch_first=True)
        self.out = nn.Linear(hidden_size, num_q)
        self.dropout = nn.Dropout(p=0.2)

    def forward(self, q: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        """
        Args:
            q: KC 序列 [batch, seq_len]，值域 [0, num_q)
            r: 回答序列 [batch, seq_len]，值域 {0, 1}

        Returns:
            y: 对所有 KC 的掌握概率 [batch, seq_len, num_q]
        """
        x = (q + self.num_q * r).long()
        h, _ = self.lstm(self.interaction_emb(x))
        y = torch.sigmoid(self.out(self.dropout(h)))
        return y

    def predict_mastery(
        self, q_seq: list[int], r_seq: list[int], device: torch.device
    ) -> np.ndarray:
        """
        对单个学生序列推理，返回最终时刻各 KC 的掌握度。

        Returns:
            mlkc: shape [num_q]，值域 [0, 1]
        """
        self.eval()
        with torch.no_grad():
            q = torch.tensor(q_seq, dtype=torch.float32).unsqueeze(0).to(device)
            r = torch.tensor(r_seq, dtype=torch.float32).unsqueeze(0).to(device)
            y = self(q, r)          # [1, seq_len, num_q]
            mlkc = y[0, -1].cpu().numpy()  # 最后一个时间步
        return mlkc

    def train_epoch(self, loader, optimizer, device) -> float:
        """执行一个 epoch 的训练，返回平均 loss。"""
        self.train()
        total_loss, n = 0.0, 0

        for q, r, qshft, rshft, mask in loader:
            q, r = q.to(device), r.to(device)
            qshft, rshft, mask = qshft.to(device), rshft.to(device), mask.to(device)

            y = self(q, r)  # [batch, seq_len, num_q]

            # 只取 qshft 对应位置的预测值
            qshft_idx = qshft.long().clamp(min=0)  # PAD(-1) → 0，被 mask 掉不影响
            y_pred = (y * F.one_hot(qshft_idx, self.num_q)).sum(-1)  # [batch, seq_len]

            y_pred = torch.masked_select(y_pred, mask)
            target = torch.masked_select(rshft, mask)

            optimizer.zero_grad()
            loss = F.binary_cross_entropy(y_pred, target)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * y_pred.size(0)
            n += y_pred.size(0)

        return total_loss / n if n > 0 else 0.0

    @torch.no_grad()
    def evaluate(self, loader, device) -> tuple[float, float]:
        """在测试集上计算 AUC 和平均 loss。"""
        self.eval()
        all_pred, all_target = [], []
        total_loss, n = 0.0, 0

        for q, r, qshft, rshft, mask in loader:
            q, r = q.to(device), r.to(device)
            qshft, rshft, mask = qshft.to(device), rshft.to(device), mask.to(device)

            y = self(q, r)
            qshft_idx = qshft.long().clamp(min=0)
            y_pred = (y * F.one_hot(qshft_idx, self.num_q)).sum(-1)

            y_pred_sel = torch.masked_select(y_pred, mask)
            target_sel = torch.masked_select(rshft, mask)

            loss = F.binary_cross_entropy(y_pred_sel, target_sel)
            total_loss += loss.item() * y_pred_sel.size(0)
            n += y_pred_sel.size(0)

            all_pred.append(y_pred_sel.cpu())
            all_target.append(target_sel.cpu())

        all_pred = torch.cat(all_pred).numpy()
        all_target = torch.cat(all_target).numpy()

        auc = metrics.roc_auc_score(all_target, all_pred) if len(np.unique(all_target)) > 1 else 0.0
        return auc, total_loss / n if n > 0 else 0.0
