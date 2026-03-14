"""
DKT（Deep Knowledge Tracing）模型
架构与 pyKT 的 dkt.py 保持一致：
  embedding(concept + response) -> LSTM -> Linear -> Sigmoid -> [num_c]
"""
import torch
import torch.nn as nn


class DKT(nn.Module):
    def __init__(self, num_c: int, emb_size: int, hidden_size: int, dropout: float = 0.2):
        """
        Args:
            num_c:       知识点总数（112）
            emb_size:    嵌入维度
            hidden_size: LSTM 隐层维度
            dropout:     dropout 率
        """
        super().__init__()
        self.num_c = num_c

        # 输入嵌入：concept_id * 2 + response（0/1）拼接成 interaction_id
        # interaction_id ∈ [0, 2*num_c)：答对=concept_id, 答错=concept_id+num_c
        self.embedding = nn.Embedding(2 * num_c, emb_size, padding_idx=2 * num_c - 1)

        self.lstm = nn.LSTM(emb_size, hidden_size, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, num_c)

    def forward(self, concepts: torch.Tensor, responses: torch.Tensor):
        """
        Args:
            concepts:  (batch, seq_len)  LongTensor，知识点 ID（0-indexed）
            responses: (batch, seq_len)  LongTensor，0=答错，1=答对
        Returns:
            y: (batch, seq_len, num_c)  每个时间步对所有 KC 的掌握概率
        """
        # 构造 interaction_id：答对=concept_id，答错=concept_id+num_c
        interaction = concepts + responses * self.num_c   # (batch, seq_len)

        x = self.embedding(interaction)                   # (batch, seq_len, emb_size)
        out, _ = self.lstm(x)                             # (batch, seq_len, hidden_size)
        out = self.dropout(out)
        y = torch.sigmoid(self.fc(out))                   # (batch, seq_len, num_c)
        return y
