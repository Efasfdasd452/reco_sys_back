"""
DKT 训练脚本

使用方式：
  cd dkt_module
  python train.py --data ../pyKT_example/Algebra2005_head_10.csv

训练完整数据集时，将 --data 替换为完整 CSV 路径（格式相同）。
训练完成后模型保存到 saved_model/dkt.pt
"""
import os
import argparse
import random

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import roc_auc_score
import numpy as np

from config import NUM_C, EMB_SIZE, HIDDEN_SIZE, DROPOUT, EPOCHS, BATCH_SIZE, LR, MAX_SEQ_LEN, TRAIN_RATIO, DEVICE, MODEL_DIR, MODEL_PATH
from model import DKT
from dataset import load_csv, DKTDataset, collate_fn


def train(args):
    print(f"Device: {DEVICE}")
    print(f"Loading data from: {args.data}")

    sequences = load_csv(args.data)
    print(f"总学生数: {len(sequences)}")

    dataset = DKTDataset(sequences, max_seq_len=MAX_SEQ_LEN, num_c=NUM_C)
    print(f"总样本段数（切割后）: {len(dataset)}")

    n_train = int(len(dataset) * TRAIN_RATIO)
    n_val = len(dataset) - n_train
    train_set, val_set = random_split(dataset, [n_train, n_val])

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

    model = DKT(NUM_C, EMB_SIZE, HIDDEN_SIZE, DROPOUT).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.BCELoss()

    os.makedirs(MODEL_DIR, exist_ok=True)
    best_auc = 0.0

    for epoch in range(1, EPOCHS + 1):
        # ---- 训练 ----
        model.train()
        total_loss = 0.0
        n_batches = 0

        for concepts, responses, mask in train_loader:
            concepts = concepts.to(DEVICE)
            responses = responses.to(DEVICE)
            mask = mask.to(DEVICE)

            # 输入：t=0..T-2，预测：t=1..T-1
            c_in = concepts[:, :-1]
            r_in = responses[:, :-1]
            c_target = concepts[:, 1:]       # 下一步的 KC
            r_target = responses[:, 1:].float()  # 下一步的答对/错
            m = mask[:, 1:]                  # 有效位

            y = model(c_in, r_in)            # (batch, T-1, num_c)

            # 取目标 KC 对应的预测值
            # y_pred[i, t] = y[i, t, c_target[i, t]]
            y_pred = y.gather(2, c_target.unsqueeze(-1)).squeeze(-1)  # (batch, T-1)

            # 只在有效位计算 loss
            loss = criterion(y_pred[m], r_target[m])

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        avg_loss = total_loss / n_batches if n_batches else 0

        # ---- 验证 ----
        model.eval()
        all_preds, all_labels = [], []

        with torch.no_grad():
            for concepts, responses, mask in val_loader:
                concepts = concepts.to(DEVICE)
                responses = responses.to(DEVICE)
                mask = mask.to(DEVICE)

                c_in = concepts[:, :-1]
                r_in = responses[:, :-1]
                c_target = concepts[:, 1:]
                r_target = responses[:, 1:].float()
                m = mask[:, 1:]

                y = model(c_in, r_in)
                y_pred = y.gather(2, c_target.unsqueeze(-1)).squeeze(-1)

                all_preds.extend(y_pred[m].cpu().numpy().tolist())
                all_labels.extend(r_target[m].cpu().numpy().tolist())

        try:
            auc = roc_auc_score(all_labels, all_preds)
        except Exception:
            auc = 0.0

        print(f"Epoch {epoch:3d}/{EPOCHS}  loss={avg_loss:.4f}  val_auc={auc:.4f}")

        if auc > best_auc:
            best_auc = auc
            torch.save({
                "model_state": model.state_dict(),
                "num_c": NUM_C,
                "emb_size": EMB_SIZE,
                "hidden_size": HIDDEN_SIZE,
                "dropout": DROPOUT,
            }, MODEL_PATH)
            print(f"  -> 保存最佳模型（val_auc={best_auc:.4f}）")

    print(f"\n训练完成，最佳 val_auc={best_auc:.4f}")
    print(f"模型已保存到: {MODEL_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default=None, help="训练数据 CSV 路径")
    args = parser.parse_args()

    if args.data is None:
        # 默认使用配置文件里的路径
        from config import DATA_CSV
        args.data = DATA_CSV

    train(args)
