"""
DKT 训练脚本

用法:
    cd knowledge_trace
    python train.py
    python train.py --epochs 30 --lr 0.0005 --batch_size 64
"""

import argparse
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

import config
from dataset import KTDataset, collate_fn, load_sequences, split_seq
from model import DKT


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=config.NUM_EPOCHS)
    p.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    p.add_argument("--batch_size", type=int, default=config.BATCH_SIZE)
    p.add_argument("--emb_size", type=int, default=config.EMB_SIZE)
    p.add_argument("--hidden_size", type=int, default=config.HIDDEN_SIZE)
    p.add_argument("--seq_len", type=int, default=config.SEQ_LEN)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()

    # 固定随机种子
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ---------- 加载数据 ----------
    print("Loading data...")
    uid_list, q_seqs_raw, r_seqs_raw, num_q = load_sequences()
    print(f"Students: {len(uid_list)}, KCs: {num_q}")

    # 切片处理（长序列按 seq_len 滑窗切开）
    all_q, all_r = [], []
    for q_seq, r_seq in zip(q_seqs_raw, r_seqs_raw):
        q_chunks, r_chunks = split_seq(q_seq, r_seq, args.seq_len)
        all_q.extend(q_chunks)
        all_r.extend(r_chunks)

    dataset = KTDataset(all_q, all_r)
    n = len(dataset)
    n_train = int(n * config.TRAIN_RATIO)
    indices = list(range(n))
    random.shuffle(indices)
    train_set = Subset(dataset, indices[:n_train])
    test_set = Subset(dataset, indices[n_train:])

    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn
    )
    test_loader = DataLoader(
        test_set, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn
    )
    print(f"Train samples: {len(train_set)}, Test samples: {len(test_set)}")

    # ---------- 模型 ----------
    model = DKT(num_q, args.emb_size, args.hidden_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # ---------- 训练循环 ----------
    config.CKPT_PATH.mkdir(parents=True, exist_ok=True)
    ckpt_file = config.CKPT_PATH / "dkt_best.pt"
    best_auc = 0.0

    for epoch in range(1, args.epochs + 1):
        loss = model.train_epoch(train_loader, optimizer, device)
        auc, val_loss = model.evaluate(test_loader, device)

        print(f"Epoch {epoch:3d} | loss={loss:.4f} | val_loss={val_loss:.4f} | AUC={auc:.4f}")

        if auc > best_auc:
            best_auc = auc
            torch.save(
                {"model_state": model.state_dict(), "num_q": num_q,
                 "emb_size": args.emb_size, "hidden_size": args.hidden_size},
                ckpt_file,
            )
            print(f"  ✓ Saved best model (AUC={best_auc:.4f})")

    print(f"\nTraining done. Best AUC: {best_auc:.4f}")
    print(f"Model saved to: {ckpt_file}")


if __name__ == "__main__":
    main()
