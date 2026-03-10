"""
特征提取脚本：DKT 输出 → KGE 三元组

运行此脚本会生成（覆盖）../data/algebra2005/triples.txt，
供后续 TransE 训练使用。

三种特征：
    MLKC  (Mastery Level of KC)     : DKT 最后时间步输出的各 KC 掌握概率
    PKC   (Probability of KC)       : 该学生历史序列中各 KC 的出现频率
    EXFR  (Exercise Forgetting Rate): e^(-λ * steps_since_last_practice)

生成的三元组格式（tab 分隔）：
    kc0    mlkc0.54    uid0
    kc0    pkc0.30     uid0
    ex0    exfr0.10    uid0
    kc0    rec         ex5    ← 来自原始 Q 矩阵，直接复制
"""

import math
import argparse
import torch
import numpy as np
from pathlib import Path

import config
from dataset import load_sequences
from model import DKT


# ─────────────────────────────────────────────
# 工具函数
# ─────────────────────────────────────────────

def quantize(val: float, decimals: int = 2) -> str:
    """将浮点值截断到 [0,1] 并格式化为字符串，如 '0.54'。"""
    return f"{round(float(np.clip(val, 0.0, 1.0)), decimals):.2f}"


def load_q_matrix(data_path: Path) -> np.ndarray:
    """读取 Q.txt，返回 [num_ex, num_kc] 的 0/1 矩阵。"""
    rows = []
    with open(data_path / "Q.txt", encoding="utf-8") as f:
        for line in f:
            rows.append([int(x) for x in line.strip().split(",")])
    return np.array(rows, dtype=np.int8)


def compute_exfr(q_seq: list[int], Q: np.ndarray, lam: float = config.LAMBDA) -> dict[int, float]:
    """
    计算每道习题的遗忘率。

    思路：对习题 ex_i，找其涉及的 KC，
    再在学生序列中找这些 KC 最近一次出现的位置，
    用距序列末尾的步数估算遗忘。

    Returns:
        {ex_id: exfr_value}
    """
    seq_len = len(q_seq)
    # last_seen[kc] = 距序列末尾的步数 (0 = 最后一步)
    last_seen: dict[int, int] = {}
    for steps_from_end, kc in enumerate(reversed(q_seq)):
        if kc not in last_seen:
            last_seen[kc] = steps_from_end

    num_ex = Q.shape[0]
    exfr = {}
    for ex_id in range(num_ex):
        kcs_in_ex = np.where(Q[ex_id] == 1)[0]
        if len(kcs_in_ex) == 0:
            exfr[ex_id] = 0.0
            continue
        # 取涉及 KC 中最近被练习的那个（最小距离）
        distances = [last_seen.get(kc, seq_len) for kc in kcs_in_ex]
        min_dist = min(distances)
        exfr[ex_id] = math.exp(-lam * min_dist)

    return exfr


# ─────────────────────────────────────────────
# 主流程
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ckpt", type=str,
        default=str(config.CKPT_PATH / "dkt_best.pt"),
        help="DKT 模型权重路径"
    )
    parser.add_argument(
        "--out", type=str,
        default=str(config.DATA_PATH / "triples.txt"),
        help="输出三元组文件路径"
    )
    parser.add_argument(
        "--keep_rec", action="store_true",
        help="保留原始 rec 三元组（从已有 triples.txt 中提取）"
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ---------- 加载模型 ----------
    print(f"Loading DKT checkpoint from {args.ckpt} ...")
    ckpt = torch.load(args.ckpt, map_location=device)
    model = DKT(ckpt["num_q"], ckpt["emb_size"], ckpt["hidden_size"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    num_q = ckpt["num_q"]
    print(f"Model loaded. num_q={num_q}")

    # ---------- 加载数据 ----------
    uid_list, q_seqs, r_seqs, _ = load_sequences()
    Q = load_q_matrix(config.DATA_PATH)
    num_ex = Q.shape[0]
    print(f"Students: {len(uid_list)}, Exercises: {num_ex}, KCs: {num_q}")

    # ---------- 收集 rec 三元组 ----------
    rec_triples = []
    if args.keep_rec:
        orig = Path(args.out)
        if orig.exists():
            with open(orig, encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split("\t")
                    if len(parts) == 3 and parts[1] == "rec":
                        rec_triples.append(line.strip())
    else:
        # 直接从 Q 矩阵生成 rec 三元组（kc -[rec]-> ex）
        for ex_id in range(num_ex):
            for kc_id in np.where(Q[ex_id] == 1)[0]:
                rec_triples.append(f"kc{kc_id}\trec\tex{ex_id}")

    # ---------- 逐学生提取特征并写三元组 ----------
    triples = []

    for i, (uid, q_seq, r_seq) in enumerate(zip(uid_list, q_seqs, r_seqs)):
        q_list = q_seq.tolist()
        r_list = r_seq.tolist()

        # —— MLKC：DKT 最后时间步的各 KC 掌握概率 ——
        mlkc = model.predict_mastery(q_list, r_list, device)  # [num_q]

        # —— PKC：各 KC 在该学生历史中的出现频率 ——
        kc_counts = np.zeros(num_q, dtype=np.float32)
        for kc in q_list:
            if 0 <= kc < num_q:
                kc_counts[kc] += 1
        total = kc_counts.sum()
        pkc = kc_counts / total if total > 0 else kc_counts

        # —— EXFR：各习题遗忘率 ——
        exfr = compute_exfr(q_list, Q)

        # 写 MLKC 三元组
        for kc_id in range(num_q):
            rel = f"mlkc{quantize(mlkc[kc_id])}"
            triples.append(f"kc{kc_id}\t{rel}\t{uid}")

        # 写 PKC 三元组
        for kc_id in range(num_q):
            rel = f"pkc{quantize(pkc[kc_id])}"
            triples.append(f"kc{kc_id}\t{rel}\t{uid}")

        # 写 EXFR 三元组
        for ex_id in range(num_ex):
            rel = f"exfr{quantize(exfr[ex_id])}"
            triples.append(f"ex{ex_id}\t{rel}\t{uid}")

        if (i + 1) % 100 == 0:
            print(f"  Processed {i+1}/{len(uid_list)} students")

    # ---------- 写文件 ----------
    out_path = Path(args.out)
    all_triples = triples + rec_triples
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(all_triples))

    print(f"\nDone. {len(all_triples)} triples written to {out_path}")
    print("Next step: cd ../codes && python run.py --do_train ...")


if __name__ == "__main__":
    main()
