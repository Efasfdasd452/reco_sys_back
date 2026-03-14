"""
验证 DKT 输出与原始 kc_pre 的一致性

原理：
  TransE 训练时用的 mlkc 关系名来自 kc_pre（四舍五入到2位小数）。
  本脚本检查：训练好的 DKT 模型预测出的 kc_pre，与 CSV 里原始 kc_pre 的相关性。

  注意：两者不会完全相同（DKT 是随机初始化重新训练的），
  但排名相关系数（Spearman）高 = 说明预测趋势一致 = mlkc 关系映射可信。

运行：
  python dkt_module/verify_consistency.py
"""
import csv
import torch
import numpy as np
from scipy.stats import spearmanr

from config import DATA_CSV, MODEL_PATH, NUM_C, MAX_SEQ_LEN
from model import DKT


def load_model():
    import os
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"模型不存在，请先运行 train.py。路径: {MODEL_PATH}")
    ckpt = torch.load(MODEL_PATH, map_location="cpu")
    model = DKT(ckpt["num_c"], ckpt["emb_size"], ckpt["hidden_size"], dropout=0.0)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


def main():
    model = load_model()

    all_original = []
    all_predicted = []

    with open(DATA_CSV, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            concepts = [int(c) for c in row["concepts"].split(",")]
            responses = [int(r) for r in row["responses"].split(",")]
            original_kc_pre = [float(v) for v in row["kc_pre"].split(",")]

            # 截断到 MAX_SEQ_LEN
            L = min(len(concepts), MAX_SEQ_LEN)
            concepts = concepts[:L]
            responses = responses[:L]
            original_kc_pre = original_kc_pre[:L]

            c_tensor = torch.tensor([concepts], dtype=torch.long)
            r_tensor = torch.tensor([responses], dtype=torch.long)

            with torch.no_grad():
                y = model(c_tensor, r_tensor)  # (1, L, num_c)

            # 取每个时间步「当前 KC」的预测值
            for t in range(L):
                kc = concepts[t]
                pred = float(y[0, t, kc].item())
                orig = original_kc_pre[t]
                all_predicted.append(pred)
                all_original.append(orig)

    corr, pval = spearmanr(all_original, all_predicted)
    mae = np.mean(np.abs(np.array(all_original) - np.array(all_predicted)))

    print(f"样本数（interactions）: {len(all_original)}")
    print(f"Spearman 相关系数: {corr:.4f}  (p={pval:.4e})")
    print(f"平均绝对误差 MAE:  {mae:.4f}")
    print()

    # 按四舍五入到0.01后统计关系名一致率
    orig_rounded = [round(v, 2) for v in all_original]
    pred_rounded = [round(v, 2) for v in all_predicted]
    exact_match = sum(o == p for o, p in zip(orig_rounded, pred_rounded))
    close_match = sum(abs(o - p) <= 0.05 for o, p in zip(orig_rounded, pred_rounded))

    print(f"关系名完全一致（四舍五入后相同）: {exact_match}/{len(all_original)} = {exact_match/len(all_original)*100:.1f}%")
    print(f"差距 ≤0.05（±1个关系档位）:      {close_match}/{len(all_original)} = {close_match/len(all_original)*100:.1f}%")
    print()

    if corr > 0.7:
        print("结论：DKT 输出与原始 kc_pre 趋势一致，可用于替换简单正确率公式。")
    elif corr > 0.4:
        print("结论：DKT 输出与原始 kc_pre 趋势中等相关，建议用更多数据训练提升一致性。")
    else:
        print("结论：一致性较低，建议检查训练数据或延长训练轮数。")


if __name__ == "__main__":
    main()
