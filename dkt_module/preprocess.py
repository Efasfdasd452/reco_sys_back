"""
原始 KDD Cup 格式 → pyKT CSV 格式 预处理脚本

输入：algebra_2005_2006_train.txt（zip 内）
输出：
  - dkt_module/data/algebra2005_dkt.csv   （DKT 训练用）
  - dkt_module/data/kc_name_to_id.json    （KC 名称 → ID 映射表，可人工核查）

KC ID 映射方式：字母顺序排列（0~111），与 entities.dict 的 kc0~kc111 一一对应。
若发现映射有误，可修改 build_kc_mapping() 里的排序逻辑。

运行：
  python dkt_module/preprocess.py
  python dkt_module/preprocess.py --zip data/algebra_2005_2006.zip
"""
import os
import csv
import json
import zipfile
import argparse
from collections import defaultdict


def build_kc_mapping(zip_path: str):
    """从原始数据提取全部 KC 名称，按字母顺序赋予 0~111 的整数 ID"""
    kc_set = set()
    with zipfile.ZipFile(zip_path) as zf:
        with zf.open("algebra_2005_2006_train.txt") as f:
            next(f)
            for line in f:
                cols = line.decode("utf-8", errors="replace").split("\t")
                if len(cols) < 18:
                    continue
                kc_col = cols[17].strip()
                if kc_col and kc_col != "NA":
                    for kc in kc_col.split("~~"):
                        kc = kc.strip()
                        if kc:
                            kc_set.add(kc)

    kc_list = sorted(kc_set)   # 字母排序
    kc_to_id = {name: idx for idx, name in enumerate(kc_list)}
    return kc_to_id


def parse_raw(zip_path: str, kc_to_id: dict):
    """
    读取 train.txt，按学生分组，构造答题序列

    每个学生：按 Step Start Time 排序后，得到：
      - questions:   exercise index（Problem Name 的顺序编号）
      - concepts:    KC ID（整数）
      - responses:   1=答对，0=答错（Correct First Attempt）
      - timestamps:  毫秒时间戳
    """
    # 收集所有 Problem Name，赋 exercise ID（出现顺序）
    problem_to_id = {}

    # 按学生存放 raw rows
    student_rows = defaultdict(list)

    with zipfile.ZipFile(zip_path) as zf:
        with zf.open("algebra_2005_2006_train.txt") as f:
            next(f)
            for line in f:
                cols = line.decode("utf-8", errors="replace").split("\t")
                if len(cols) < 18:
                    continue

                student = cols[1].strip()
                problem = cols[3].strip()        # Problem Name
                start_time = cols[6].strip()     # Step Start Time
                correct = cols[13].strip()       # Correct First Attempt
                kc_col = cols[17].strip()        # KC(Default)

                # 跳过无 KC 或无答对/错信息的行
                if not kc_col or kc_col == "NA":
                    continue
                if correct not in ("0", "1"):
                    continue

                # 解析多 KC（以 ~~ 分隔）
                kcs = [kc.strip() for kc in kc_col.split("~~") if kc.strip() in kc_to_id]
                if not kcs:
                    continue

                # Problem Name → exercise ID
                if problem not in problem_to_id:
                    problem_to_id[problem] = len(problem_to_id)

                student_rows[student].append({
                    "problem_id": problem_to_id[problem],
                    "kcs": kcs,
                    "time": start_time,
                    "correct": int(correct),
                })

    return student_rows, problem_to_id


def rows_to_sequence(rows: list, kc_to_id: dict):
    """
    将一个学生的 rows 转成 DKT 需要的序列格式。

    一道题可能涉及多个 KC，每个 KC 单独作为一条 interaction。
    （与 pyKT 处理多 KC 的逻辑一致）
    """
    # 按时间排序
    rows_sorted = sorted(rows, key=lambda r: r["time"])

    questions, concepts, timestamps, responses = [], [], [], []

    for row in rows_sorted:
        # 解析时间戳为毫秒（格式: "2005-09-09 12:24:35.0"）
        try:
            from datetime import datetime
            dt = datetime.strptime(row["time"], "%Y-%m-%d %H:%M:%S.%f")
            ts_ms = int(dt.timestamp() * 1000)
        except Exception:
            ts_ms = 0

        for kc_name in row["kcs"]:
            questions.append(row["problem_id"])
            concepts.append(kc_to_id[kc_name])
            timestamps.append(ts_ms)
            responses.append(row["correct"])

    return questions, concepts, timestamps, responses


def main(args):
    out_dir = os.path.join(os.path.dirname(__file__), "data")
    os.makedirs(out_dir, exist_ok=True)

    out_csv = os.path.join(out_dir, "algebra2005_dkt.csv")
    out_kc_map = os.path.join(out_dir, "kc_name_to_id.json")

    print(f"读取原始数据: {args.zip}")

    # 1. 建立 KC 映射
    kc_to_id = build_kc_mapping(args.zip)
    print(f"KC 总数: {len(kc_to_id)}")

    # 保存 KC 映射（供人工核查）
    with open(out_kc_map, "w", encoding="utf-8") as f:
        json.dump(kc_to_id, f, ensure_ascii=False, indent=2)
    print(f"KC 映射已保存: {out_kc_map}")

    # 2. 解析原始数据
    print("解析原始数据...")
    student_rows, problem_to_id = parse_raw(args.zip, kc_to_id)
    print(f"学生数: {len(student_rows)}，习题数: {len(problem_to_id)}")

    # 3. 按学生排列，分配数字 UID（按第一次出现顺序）
    student_list = sorted(student_rows.keys())   # 字母排序确保可复现
    uid_map = {s: i for i, s in enumerate(student_list)}

    # 4. 写出 CSV
    print(f"写出 CSV: {out_csv}")
    written = 0
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["uid", "questions", "concepts", "timestamps", "responses"])
        for student, uid_int in uid_map.items():
            rows = student_rows[student]
            q, c, ts, r = rows_to_sequence(rows, kc_to_id)
            if len(q) < 2:
                continue
            writer.writerow([
                uid_int,
                ",".join(map(str, q)),
                ",".join(map(str, c)),
                ",".join(map(str, ts)),
                ",".join(map(str, r)),
            ])
            written += 1

    print(f"完成！写出 {written} 个学生，CSV 路径: {out_csv}")
    print()
    print("注意：请用 verify_kc_mapping.py 核查 KC ID 映射是否与 entities.dict 一致，")
    print("确认无误后再运行 train.py。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--zip",
        type=str,
        default=os.path.join(os.path.dirname(__file__), "..", "data", "algebra_2005_2006.zip"),
    )
    args = parser.parse_args()
    main(args)
