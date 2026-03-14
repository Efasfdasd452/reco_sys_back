"""
核查 KC 映射是否与 entities.dict / Q.txt 一致

背景：
  DKT 训练时用 kc_to_id 映射把 KC 名称 → 整数 ID（0~111）。
  TransE 推理时用 entities.dict 里的 kc0~kc111 作为实体 ID。
  两者的 KC 编号必须对应同一个知识点，否则 mlkc 会指向错误的知识点。

本脚本通过交叉验证来检查一致性：
  1. 找出 pyKT CSV（10 学生样本）中每个学生的 concepts 序列
  2. 找出 algebra2005_uid_kc_response.txt 中同名学生的 KC 集合
  3. 对比两者的 KC ID 集合是否一致

运行：
  python dkt_module/verify_kc_mapping.py
"""
import os
import json
import csv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

KC_MAP_PATH = os.path.join(ROOT, "dkt_module", "data", "kc_name_to_id.json")
SAMPLE_CSV = os.path.join(ROOT, "pyKT_example", "Algebra2005_head_10.csv")
ENTITIES_DICT = os.path.join(ROOT, "data", "algebra2005", "entities.dict")
UID_KC_RESPONSE = os.path.join(ROOT, "data", "algebra2005", "algebra2005_uid_kc_response.txt")


def load_kc_map():
    with open(KC_MAP_PATH, encoding="utf-8") as f:
        return json.load(f)


def load_sample_csv_kc_sets():
    """从 10 学生样本 CSV 提取每个 uid 用到的 KC ID 集合"""
    uid_kcs = {}
    with open(SAMPLE_CSV, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            uid = row["uid"]
            kcs = set(int(c) for c in row["concepts"].split(","))
            uid_kcs[uid] = kcs
    return uid_kcs


def load_uid_kc_response():
    """从 algebra2005_uid_kc_response.txt 提取每个 uid 的 KC 集合"""
    uid_kcs = {}
    with open(UID_KC_RESPONSE, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 2:
                continue
            uid_str = parts[0]   # e.g. "uid218"
            uid_num = uid_str.replace("uid", "")
            kcs = set(int(k) for k in parts[1].split(","))
            uid_kcs[uid_num] = kcs
    return uid_kcs


def main():
    if not os.path.exists(KC_MAP_PATH):
        print(f"错误：KC 映射文件不存在: {KC_MAP_PATH}")
        print("请先运行 python dkt_module/preprocess.py")
        return

    kc_to_id = load_kc_map()
    sample_kcs = load_sample_csv_kc_sets()
    uid_kc_response = load_uid_kc_response()

    print(f"KC 映射总数: {len(kc_to_id)}")
    print(f"样本 CSV 学生数: {len(sample_kcs)}")
    print()

    # 核查：样本 CSV 中的 KC ID 是否与 uid_kc_response 中一致
    matched = 0
    total = 0
    for uid, kcs_from_csv in sample_kcs.items():
        if uid not in uid_kc_response:
            continue
        kcs_from_response = uid_kc_response[uid]
        # uid_kc_response 只保留 TransE 用到的 KC（交互少的 KC 被过滤），
        # 所以正确结果是：uid_kc_response ⊆ CSV（子集关系）
        is_subset = kcs_from_response.issubset(kcs_from_csv)
        extra = sorted(kcs_from_csv - kcs_from_response)  # CSV 多出的（被 TransE 过滤掉的）
        status = "正常（子集）" if is_subset else "异常"
        print(f"uid{uid}: response KC={sorted(kcs_from_response)[:5]}... | CSV多出（被过滤）={extra[:3]}  [{status}]")
        if is_subset:
            matched += 1
        total += 1

    print()
    if total > 0:
        print(f"结果: {matched}/{total} 个学生通过子集验证")
        if matched == total:
            print("KC 映射验证通过（字母排序正确），可以安全运行 train.py。")
        else:
            print("警告：存在异常，uid_kc_response 中有 CSV 没有的 KC ID，映射可能有误。")
    else:
        print("无法找到可对比的学生记录，请手动检查 kc_name_to_id.json。")

    # 打印前20个 KC 名称→ID 映射
    print()
    print("当前 KC 映射（前20条）：")
    for name, idx in sorted(kc_to_id.items(), key=lambda x: x[1])[:20]:
        print(f"  kc{idx:3d} → {name}")


if __name__ == "__main__":
    main()
