"""
DKT 模块配置
路径均相对于项目根目录
"""
import os

# 项目根目录（dkt_module 的上级）
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 数据路径
# 注意：pyKT_example 里只有 10 个学生的样本，训练需要完整数据集
# 完整数据集格式与 Algebra2005_head_10.csv 相同，字段：
#   uid, questions, concepts, timestamps, kc_pre, responses, next_kc_pre, time_interval, frkc
DATA_CSV = os.path.join(ROOT_DIR, "pyKT_example", "Algebra2005_head_10.csv")

# 模型保存路径
MODEL_DIR = os.path.join(ROOT_DIR, "dkt_module", "saved_model")
MODEL_PATH = os.path.join(MODEL_DIR, "dkt.pt")

# DKT 超参数
NUM_C = 112          # 知识点数量（对应 Q.txt 的 112 列）
EMB_SIZE = 64        # 嵌入维度（与 pyKT 默认值对齐）
HIDDEN_SIZE = 128    # LSTM 隐层大小
DROPOUT = 0.2

# 训练超参数
EPOCHS = 50
BATCH_SIZE = 32
LR = 1e-3
MAX_SEQ_LEN = 200    # 截断过长序列，避免显存溢出
TRAIN_RATIO = 0.8    # 训练/验证集比例

# 设备
DEVICE = "cuda" if __import__("torch").cuda.is_available() else "cpu"
