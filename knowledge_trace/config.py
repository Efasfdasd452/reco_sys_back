from pathlib import Path

# 路径
ROOT = Path(__file__).parent.parent
DATA_PATH = ROOT / "data" / "algebra2005"
CKPT_PATH = Path(__file__).parent / "checkpoints"

# DKT 超参数
EMB_SIZE = 64
HIDDEN_SIZE = 128
SEQ_LEN = 200          # 序列截断长度（过长的序列切片）
BATCH_SIZE = 32
NUM_EPOCHS = 50
LEARNING_RATE = 0.001
TRAIN_RATIO = 0.8      # 训练/测试分割比例

# 遗忘率指数衰减系数 exfr = exp(-LAMBDA * steps_since_last)
LAMBDA = 0.1
