import os
from pathlib import Path
from dotenv import load_dotenv

# 加载 .env 文件（如果存在）
load_dotenv(Path(__file__).parent / ".env")

DATA_PATH: str = os.getenv("DATA_PATH", "../data/algebra2005")
EMBEDDING_PATH: str = os.getenv("EMBEDDING_PATH", "./models/algebra2005/TransE_adv")
API_KEY: str = os.getenv("API_KEY", "")
HOST: str = os.getenv("HOST", "0.0.0.0")
PORT: int = int(os.getenv("PORT", "8000"))
GAMMA: float = float(os.getenv("GAMMA", "12.0"))
