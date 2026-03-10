import logging
import os
from typing import Dict, List, Optional

import numpy as np

import config

logger = logging.getLogger(__name__)


class RecommendationEngine:
    """
    推荐引擎：启动时一次性加载嵌入向量，之后每次请求直接计算，无 I/O 开销。
    """

    def __init__(
        self,
        data_path: str = config.DATA_PATH,
        embedding_path: str = config.EMBEDDING_PATH,
        gamma: float = config.GAMMA,
    ):
        self.gamma = gamma
        self._load(data_path, embedding_path)

    # ------------------------------------------------------------------
    # 初始化加载
    # ------------------------------------------------------------------

    def _load(self, data_path: str, embedding_path: str) -> None:
        logger.info("Loading entity embeddings from %s", embedding_path)
        self._entity_emb = np.load(os.path.join(embedding_path, "entity_embedding.npy"))
        self._relation_emb = np.load(os.path.join(embedding_path, "relation_embedding.npy"))

        logger.info("Loading dictionaries from %s", data_path)
        self._entity2id: Dict[str, int] = {}
        with open(os.path.join(data_path, "entities.dict"), encoding="utf-8") as f:
            for line in f:
                eid, name = line.strip().split("\t")
                self._entity2id[name] = int(eid)

        self._relation2id: Dict[str, int] = {}
        with open(os.path.join(data_path, "relations.dict"), encoding="utf-8") as f:
            for line in f:
                rid, name = line.strip().split("\t")
                self._relation2id[name] = int(rid)

        logger.info("Loading Q-matrix from %s", data_path)
        self._Q: List[List[int]] = []
        with open(os.path.join(data_path, "Q.txt"), encoding="utf-8") as f:
            for line in f:
                self._Q.append([int(x) for x in line.strip().split(",")])

        # 构建快速查找字典（名称 → 向量）
        self._entity_lookup: Dict[str, np.ndarray] = {
            name: self._entity_emb[idx] for name, idx in self._entity2id.items()
        }
        self._relation_lookup: Dict[str, np.ndarray] = {
            name: self._relation_emb[idx] for name, idx in self._relation2id.items()
        }

        self.num_entities = len(self._entity2id)
        self.num_relations = len(self._relation2id)
        self.num_exercises = len(self._Q)
        self.num_kcs = len(self._Q[0]) if self._Q else 0

        logger.info(
            "Engine ready: %d entities, %d relations, %d exercises, %d KCs",
            self.num_entities,
            self.num_relations,
            self.num_exercises,
            self.num_kcs,
        )

    # ------------------------------------------------------------------
    # 工具方法
    # ------------------------------------------------------------------

    def _transe_score(
        self, head: np.ndarray, relation: np.ndarray, tail: np.ndarray
    ) -> float:
        """TransE 评分：γ - ||head + relation - tail||₂"""
        return float(self.gamma - np.linalg.norm(head + relation - tail, ord=2))

    def _quantize(self, value: float, decimals: int = 2) -> float:
        """将浮点值限制在 [0, 1] 并四舍五入到指定精度。"""
        return round(float(np.clip(value, 0.0, 1.0)), decimals)

    def _get_relation_emb(self, key: str) -> Optional[np.ndarray]:
        return self._relation_lookup.get(key)

    def _get_entity_emb(self, key: str) -> Optional[np.ndarray]:
        return self._entity_lookup.get(key)

    # ------------------------------------------------------------------
    # 核心推荐接口
    # ------------------------------------------------------------------

    def recommend(
        self,
        mlkc: Dict[str, float],
        pkc: Dict[str, float],
        exfr: Dict[str, float],
        top_n: int = 10,
    ) -> List[dict]:
        """
        为一名学生计算习题推荐。

        Args:
            mlkc: 知识点掌握度 {kc_name: 0.0-1.0}，例如 {"kc0": 0.54}
            pkc:  知识点出现概率 {kc_name: 0.0-1.0}
            exfr: 习题遗忘率 {ex_name: 0.0-1.0}，缺失时默认 0.0
            top_n: 返回的推荐数量

        Returns:
            按评分降序排列的推荐列表，每项包含 exercise_id / exercise_name / score / knowledge_concepts
        """
        rec_emb = self._get_relation_emb("rec")
        if rec_emb is None:
            raise RuntimeError("关系 'rec' 不在嵌入字典中，请检查模型文件。")

        # 预先构建知识状态向量
        s_mlkc: List[np.ndarray] = []
        for kc_name, val in mlkc.items():
            kc_emb = self._get_entity_emb(kc_name)
            rel_key = f"mlkc{self._quantize(val)}"
            rel_emb = self._get_relation_emb(rel_key)
            if kc_emb is not None and rel_emb is not None:
                s_mlkc.append(kc_emb + rel_emb)

        s_pkc: List[np.ndarray] = []
        for kc_name, val in pkc.items():
            kc_emb = self._get_entity_emb(kc_name)
            rel_key = f"pkc{self._quantize(val)}"
            rel_emb = self._get_relation_emb(rel_key)
            if kc_emb is not None and rel_emb is not None:
                s_pkc.append(kc_emb + rel_emb)

        scores: List[tuple] = []  # (exercise_id, score)

        for qid in range(self.num_exercises):
            ex_name = f"ex{qid}"
            ex_emb = self._get_entity_emb(ex_name)
            if ex_emb is None:
                continue

            # fr1：知识掌握度 + 出现概率 → 推荐评分（与 test_TransE_mine.py 一致：只除以 mlkc 数量）
            fr1 = 0.0
            for s in s_mlkc:
                fr1 += self._transe_score(s, rec_emb, ex_emb)
            for s in s_pkc:
                fr1 += self._transe_score(s, rec_emb, ex_emb)
            if len(s_mlkc) > 0:
                fr1 /= len(s_mlkc)

            # fr2：遗忘率 → 推荐评分
            exfr_val = exfr.get(ex_name, 0.0)
            exfr_key = f"exfr{self._quantize(exfr_val)}"
            exfr_rel_emb = self._get_relation_emb(exfr_key)
            if exfr_rel_emb is not None:
                s_efr = ex_emb + exfr_rel_emb
                fr2 = self._transe_score(s_efr, rec_emb, ex_emb)
            else:
                fr2 = 0.0

            scores.append((qid, fr1 + fr2))

        scores.sort(key=lambda x: x[1], reverse=True)
        top = scores[:top_n]

        return [
            {
                "exercise_id": qid,
                "exercise_name": f"ex{qid}",
                "score": round(score, 6),
                "knowledge_concepts": [
                    i for i, v in enumerate(self._Q[qid]) if v == 1
                ],
            }
            for qid, score in top
        ]

    # ------------------------------------------------------------------
    # 元数据接口
    # ------------------------------------------------------------------

    def get_exercises(self) -> List[dict]:
        return [
            {
                "exercise_id": i,
                "exercise_name": f"ex{i}",
                "knowledge_concepts": [j for j, v in enumerate(row) if v == 1],
            }
            for i, row in enumerate(self._Q)
        ]

    def get_knowledge_concepts(self) -> List[dict]:
        return [
            {"kc_id": i, "kc_name": f"kc{i}"}
            for i in range(self.num_kcs)
        ]
