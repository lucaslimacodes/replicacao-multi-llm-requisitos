"""Matching GT × requisitos gerados — réplica de do_best_matches_hungarian (célula 74)
e match_bidir_hungarian (célula 81), com a configuração usada no artigo:
fuse="mean" (Sim_avg = média dos 3 cossenos), sem z-score, τ = 0.80, Hungarian 1-para-1.

Cossenos vetorizados (mesma fórmula do _cos original, com eps = 1e-12).
"""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


def _cos_matrix(A: np.ndarray, B: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    na = np.linalg.norm(A, axis=1, keepdims=True) + eps
    nb = np.linalg.norm(B, axis=1, keepdims=True) + eps
    return (A @ B.T) / (na * nb.T)


def similarity_components(texts_a: list[str], texts_b: list[str], vectors: dict) -> dict:
    """{spec: matriz de cosseno |A|×|B|} para cada encoder em `vectors` ({spec: {texto: vetor}})."""
    return {spec: _cos_matrix(np.stack([vecs[t] for t in texts_a]).astype(np.float64),
                              np.stack([vecs[t] for t in texts_b]).astype(np.float64))
            for spec, vecs in vectors.items()}


def hungarian(S: np.ndarray, tau: float) -> list[tuple[int, int]]:
    BIG = 1e6
    cost = 1.0 - S
    cost[S < tau] = BIG
    rows, cols = linear_sum_assignment(cost)
    return [(i, j) for i, j in zip(rows, cols) if cost[i, j] < BIG]


def match_bidir(gt_texts: list[str], req_texts: list[str], vectors: dict, tau: float = 0.80):
    """Métricas como em match_bidir_hungarian: TP = min(hits GT→REQ, hits REQ→GT),
    FN = GTs sem par, FP = requisitos gerados sem par. Retorna (stats, df_pares)."""
    if not req_texts:
        n = len(gt_texts)
        return {"tp": 0, "fp": 0, "fn": n, "n_gt": n, "n_req": 0,
                "precision": 0.0, "recall": 0.0, "f1": 0.0}, pd.DataFrame()

    comps = similarity_components(gt_texts, req_texts, vectors)
    S = sum(comps.values()) / len(comps)

    pairs_gt = hungarian(S.copy(), tau)        # GT -> REQ
    pairs_req = hungarian(S.T.copy(), tau)     # REQ -> GT (o original roda a função com os papéis trocados)
    hits_gt, hits_req = len(pairs_gt), len(pairs_req)

    tp = min(hits_gt, hits_req)
    fn = len(gt_texts) - hits_gt
    fp = len(req_texts) - hits_req
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0

    rows = [{"gt": gt_texts[i], "req": req_texts[j], "sim_avg": S[i, j],
             **{f"sim_{k}": M[i, j] for k, M in comps.items()}} for i, j in pairs_gt]
    stats = {"tp": tp, "fp": fp, "fn": fn, "n_gt": len(gt_texts), "n_req": len(req_texts),
             "precision": p, "recall": r, "f1": f1}
    return stats, pd.DataFrame(rows)
