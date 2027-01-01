"""Zero-gradient cross-world relational intertwining and analogical forward projection."""

import numpy as np


def _norm_frob(x):
    n = float(np.linalg.norm(x, "fro"))
    return x / max(n, 1e-12)


def write_pdelta(mat, key, val, beta=1.0):
    """Projected-Delta write: M <- M + beta * (v - (v^T M k) v) k^T."""
    proj = float(val @ (mat @ key))
    mat += beta * np.outer(val - proj * val, key)


def structural_signature(mats, code):
    """Coordinate-free structural signature over one or more relational matrices."""
    feats = []
    for m in mats:
        m1 = m @ code
        mt1 = m.T @ code
        m2 = m @ m1
        mt2 = m.T @ mt1
        feats.extend(
            [
                float(np.linalg.norm(m1)),
                float(np.linalg.norm(mt1)),
                float(np.linalg.norm(m2)),
                float(np.linalg.norm(mt2)),
            ]
        )
    return np.array(feats, dtype=np.float64)


def zero_anchor_init(codes, src_ids, tgt_ids, ms_list, mt_list, tau=0.25):
    """Initialize a cross-world correspondence S0 from structural signatures alone."""
    d = codes.shape[1]
    s0 = np.zeros((d, d), dtype=np.float64)
    s_sigs = np.array([structural_signature(ms_list, codes[i]) for i in src_ids])
    t_sigs = np.array([structural_signature(mt_list, codes[j]) for j in tgt_ids])
    for a_i, u in enumerate(src_ids):
        dists = np.sum((t_sigs - s_sigs[a_i]) ** 2, axis=1)
        w = np.exp(-dists / tau)
        w /= max(float(w.sum()), 1e-12)
        for b_j, v in enumerate(tgt_ids):
            s0 += w[b_j] * np.outer(codes[u], codes[v])
    return _norm_frob(s0)


def solve_intertwiner(ms_list, mt_list, s0, gamma=0.25, steps=50):
    """Solve the anchored multi-relation D4 intertwining objective in matrix space."""
    d = s0.shape[0]
    a_l = np.zeros((d, d), dtype=np.float64)
    a_r = np.zeros((d, d), dtype=np.float64)
    lip = gamma
    for ms, mt in zip(ms_list, mt_list):
        a_l += ms.T @ ms + ms @ ms.T
        a_r += mt @ mt.T + mt.T @ mt
        lip += 4.0 * float(np.linalg.norm(ms, 2) * np.linalg.norm(mt, 2))
    lip += float(np.linalg.norm(a_l, 2) + np.linalg.norm(a_r, 2))
    eta = 0.9 / max(lip, 1e-6)
    s = s0.copy()
    for _ in range(steps):
        cross = np.zeros((d, d), dtype=np.float64)
        for ms, mt in zip(ms_list, mt_list):
            cross += ms.T @ s @ mt + ms @ s @ mt.T
        grad = a_l @ s + s @ a_r - 2.0 * cross + gamma * (s - s0)
        s = s - eta * grad
    return _norm_frob(s)


def project_operator(s_mat, ms):
    """Project a source relational operator into target coordinates: S^T M_S S."""
    return s_mat.T @ ms @ s_mat
