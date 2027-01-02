"""Compiled one-step per-token Newton residual ridge over [u_t; q_t; l_t]."""

import math
import numpy as np

CTX_LEN = 32
NEWTON_EPS = 0.05
NEWTON_CLIP = 100.0
NEWTON_RANK = 32
NEWTON_LAM = 0.05


def _rms_norm_rows(mat):
    rms = np.sqrt(np.mean(mat * mat, axis=1, keepdims=True) + 1e-12)
    out = mat / rms
    out[0] = 0.0
    return out


def _extract_feature(prefix, p_base, e_norm):
    """Extract [u_t; q_t; l_t] feature vector from prefix IDs and base probs."""
    x = np.asarray(prefix[-CTX_LEN:], dtype=int)
    known = x[x != 0]
    d = e_norm.shape[1]
    if len(known):
        u_t = e_norm[known].mean(axis=0)
        l_t = e_norm[known[-1]]
    else:
        u_t = np.zeros(d, dtype=np.float64)
        l_t = np.zeros(d, dtype=np.float64)
    q_t = p_base @ e_norm
    q_t = q_t / math.sqrt(float(np.mean(q_t * q_t)) + 1e-12)
    return np.concatenate([u_t, q_t, l_t])


def compile_newton_residual(bank, calib_streams, max_samples=16000, rank=NEWTON_RANK, lam=NEWTON_LAM):
    """Compile a low-rank per-token Newton residual logit correction from out-of-compilation streams."""
    from model import Model, WINDOW

    if not calib_streams:
        return {}
    m = Model(bank)
    e_norm = _rms_norm_rows(bank["embedding"].astype(np.float64))
    v = len(bank["terms"])

    # Collect (feature, target, log_p, p) samples across calib_streams
    feats = []
    targets = []
    probs = []
    for stream in calib_streams:
        ids = m.encode(stream)
        for i in range(1, len(ids)):
            tgt = int(ids[i])
            if tgt == 0:
                continue
            pref = ids[max(0, i - WINDOW) : i]
            p = np.clip(m.predict(pref), 1e-12, 1.0)
            feats.append(_extract_feature(pref, p, e_norm))
            targets.append(tgt)
            probs.append(p.astype(np.float32))
            if len(targets) >= max_samples:
                break
        if len(targets) >= max_samples:
            break

    n_tot = len(targets)
    if n_tot < 256:
        return {}

    X = np.stack(feats, axis=0)  # (N, 3d)
    y_idx = np.array(targets, dtype=np.int64)
    P = np.stack(probs, axis=0).astype(np.float64)  # (N, V)

    # 80/20 split for closed-form solve vs scalar alpha calibration
    cut = int(0.8 * n_tot)
    X_fit, X_cal = X[:cut], X[cut:]
    y_fit, y_cal = y_idx[:cut], y_idx[cut:]
    P_fit, P_cal = P[:cut], P[cut:]

    mu = X_fit.mean(axis=0)
    sd = np.maximum(X_fit.std(axis=0), 1e-6)
    Z_fit = np.concatenate([(X_fit - mu) / sd, np.ones((len(X_fit), 1))], axis=1)
    Z_cal = np.concatenate([(X_cal - mu) / sd, np.ones((len(X_cal), 1))], axis=1)

    # Single-pass per-token diagonal Newton residual cross-covariance
    d_feat = Z_fit.shape[1]
    C = (Z_fit.T @ Z_fit) / float(len(Z_fit))
    G = np.zeros((v, d_feat), dtype=np.float64)
    chunk = 1024
    for s in range(0, len(Z_fit), chunk):
        e = min(len(Z_fit), s + chunk)
        pb = P_fit[s:e]
        r = -pb
        r[np.arange(e - s), y_fit[s:e]] += 1.0
        denom = pb * (1.0 - pb) + NEWTON_EPS
        r = np.clip(r / denom, -NEWTON_CLIP, NEWTON_CLIP)
        G += r.T @ Z_fit[s:e]
    G /= float(len(Z_fit))
    G[0] = 0.0

    # Covariance-aware truncated SVD: W_k = [G R^{-1/2}]_k R^{-1/2}
    R = C + lam * np.eye(d_feat, dtype=np.float64)
    evals, evecs = np.linalg.eigh(R)
    evals = np.maximum(evals, 1e-12)
    R_inv_sqrt = (evecs * (1.0 / np.sqrt(evals))[None, :]) @ evecs.T
    M = G @ R_inv_sqrt
    U, S, Vt = np.linalg.svd(M, full_matrices=False)
    k = min(rank, len(S))
    W_u = U[:, :k] * S[:k][None, :]  # (V, k)
    W_v = Vt[:k, :] @ R_inv_sqrt     # (k, D)
    W_u[0] = 0.0

    # Calibrate scalar alpha on the 20% held-out slice
    log_P_cal = np.log(np.clip(P_cal, 1e-12, 1.0))
    log_P_cal[:, 0] = -1e9
    delta_cal = (Z_cal @ W_v.T) @ W_u.T  # (N_cal, V)

    best_alpha = 0.0
    best_nll = float("inf")
    for alpha in (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
        logits = log_P_cal + alpha * delta_cal
        logits[:, 0] = -1e9
        logits -= logits.max(axis=1, keepdims=True)
        lse = np.log(np.exp(logits).sum(axis=1))
        nll = float(np.mean(lse - logits[np.arange(len(y_cal)), y_cal]))
        if nll < best_nll:
            best_nll = nll
            best_alpha = alpha

    return {
        "newton_u": W_u.astype("f"),
        "newton_v": W_v.astype("f"),
        "newton_mu": mu.astype("f"),
        "newton_sd": sd.astype("f"),
        "newton_alpha": np.array(best_alpha, dtype="f"),
    }


class NewtonResidual:
    """Apply compiled low-rank per-token Newton residual correction to base probabilities."""

    def __init__(self, bank):
        self.e_norm = _rms_norm_rows(bank["embedding"].astype(np.float64))
        self.u = bank["newton_u"].astype(np.float64)
        self.v = bank["newton_v"].astype(np.float64)
        self.mu = bank["newton_mu"].astype(np.float64)
        self.sd = bank["newton_sd"].astype(np.float64)
        self.alpha = float(bank["newton_alpha"])

    def apply(self, prefix, p_base):
        if self.alpha <= 0.0:
            return p_base
        feat = _extract_feature(prefix, p_base, self.e_norm)
        z = np.empty(len(feat) + 1, dtype=np.float64)
        z[:-1] = (feat - self.mu) / self.sd
        z[-1] = 1.0
        delta = self.u @ (self.v @ z)
        logits = np.log(np.clip(p_base, 1e-12, 1.0)) + self.alpha * delta
        logits[0] = -np.inf
        logits -= np.max(logits[1:])
        e = np.exp(logits)
        e[0] = 0.0
        s = float(e.sum())
        return (e / s) if s > 0.0 else p_base
