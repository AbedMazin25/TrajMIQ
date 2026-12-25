"""Training-only residual allocation shared by the example, paper and serving experiments."""
import faiss
import numpy as np
from .core.constants import METRIC_NAMES
from .core.eval import _make_quiet_pq


def fit_rd_rq16_on_train(psi: np.ndarray, gates: dict, train_end: int = 50000):
    """Allocate 16 bytes on the training prefix only. Return fitted stages and reconstructions."""
    if train_end < 256 or len(psi) < 256:
        raise ValueError("A 256-centroid quantizer requires at least 256 training vectors")
    mu_tr = psi[:train_end].mean(axis=0, keepdims=True).astype(np.float32)
    psi_c = (psi - mu_tr).astype(np.float32)
    w_norm = []
    for m in METRIC_NAMES:
        wm = gates[m].astype(np.float32)
        sc = float(np.sqrt(np.mean((psi_c[:train_end] * wm[None, :]) ** 2)) + 1e-6)
        w_norm.append(wm / sc)
    rms_scale = np.maximum(np.sqrt(np.mean(np.stack([w * w for w in w_norm], axis=0), axis=0)), 1e-4).astype(np.float32)
    psi_w = (psi_c * rms_scale[None, :]).astype(np.float32)

    faiss.omp_set_num_threads(1)
    def fit1(x_tr, x_all, seed):
        pq = _make_quiet_pq(faiss, 8, 1, 8)
        pq.pq.cp.seed = int(seed)
        pq.train(np.ascontiguousarray(x_tr, dtype=np.float32))
        c = np.empty(len(x_all), dtype=np.uint8)
        for lo in range(0, len(x_all), 32768):
            c[lo:lo + 32768] = pq.sa_encode(np.ascontiguousarray(x_all[lo:lo + 32768], dtype=np.float32))[:, 0]
        return c, faiss.vector_to_array(pq.pq.centroids).reshape(256, 8).copy()

    tr_res = [psi_w[:train_end, b * 8:(b + 1) * 8].copy() for b in range(16)]
    all_res = [psi_w[:, b * 8:(b + 1) * 8].copy() for b in range(16)]
    tr_mse = [float(np.mean(np.sum(r * r, axis=1))) for r in tr_res]
    alloc = [0] * 16; stages = [[] for _ in range(16)]; cand_cache = {}
    for step in range(16):
        top_b = np.argsort(tr_mse)[::-1][:8]
        best_b = -1; best_gain = -1.0; best_fit = None
        for b in top_b:
            if b not in cand_cache:
                c, bk = fit1(tr_res[b], all_res[b], 2021 + step)
                new_r = tr_res[b] - bk[c[:train_end]]
                new_mse = float(np.mean(np.sum(new_r * new_r, axis=1)))
                cand_cache[b] = (tr_mse[b] - new_mse, new_mse, c, bk)
            gain, new_mse, c, bk = cand_cache[b]
            if gain > best_gain:
                best_gain = gain; best_b = int(b); best_fit = (new_mse, c, bk)
        new_mse, c, bk = best_fit
        alloc[best_b] += 1; stages[best_b].append((c, bk))
        tr_res[best_b] = tr_res[best_b] - bk[c[:train_end]]; all_res[best_b] = all_res[best_b] - bk[c]
        tr_mse[best_b] = new_mse; del cand_cache[best_b]

    dec_w = np.zeros((len(psi), 128), dtype=np.float32)
    for b in range(16):
        if alloc[b] > 0:
            dec_w[:, b * 8:(b + 1) * 8] = sum(bk[c] for c, bk in stages[b])
    return mu_tr, rms_scale, psi_w, alloc, stages, dec_w
