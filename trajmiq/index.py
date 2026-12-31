"""Shared 16-byte code with full (unscreened) scoring for any learned allocation."""
from dataclasses import dataclass
from functools import cached_property
from itertools import combinations
from pathlib import Path

import faiss
import numpy as np

from .core.constants import METRIC_NAMES
from .core.eval import _make_quiet_pq
from .quantization import fit_rd_rq16_on_train


@dataclass
class SharedIndex:
    codes: np.ndarray        # [N, 16] uint8; never stores full gallery vectors
    blocks: np.ndarray       # [16] semantic block assigned to each byte
    centers: np.ndarray      # [16, 256, 8] in original, centered coordinates
    shift: np.ndarray        # [16, 8]
    weights: np.ndarray      # [4, 16, 8]

    @classmethod
    def fit(cls, vectors, gates, train_end, layout='residual'):
        x = np.ascontiguousarray(vectors, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != 128 or not 256 <= train_end <= len(x):
            raise ValueError('Expected N x 128 vectors with a training prefix of at least 256')
        w = np.stack([np.asarray(gates[m]).reshape(128) for m in METRIC_NAMES]).astype('f')
        if not np.isfinite(x).all() or not np.isfinite(w).all() or np.any(w < 0):
            raise ValueError('Invalid embeddings or gates')
        if layout == 'residual':
            shift, scale, _, _, stages, _ = fit_rd_rq16_on_train(x, dict(zip(METRIC_NAMES,w)), train_end)
            selected = [(b, c, book) for b, stage in enumerate(stages) for c, book in stage]
            blocks = np.array([b for b, _, _ in selected], dtype=np.int32)
            codes = np.column_stack([c for _, c, _ in selected])
            centers = np.stack([book / scale[8*b:8*b+8] for b, _, book in selected])
        elif layout == 'uniform':
            pq = _make_quiet_pq(faiss, 128, 16, 8)
            pq.train(x[:train_end])
            codes = pq.sa_encode(x)
            blocks = np.arange(16, dtype=np.int32)
            centers = faiss.vector_to_array(pq.pq.centroids).reshape(16, 256, 8).copy()
            shift = np.zeros(128, dtype='f')
        else:
            raise ValueError('Unknown layout')
        if codes.shape != (len(x), 16) or codes.dtype != np.uint8:
            raise RuntimeError('Expected exactly 16 bytes per record')
        return cls(codes,blocks,centers,shift.reshape(16,8),w.reshape(4,16,8))

    @property
    def allocation(self):
        return np.bincount(self.blocks, minlength=16).tolist()

    def save(self, path):
        with Path(path).open('xb') as f:
            np.savez(f,codes=self.codes,blocks=self.blocks,centers=self.centers,
                     shift=self.shift,weights=self.weights)

    @classmethod
    def load(cls, path):
        with np.load(path,allow_pickle=False) as data:
            return cls(**{k:data[k] for k in cls.__annotations__})

    @cached_property
    def cross_terms(self):
        # Products within a block account for the residual stages. Compute once per index.
        products = {}
        for j, w in enumerate(self.weights.astype('d')):
            books = self.centers * w[self.blocks,None,:]
            products[j] = [(a,b,2*(books[a]@books[b].T))
                           for a,b in combinations(range(16),2) if self.blocks[a]==self.blocks[b]]
        return products

    def scores(self, query, measure):
        """Weighted distances to the reconstructions, without reconstructing gallery vectors."""
        j = METRIC_NAMES.index(measure)
        weights = self.weights[j].astype('d')
        delta = (np.asarray(query, dtype='d').reshape(16,8) - self.shift) * weights
        books = self.centers * weights[self.blocks,None,:]
        lut = (books**2).sum(axis=2) - 2*np.einsum('bki,bi->bk',books,delta[self.blocks])
        result = np.full(len(self.codes), np.sum(delta**2), dtype='d')
        for i, row in enumerate(lut):
            result += row[self.codes[:,i]]
        for a,b,table in self.cross_terms[j]:
            result += table[self.codes[:,a],self.codes[:,b]]
        return result

    def search(self, query, measure, depth=50, exclude=None):
        if not 1 <= depth <= len(self.codes) - int(exclude is not None):
            raise ValueError('Invalid candidate count')
        scores = self.scores(query, measure)
        if exclude is not None:
            if not 0 <= exclude < len(self.codes):
                raise ValueError('Invalid excluded ID')
            scores[exclude] = np.inf
        return np.argsort(scores, kind='stable')[:depth]
