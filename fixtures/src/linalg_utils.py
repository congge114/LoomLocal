"""Linear algebra helpers: Gram-Schmidt orthogonalization & symmetric eigenspace."""
from __future__ import annotations

import math
from typing import Sequence


def gram_schmidt_orthogonalize(vectors: Sequence[Sequence[float]]) -> list[list[float]]:
    """对一组线性无关特征向量执行施密特正交化（Gram-Schmidt orthogonalization）。"""
    basis: list[list[float]] = []
    for raw in vectors:
        v = [float(x) for x in raw]
        for u in basis:
            dot_vu = sum(a * b for a, b in zip(v, u))
            dot_uu = sum(a * a for a in u)
            if dot_uu > 1e-12:
                proj = dot_vu / dot_uu
                v = [a - proj * b for a, b in zip(v, u)]
        norm = math.sqrt(sum(a * a for a in v))
        if norm > 1e-12:
            basis.append([a / norm for a in v])
    return basis


def verify_orthogonal_eigenvectors(v1: Sequence[float], v2: Sequence[float]) -> bool:
    """检查实对称矩阵不同特征值对应的特征向量是否正交（内积趋近于 0）。"""
    inner = sum(a * b for a, b in zip(v1, v2))
    return abs(inner) < 1e-9
