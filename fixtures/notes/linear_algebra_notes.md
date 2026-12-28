# 线性代数复习笔记

## 第三章 特征值与特征向量

实对称矩阵具有非常优良的谱性质：所有特征值均为实数，且可以正交对角化。

## 第四章 特征值正交化与施密特正交化

1. **不同特征值对应的特征向量天然正交**：若 $A^T = A$ 且 $\lambda_1 \neq \lambda_2$，则 $v_1^T v_2 = 0$。
2. **重特征值子空间的正交化**：若某个特征值重数大于 1，同一特征子空间内选出的线性无关特征向量不一定正交，需要用 **Gram-Schmidt 施密特正交化**（对应 `gram_schmidt_orthogonalize` in [linalg_utils.py](../src/linalg_utils.py)）将其化为标准正交基，从而构造正交矩阵 $Q$ 满足 $Q^T A Q = \Lambda$。
3. 详细讲义推导见 `linear_algebra_lecture.pdf` 第 3 页。
