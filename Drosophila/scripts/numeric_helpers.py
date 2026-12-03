from __future__ import annotations
import numpy as np

def correlation(values: np.ndarray) -> np.ndarray:
    """Columns are neurons; constant neurons stay undefined rather than zero FC."""
    values = np.asarray(values, dtype=np.float64)
    centered = values - values.mean(axis=0)
    gram = centered.T @ centered
    scale = np.sqrt(np.maximum(np.diag(gram), 0))
    denominator = np.outer(scale, scale)
    return np.clip(
        np.divide(gram, denominator, out=np.full_like(gram, np.nan), where=denominator > 1e-30),
        -1,
        1,
    )

def upper(matrix: np.ndarray) -> np.ndarray:
    return matrix[np.triu_indices(len(matrix), 1)]
