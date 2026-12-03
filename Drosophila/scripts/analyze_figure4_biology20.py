"""Paper dependency extracted from the original analysis; see provenance/code_extraction.json."""
import numpy as np

def fdr(p):
    p = np.asarray(p)
    order = np.argsort(p)
    q = np.empty(len(p))
    q[order] = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p)+1))[::-1])[::-1].clip(0, 1)
    return q
