"""Paper dependency extracted from the original analysis; see provenance/code_extraction.json."""
import numpy as np

def normalize(a):
    return a.multiply(1/np.maximum(np.asarray(a.sum(1)).ravel(), 1e-30)[:, None]).tocsr()
