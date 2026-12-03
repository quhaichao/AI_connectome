"""Paper dependency extracted from the original analysis; see provenance/code_extraction.json."""
import numpy as np

def sustained(times, above, duration):
    """First full-duration window with true endpoints and >=80% support; NaN=censored."""
    above = np.asarray(above, bool)
    if above.ndim == 1:
        above = above[:, None]
    result = np.full(above.shape[1], np.nan)
    previous = np.full_like(result, np.nan)
    for i, t in enumerate(times):
        j = max(np.searchsorted(times, t + duration), i + 2)
        if j >= len(times):
            continue
        if j - i + 1 < 3:
            continue
        good = above[i] & above[j] & (above[i : j + 1].mean(0) >= 0.8) & ~np.isfinite(result)
        result[good] = t
        previous[good] = times[max(i - 1, 0)]
    return result, previous

def bootstrap_fc(cubes, mask, seed):
    rng = np.random.default_rng(33200 + seed)
    b = 200
    idx = rng.integers(0, cubes.shape[2], size=(b, 16, cubes.shape[2]))
    tri = np.triu_indices(cubes.shape[-1], 1)
    result = np.empty((len(cubes), b, int(mask.sum())), np.float32)
    for t, cube in enumerate(cubes):
        mean = cube[np.arange(16)[None, :, None], idx].mean(2)
        c = mean - mean.mean(1, keepdims=True)
        gram = c.transpose(0, 2, 1) @ c
        sd = np.sqrt(np.maximum(np.diagonal(gram, axis1=1, axis2=2), 0))
        denom = sd[:, :, None] * sd[:, None, :]
        fc = np.divide(gram, denom, out=np.full_like(gram, np.nan), where=denom > 1e-30)
        result[t] = fc[:, tri[0], tri[1]][:, mask]
    return result
