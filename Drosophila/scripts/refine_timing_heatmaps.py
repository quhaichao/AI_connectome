"""Paper dependency extracted from the original analysis; see provenance/code_extraction.json."""
import numpy as np

def trailing_average(steps, values, window):
    """Exact trailing box average of piecewise-linear observations; pre-zero equals baseline.

    Uses only observations at or before each snapshot. Window units are training
    steps, rather than numbers of snapshots. Keep nonfinite columns undefined.
    """
    steps = np.asarray(steps, dtype=float)
    values = np.asarray(values, dtype=float)
    if len(steps) != len(values) or len(steps) < 2 or steps[0] != 0 or np.any(np.diff(steps) <= 0):
        raise ValueError("Expected increasing snapshot steps starting at zero")
    if window < 0:
        raise ValueError("Smoothing window must be nonnegative")
    if window == 0:
        return values.copy()
    integral = np.vstack(
        [
            np.zeros_like(values[0]),
            np.cumsum(np.diff(steps)[:, None] * (values[:-1] + values[1:]) / 2, axis=0),
        ]
    )
    output = np.empty_like(values)
    for i, end in enumerate(steps):
        start = end - window
        if start < 0:
            left_integral = start * values[0]
        else:
            j = min(np.searchsorted(steps, start, side="right") - 1, i)
            duration = start - steps[j]
            slope = (values[j + 1] - values[j]) / (steps[j + 1] - steps[j]) if j < i else 0
            left_integral = integral[j] + duration * values[j] + duration**2 * slope / 2
        output[i] = (integral[i] - left_integral) / window
    return output
