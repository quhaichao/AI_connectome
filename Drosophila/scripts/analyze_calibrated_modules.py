"""Paper dependency extracted from the original analysis; see provenance/code_extraction.json."""
import numpy as np

def loss_stages(dataset, method, fraction=(0.1, 0.9), window=20):
    smoothed = method["trailing_average"](dataset["steps"], dataset["loss"][:, None], window)[:, 0]
    progress = (smoothed[0] - smoothed) / (smoothed[0] - smoothed[-1])
    stages = {
        key: int(dataset["steps"][np.flatnonzero(progress >= value)[0]])
        for key, value in zip(("T2", "T3"), fraction)
    }
    stages["T4"] = int(dataset["steps"][-1])
    assert 0 < stages["T2"] < stages["T3"] < stages["T4"]
    return stages
