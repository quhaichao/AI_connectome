"""Paper dependency extracted from the original analysis; see provenance/code_extraction.json."""
import json
import numpy as np
import pandas as pd
from analyze_calibrated_figure4 import neuron_selector, select_nodes
COLORS={"early":"#c84445","late":"#347ead"}

def dump(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")

def time_kernel(times):
    """20-update Gaussian on real time, interval weights and reflected boundaries."""
    edges = np.r_[0, (times[1:] + times[:-1]) / 2, times[-1]]
    kernel = sum(np.exp(-.5 * ((times[:, None] - centers[None, :]) / 20) ** 2)
                 for centers in (times, -times, 2 * times[-1] - times))
    weights = kernel * np.diff(edges)[None, :]
    return weights / weights.sum(1, keepdims=True), np.diff(edges)

def group_sources(data, dest, cutoff):
    steps, fc = data["steps"], data["matrices"]["FC"]
    keep = steps <= cutoff
    times = steps[keep]
    a, b = np.triu_indices(fc.shape[1], 1)
    raw = fc[keep][:, a, b]
    weights, widths = time_kernel(times)
    smooth = weights @ raw
    baseline = smooth[times <= 20].mean(0)
    window = np.flatnonzero(times >= 20)
    peak, gain = smooth[window].max(0), smooth[window].max(0) - baseline
    eligible = (baseline < .5) & (peak >= .5) & (gain >= .3)
    rms = np.sqrt(np.average((raw - smooth) ** 2, axis=0, weights=widths))
    def crossing(values):
        sm = weights @ values
        base = sm[times <= 20].mean(0)
        level = base + .5 * (sm[window].max(0) - base)
        high = sm[window] >= level
        result = times[window[high.argmax(0)]].astype(float)
        result[~high.any(0) | ~np.isfinite(sm).all(0)] = np.nan
        return result
    split = [data["matrices"][key][keep][:, a, b] for key in ("split_a", "split_b")]
    gap = abs(crossing(split[0]) - crossing(split[1]))
    quality = pd.DataFrame(dict(pair_index=np.arange(len(a)), eligible_rise=eligible,
                                high_frequency_rms=rms, split_onset_gap=gap,
                                pass_noise=rms <= .05, pass_split=gap <= 40))
    quality.to_csv(dest / "pair_quality.csv", index=False)
    ids = np.flatnonzero(eligible & (rms <= .05) & (gap <= 40))
    level = baseline[ids] + .5 * gain[ids]
    onset_index = window[(smooth[window][:, ids] >= level).argmax(0)]
    previous = np.maximum(onset_index - 1, 0)
    slope = (smooth[onset_index, ids] - smooth[previous, ids]) / np.maximum(times[onset_index] - times[previous], 1)
    pairs = pd.DataFrame(dict(pair_index=ids, first_position=a[ids], second_position=b[ids],
                              fc_initial_mean=baseline[ids], peak_fc=peak[ids], rise_amplitude=gain[ids],
                              onset_step=times[onset_index], crossing_slope=slope,
                              peak_step=times[window[smooth[window][:, ids].argmax(0)]], crossing_level=level))
    pairs = pairs.sort_values(["onset_step", "crossing_slope", "peak_step", "peak_fc", "rise_amplitude", "pair_index"],
                               ascending=[True, False, True, False, False, True], kind="stable").reset_index(drop=True)
    pairs["timing_group"] = np.where(np.arange(len(pairs)) < (len(pairs) + 1) // 2, "early", "late")
    selector, _ = neuron_selector()
    chosen = select_nodes(pairs, len(data["nodes"]), selector, n_group=15)
    members = pd.DataFrame(dict(cohort_position=np.arange(len(data["nodes"])), node_index=data["nodes"],
                                panel_position=data["panel"], **{k: chosen[k] for k in ("early_count", "late_count", "total_count", "timing_bias")}))
    members["group"] = "unselected"
    for group in COLORS:
        members.loc[chosen[group + "_nodes"], "group"] = group
    pairs.to_csv(dest / "selected_pairs.csv", index=False)
    members.to_csv(dest / "neuron_groups.csv", index=False)
    settings = dict(seed=data.get("seed", 3), selection_cutoff=cutoff, available_snapshots=len(steps), selection_snapshots=len(times),
                     eligible_rising_pairs=int(eligible.sum()), retained_pairs=len(pairs), neurons_per_group=15,
                     signed_rise="initial<.5, peak>=.5, gain>=.3; first own half-rise crossing; balanced timing split with original deterministic tie breaks",
                     quality="residual RMS<=.05 and split-half crossing gap<=40 updates; no other filters",
                     neuron_rule="Original MLP timing-bias rule, >=5 incident pairs,15 disjoint neurons per group",
                     smoothing="Physical-time Gaussian sigma20, interval-width weights, reflect boundary; selection uses prefix only",
                     output_masks="Remove classifier columns only; no recurrent-network silencing or retraining",
                     evaluated_after_selection=True, threshold_search=False)
    dump(dest / "selection_settings.json", settings)
    print("GROUP SELECTION", settings, flush=True)
    return pairs, members, settings
