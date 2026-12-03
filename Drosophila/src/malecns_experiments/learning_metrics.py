from __future__ import annotations

from typing import Any

import numpy as np


def normalized_area(steps: np.ndarray, values: np.ndarray) -> float:
    if len(steps) == 1 or steps[-1] == steps[0]:
        return float(values[-1])
    return float(
        np.sum(np.diff(steps) * (values[:-1] + values[1:]) * 0.5)
        / (steps[-1] - steps[0])
    )


def summarize_phase(
    rows: list[dict[str, Any]],
    *,
    batch_size: int,
    threshold: float,
    consecutive: int,
    early_steps: int,
) -> dict[str, Any]:
    if not rows or consecutive < 1 or early_steps < 1:
        raise ValueError("Phase metrics need rows, consecutive >= 1 and early_steps >= 1")
    steps = np.asarray([row["phase_step"] for row in rows], dtype=np.int64)
    if steps[0] != 0 or np.any(np.diff(steps) <= 0):
        raise ValueError("Phase observations must start at zero and strictly increase")
    accuracy = np.asarray([row["eval_accuracy"] for row in rows])
    preference = np.asarray([row["preference_index"] for row in rows])
    reached = accuracy >= threshold
    crossings = np.flatnonzero(reached)
    first = int(steps[crossings[0]]) if len(crossings) else None
    sustained = confirmation = None
    for index in range(len(rows) - consecutive + 1):
        if reached[index:index + consecutive].all():
            sustained = int(steps[index])
            confirmation = int(steps[index + consecutive - 1])
            break
    end = min(early_steps, int(steps[-1]))
    early_mask = steps < end
    early_x = np.append(steps[early_mask], end)
    early_accuracy = np.append(accuracy[early_mask], np.interp(end, steps, accuracy))
    result = {
        "accuracy_aulc": normalized_area(steps, accuracy),
        "preference_aulc": normalized_area(steps, preference),
        "initial_accuracy": float(accuracy[0]),
        "final_accuracy": float(accuracy[-1]),
        "early_accuracy_aulc": normalized_area(early_x, early_accuracy),
        "early_steps": end,
        "early_samples": end * batch_size,
        "steps_to_accuracy_threshold": first,
        "samples_to_accuracy_threshold": None if first is None else first * batch_size,
        "steps_to_sustained_accuracy_threshold": sustained,
        "samples_to_sustained_accuracy_threshold": (
            None if sustained is None else sustained * batch_size
        ),
        "threshold_confirmation_step": confirmation,
        "sustained_threshold_reached": sustained is not None,
        "observed_training_samples": int(steps[-1]) * batch_size,
    }
    for subset in ("reversed", "retained"):
        values = np.asarray([row.get(f"eval_{subset}_accuracy", np.nan) for row in rows])
        result[f"{subset}_odor_accuracy_aulc"] = (
            normalized_area(steps, values) if np.isfinite(values).all() else None
        )
    return result


def evaluation_steps(
    config: dict[str, Any], steps: int, reversal_step: int | None
) -> set[int]:
    points = config.get("eval_points")
    if points is not None:
        points = int(points)
        if steps < 1 or points < 2 or points > steps + 1:
            raise ValueError("eval_points must be between 2 and steps + 1")
        schedule = {
            int(value)
            for value in np.rint(np.linspace(0, steps, points)).astype(int)
        }
        if reversal_step is not None and reversal_step <= steps:
            schedule.add(reversal_step)
        return schedule
    every = int(config.get("eval_every", 50))
    early = int(config.get("early_aulc_steps", min(100, steps)))
    if steps < 1 or every < 1 or early < 1:
        raise ValueError("steps, eval_every and early_aulc_steps must be positive")
    extra = [int(value) for value in config.get("eval_steps", [])]
    after_reversal = [int(value) for value in config.get("reversal_eval_steps", extra)]
    if any(value < 0 for value in extra + after_reversal):
        raise ValueError("Evaluation steps must be nonnegative")
    schedule = {0, 1, steps, min(early, steps), *range(every, steps + 1, every), *extra}
    if reversal_step is not None and reversal_step <= steps:
        schedule.update({reversal_step, reversal_step + early})
        schedule.update(reversal_step + value for value in after_reversal)
    return {value for value in schedule if value <= steps}
