"""Shared Sense, Think and Act decisions for recorded and live windows."""

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt, welch

from src.act.signals import (
    converted_signal, model_features, model_score, uniform_signal, window_at,
)
from src.evaluation.metrics import compute_binary_metrics, compute_exercise_far


STRIDE_SECONDS = 15
STATE_ACTIONS = {
    "Uncertain": "Wait for a usable window. If this persists, check sensor contact and keep the wrist steady briefly.",
    "No stress signal": "Continue your activity. No stress prompt is needed for this window.",
    "Possible mental stress": "If you are seated and feel tense, consider a short pause to breathe slowly.",
    "Possible physical exertion": "Pause the stress alert while you are moving. Check again after you slow down.",
}


@dataclass
class Assessment:
    state: str
    reason: str
    score: float | None = None
    movement: bool | None = None
    exercise_neighbors: float | None = None
    h1: int | None = None
    h2: int | None = None
    fusion: int | None = None

    @property
    def binary(self):
        return None if self.score is None else int(self.score >= 0.5)

    @property
    def action(self):
        if self.state == "Uncertain" and self.score is not None:
            return "Hold the stress alert and check the activity context or wait for the next window."
        return STATE_ACTIONS[self.state]


def assess(checkpoint, context, channels, rates, end, *, personal):
    if checkpoint is None:
        return Assessment("Uncertain", "The Random Forest checkpoint is unavailable.")
    try:
        features = model_features(channels, rates, end, checkpoint["sensor_config"])
        score = model_score(checkpoint, features)
    except ValueError as error:
        message = str(error).replace("EA ", "Skin conductance ").replace("PG ", "Optical pulse ")
        return Assessment("Uncertain", message)

    result = Assessment("Uncertain", "", score=score)
    if context:
        try:
            movement = context["movement"]
            axes = [
                converted_signal(uniform_signal(channels, tag, end, rates.get(tag, 0)),
                                 rates[tag], movement.fs) * 64.0
                for tag in ("AX", "AY", "AZ")
            ]
        except ValueError:
            pass
        else:
            result.movement = movement.is_high_movement(np.column_stack(axes))
            result.h1 = int(result.binary and not result.movement)

        if not personal and checkpoint["sensor_config"] == context["sensor_set"]:
            similarity = context["similarity"]
            result.exercise_neighbors = similarity.knn.query_vote(features)["exercise_frac"]
            result.h2 = int(result.binary and result.exercise_neighbors < similarity.ex_threshold)
            if result.h1 is not None:
                result.fusion = int(result.h1 and result.h2)

    if result.movement:
        result.state = "Possible physical exertion"
        result.reason = (
            "Wrist movement crossed the H1 threshold. Physical activity could explain the stress signal."
            if result.binary else "Wrist movement crossed the H1 threshold. The base model did not flag stress."
        )
    elif result.binary and result.h2 == 0:
        result.reason = "The model flagged stress and the proportion of exercise neighbors crossed the H2 threshold."
    elif result.binary and result.movement is None:
        result.reason = "The model flagged stress. Movement context is unavailable for this window."
    elif result.binary:
        result.state = "Possible mental stress"
        result.reason = "The model flagged stress and wrist movement stayed below the H1 threshold."
    else:
        result.state = "No stress signal"
        result.reason = "The model score stayed below the stress decision threshold."
    return result


def sense_summary(channels, rates, end):
    """Estimate pulse only when the optical signal has regular, consistent peaks."""
    eda = next(
        (float(np.median(values)) for _, _, values in window_at(channels, end, ("EA",), 10)
         if len(values) and np.all(np.isfinite(values)) and np.median(values) > 0.01),
        None,
    )
    for tag in ("PG", "PI", "PR"):
        rate = rates.get(tag, 0)
        if rate <= 8:
            continue
        try:
            values = uniform_signal(channels, tag, end, rate, duration=12)
        except ValueError:
            continue
        filtered = sosfiltfilt(butter(2, [.6, 4], fs=rate, btype="bandpass", output="sos"), values)
        amplitude = np.std(filtered)
        if amplitude < 1e-6:
            continue
        frequencies, power = welch(filtered, fs=rate, nperseg=min(len(filtered), round(8 * rate)))
        band = (frequencies >= .67) & (frequencies <= 3)
        dominant = frequencies[band][np.argmax(power[band])]
        if power[(np.abs(frequencies - dominant) <= .2) & band].sum() < .35 * power[band].sum():
            continue
        peaks, _ = find_peaks(filtered, distance=max(1, round(.33 * rate)), prominence=.75 * amplitude)
        gaps = np.diff(peaks) / rate
        good = gaps[(gaps >= 1 / 3) & (gaps <= 1.5)]
        if len(good) >= 5 and len(good) >= .8 * len(gaps):
            median = np.median(good)
            stable = np.mean(np.abs(good - median) <= .22 * median) >= .75
            if stable and abs(1 / median - dominant) <= .25 * dominant:
                return eda, round(60 / median)
    return eda, None


def evaluate_personal(checkpoint, context, channels, rates, events, duration):
    """Score only windows that fall entirely inside a marked phase."""
    rows = []
    for index, (start, phase) in enumerate(events):
        if phase not in {"REST", "STRESS_TASK", "EXERCISE", "RECOVERY"}:
            continue
        stop = min(duration, events[index + 1][0]) if index + 1 < len(events) else duration
        for end in np.arange(max(0, start) + 30, stop + 1e-7, STRIDE_SECONDS):
            result = assess(checkpoint, context, channels, rates, end, personal=True)
            rows.append({"end_s": round(end, 3), "phase": phase, "score": result.score,
                         "baseline": result.binary, "H1": result.h1, "state": result.state})
    return rows


def session_metrics(rows):
    """Publish class metrics only when both protocol labels are represented."""
    summary = []
    paired = [row for row in rows if row["baseline"] is not None and row["H1"] is not None]
    methods = ("baseline", "H1") if paired else ("baseline",)
    eligible = paired or rows
    for method in methods:
        core = [r for r in eligible if r["phase"] in {"REST", "STRESS_TASK"} and r[method] is not None]
        exercise = [r[method] for r in eligible if r["phase"] == "EXERCISE" and r[method] is not None]
        labels = [int(r["phase"] == "STRESS_TASK") for r in core]
        metrics = (compute_binary_metrics(labels, [r[method] for r in core]) if len(set(labels)) == 2 else {})
        summary.append({
            "Method": method, "Scored rest/task windows": len(core),
            "Macro-F1": metrics.get("macro_f1"), "Balanced accuracy": metrics.get("balanced_acc"),
            "TN": metrics.get("tn"), "FP": metrics.get("fp"), "FN": metrics.get("fn"), "TP": metrics.get("tp"),
            "Exercise windows": len(exercise),
            "Exercise false alarm rate": compute_exercise_far(np.asarray(exercise))["exercise_far"] if exercise else None,
        })
    return summary
