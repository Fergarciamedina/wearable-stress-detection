"""Fit local H1 and H2 deployment artifacts from the public dataset."""

from pathlib import Path
import pickle
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import yaml

from src.config import default_config
from src.features.feature_extractor import FeatureExtractor
from src.m03_movement_gate.movement_context import MovementContextualizer
from src.m04_similarity_retrieval.knn_retrieval import PhysiologicalKNN
from src.m04_similarity_retrieval.similarity_context import SimilarityContextualizer
from src.preprocessing.segmentation import WindowSegmenter
from src.preprocessing.signal_loader import SignalLoader


def main():
    with (Path(__file__).parent / "configs/context.yaml").open() as stream:
        settings = yaml.safe_load(stream)
    loader = SignalLoader(str(default_config.raw_data_dir))
    segmenter = WindowSegmenter(settings["window"]["length_seconds"], settings["window"]["stride_seconds"])
    public_sensor_set = settings["sensor_set"]
    sensor_sets = tuple(dict.fromkeys((public_sensor_set, "EDA")))
    features = FeatureExtractor()
    physiology = {sensor_set: [] for sensor_set in sensor_sets}
    exercise = {sensor_set: [] for sensor_set in sensor_sets}
    labels, acceleration = [], []
    participants = 0
    for group in ("S", "f"):
        for number in range(1, 19):
            subject = f"{group}{number:02d}"
            session = loader.load_subject_stress_session(subject)
            if not session or not session["bvp_valid"]:
                continue
            participants += 1
            for window in segmenter.segment_stress_session(session):
                if window["bvp_valid"]:
                    for sensor_set in sensor_sets:
                        physiology[sensor_set].append(features.extract_features_for_sensor_config(window, sensor_set))
                    labels.append(window["label"])
            for condition in ("AEROBIC", "ANAEROBIC"):
                session = loader.load_subject_exercise_session(subject, condition)
                if not session:
                    continue
                for window in segmenter.segment_exercise_session(session):
                    if window["bvp_valid"]:
                        for sensor_set in sensor_sets:
                            exercise[sensor_set].append(features.extract_features_for_sensor_config(window, sensor_set))
                    if window["acc_valid"]:
                        acceleration.append(window["acc_window"])
    if not all(physiology.values()) or not all(exercise.values()) or not acceleration or len(set(labels)) != 2:
        raise SystemExit("Could not fit the dashboard context from the local PhysioNet dataset.")
    movement = MovementContextualizer(
        percentile=settings["movement_gate"]["calibration_percentile"],
        fs=settings["movement_gate"]["sample_rate_hz"],
    ).fit_threshold(acceleration)
    default_config.checkpoints_dir.mkdir(parents=True, exist_ok=True)
    for sensor_set in sensor_sets:
        neighbors = PhysiologicalKNN(k=settings["similarity"]["neighbors"])
        neighbors.fit(np.asarray(physiology[sensor_set]), np.asarray(labels), np.asarray(exercise[sensor_set]))
        similarity = SimilarityContextualizer(
            neighbors,
            ex_threshold=settings["similarity"]["exercise_fraction_threshold"],
            stress_threshold=settings["similarity"]["stress_fraction_threshold"],
        )
        suffix = "" if sensor_set == public_sensor_set else f"_{sensor_set}"
        output = default_config.checkpoints_dir / f"deploy_dashboard_context{suffix}.pkl"
        with output.open("wb") as stream:
            pickle.dump({"movement": movement, "similarity": similarity, "sensor_set": sensor_set}, stream)
        print(f"Fit {sensor_set} dashboard context on {participants} public participants "
              f"({len(labels)} rest/stress and {len(exercise[sensor_set])} exercise windows). Wrote {output.name}.")


if __name__ == "__main__":
    main()
