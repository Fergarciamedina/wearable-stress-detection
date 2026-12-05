"""Scientific figures shared by the public, recorded and live dashboard views."""

import json

import altair as alt
import pandas as pd
import streamlit as st

from src.act.assessment import WINDOW_METHODS


EXPERIMENTS = ("E0", "E1", "E2", "E3")
EXPERIMENT_COLORS = ("#526779", "#136f63", "#a35b27", "#68489b")
LIVE_LABELS = {"base_label": "E0", "h1_label": "E1", "h2_label": "E2", "fusion_label": "E3"}


def exercise_alarms(windows, labels):
    available = [column for column in labels if column in windows and windows[column].notna().any()]
    if not available or "phase" not in windows:
        return pd.DataFrame()
    exercise = windows.loc[windows["phase"] == "EXERCISE", available].dropna()
    if exercise.empty:
        return pd.DataFrame()
    n_windows = len(exercise)
    return pd.DataFrame([
        {"Experiment": labels[column], "Rate": exercise[column].sum() / n_windows,
         "Window count": f"{int(exercise[column].sum())}/{n_windows}"}
        for column in available
    ])


def show_alarm_chart(data, *, public=False):
    heading = "Exercise false alarm rate" if public else "Stress alerts during marked exercise"
    x = alt.X("Experiment:N", title="Experiment", sort=list(EXPERIMENTS),
              axis=alt.Axis(labelAngle=0))
    y = alt.Y("Rate:Q", title="Exercise windows flagged as stress (%)",
              scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".0%"))
    tooltip = [alt.Tooltip("Experiment:N"), alt.Tooltip("Rate:Q", title="Alert rate", format=".2%")]
    if "Window count" in data:
        tooltip.append(alt.Tooltip("Window count:N", title="Alerts / valid windows"))
    base = alt.Chart(data).encode(x=x, y=y)
    bars = base.mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        color=alt.Color("Experiment:N", legend=None,
                        scale=alt.Scale(domain=list(EXPERIMENTS), range=list(EXPERIMENT_COLORS))),
        tooltip=tooltip,
    )
    labels = base.mark_text(dy=-8, fontWeight="bold").encode(
        text=alt.Text("Rate:Q", format=".2%") if public else alt.Text("Window count:N")
    )
    st.altair_chart((bars + labels).properties(height=220, width="container", title=heading))


def show_public_analysis(root):
    results = root / "results"
    st.subheader("COEN 6322 · Research analysis")
    st.write("Can wrist signals detect possible stress while limiting alerts during exercise?")
    st.caption("H1 tests an accelerometer-based movement check. H2 tests similarity to public "
               "physiological windows using seven nearest neighbors. E0–E3 compare these two checks.")

    alarms, factorial, pca = st.tabs(["False alarms and E0–E3", "Model × sensor", "PCA"])

    with alarms:
        comparison = pd.read_csv(results / "movement_context.csv").rename(columns={
            "experiment": "Experiment", "exercise_far_mean": "Rate", "macro_f1_mean": "Macro-F1",
            "macro_f1_std": "Macro-F1 SD", "f1_stress_mean": "Stress F1",
        })
        show_alarm_chart(comparison, public=True)
        st.caption(f"PhysioNet. Mean across {int(comparison['n_folds'].iloc[0])} held-out folds in the EDA + PPG context experiment. "
                   "The denominator is windows from the exercise-session files.")

        sensors = pd.DataFrame([
            ("E0", "Random Forest", "EDA + PPG", "EDA"),
            ("E1", "RF + H1 movement check", "EDA + PPG + ACC", "EDA + ACC"),
            ("E2", "RF + H2 similarity check (k-NN)", "EDA + PPG", "EDA"),
            ("E3", "RF + H1 + H2", "EDA + PPG + ACC", "EDA + ACC"),
        ], columns=["Experiment", "Method", "PhysioNet sensors", "EmotiBit sensors"])
        overview = sensors.merge(comparison[["Experiment", "Macro-F1", "Macro-F1 SD", "Stress F1"]],
                                 on="Experiment", validate="one_to_one")
        st.dataframe(overview.round(3), hide_index=True)
        st.caption("EDA = skin conductance. PPG = optical pulse. ACC = accelerometer. "
                   "The metrics in this table are from the public benchmark.")
        stress_f1 = comparison.set_index("Experiment")["Stress F1"]
        st.write(f"E3 lowered the exercise alert rate. Its stress-class F1 was **{stress_f1['E3']:.3f}**, "
                 f"compared with **{stress_f1['E1']:.3f}** for E1.")

    with factorial:
        data = pd.read_csv(results / "physionet_factorial.csv")
        grouped = data.groupby(["model", "sensor_config"], as_index=False)[
            ["macro_f1_subject_mean", "balanced_acc", "exercise_far"]
        ].mean().rename(columns={"model": "Model", "sensor_config": "Sensors",
                                "macro_f1_subject_mean": "Macro-F1", "balanced_acc": "Balanced accuracy",
                                "exercise_far": "Exercise alert rate"})
        st.altair_chart(alt.Chart(grouped).mark_line(point=True).encode(
            x=alt.X("Sensors:N", title="Input sensor set", sort=["EDA", "PPG", "EDA+PPG"],
                    axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Macro-F1:Q", title="Mean participant Macro-F1 (0–1)", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("Model:N"),
            tooltip=["Model:N", "Sensors:N", alt.Tooltip("Macro-F1:Q", format=".3f")],
        ).properties(height=240, width="container", title="Rest–stress classification by sensor set"))
        st.caption("PhysioNet. Means across three seeds with participant-wise held-out validation. "
                   "This model × sensor benchmark is separate from the E0–E3 context benchmark.")
        st.dataframe(grouped.round(3), hide_index=True)

    with pca:
        figures = root / "architecture" / "visualizations"
        summary = json.loads((figures / "pca_summary.json").read_text())
        st.image(str(figures / "pca_vector_space.png"))
        st.caption(f"Each point is a 30-second window. The plot uses {summary['sampled_windows']:,} "
                   f"sampled windows from {summary['total_windows_extracted']:,} public windows. "
                   f"The axes are PC1 and PC2 scores and together explain "
                   f"{summary['cumulative_variance_pct']:.2f}% of the variation in the sample.")
        st.write("Colours show the protocol labels REST, STRESS and EXERCISE. "
                 "PCA visualizes their overlap. H2 retrieves neighbors in the standardized "
                 "feature space used by its model.")
        st.caption(f"The star marks an illustrative exercise query. "
                   f"{round(summary['k_neighbors'] * summary['query_exercise_fraction'])} "
                   f"of its {summary['k_neighbors']} retrieved neighbors are exercise windows.")


def show_live_exercise(capture):
    if not any(phase == "EXERCISE" for _, phase in capture.events):
        return
    with st.expander("Live research · exercise alerts", expanded=True):
        predictions = capture.path.with_name(f"{capture.path.stem}_predictions.csv")
        try:
            windows = pd.read_csv(predictions)
        except (OSError, ValueError):
            st.info("Collecting the first complete exercise window.")
            return
        counts = exercise_alarms(windows, LIVE_LABELS)
        if counts.empty:
            st.info("Waiting for a complete exercise window with usable signals.")
            return
        show_alarm_chart(counts)
        st.caption("This session so far. Counts use complete windows inside the marked exercise phase "
                   "with a result from each available method.")
