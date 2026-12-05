"""Scientific figures shared by the public, recorded and live dashboard views."""

import json

import altair as alt
import pandas as pd
import streamlit as st

from src.act.assessment import WINDOW_METHODS


EXPERIMENT_METHODS = {
    "E0": "Random Forest",
    "E1": "Random Forest + ACC",
    "E2": "Random Forest + k-NN",
    "E3": "Random Forest + ACC + k-NN",
}
EXPERIMENTS = tuple(EXPERIMENT_METHODS)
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
    data = data.assign(Method=data["Experiment"].map(EXPERIMENT_METHODS))
    x = alt.X("Experiment:N", title="Experiment", sort=list(EXPERIMENTS),
              axis=alt.Axis(labelAngle=0))
    y = alt.Y("Rate:Q", title="Exercise windows flagged (%)",
              scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".0%", tickCount=5))
    tooltip = ["Experiment:N", "Method:N", alt.Tooltip("Rate:Q", title="Alert rate", format=".2%")]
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
    st.altair_chart((bars + labels).properties(
        height=220, width="container", title=heading,
        autosize=alt.AutoSizeParams(type="fit-x", contains="padding"),
    ))


def show_public_analysis(root):
    results = root / "results"
    st.subheader("PhysioNet benchmark · E0–E3 with EDA + PPG")
    st.write("Four experiments test two hypotheses. **H1** uses the accelerometer to check for movement. "
             "**H2** uses seven nearest neighbors (k-NN) to check how closely a window resembles exercise.")
    st.markdown("**Shared replay and live configuration** · E0 and E2 use **EDA**. E1 and E3 use **EDA + ACC**. "
                "The sensors and results below belong to the PhysioNet EDA + PPG benchmark.")
    comparison = pd.read_csv(results / "movement_context.csv").rename(columns={
        "experiment": "Experiment", "exercise_far_mean": "Rate", "f1_stress_mean": "Stress F1",
    }).set_index("Experiment").loc[list(EXPERIMENTS)].reset_index()
    variants = {"E0": "Baseline", "E1": "H1", "E2": "H2", "E3": "H1 + H2"}
    overview = [
        "| Experiment | Method | Benchmark inputs | Exercise false alarms | Stress F1 |",
        "| --- | --- | --- | ---: | ---: |",
    ]
    for experiment, rate, stress_f1 in comparison[["Experiment", "Rate", "Stress F1"]].itertuples(index=False):
        motion = " + ACC" if experiment in {"E1", "E3"} else ""
        overview.append(f"| **{experiment}** · {variants[experiment]} | {EXPERIMENT_METHODS[experiment]} | "
                        f"EDA + PPG{motion} | **{rate:.2%}** | {stress_f1:.4f} |")
    st.markdown("\n".join(overview))
    st.caption("EmotiBit records EDA, PPG and ACC. The public benchmark uses Empatica E4 PPG at 64 Hz. "
               "EmotiBit uses its own 25 Hz optical signal for the pulse trace and bpm estimate. "
               "The personal transfer experiment uses the public EDA-only classifier.")

    alarms, pca = st.columns([1, 1.15], gap="large")
    with alarms:
        st.markdown("#### Fewer false alarms can mean more missed stress")
        show_alarm_chart(comparison, public=True)
        st.caption("False alarm rates average participants with usable exercise windows. "
                   f"Stress F1 uses all {int(comparison['n_folds'].iloc[0])} held-out participants.")
        stress_f1 = comparison.set_index("Experiment")["Stress F1"]
        st.write(f"E3 had the fewest exercise alerts. Its stress-class F1 fell to **{stress_f1['E3']:.4f}** "
                 f"from **{stress_f1['E0']:.4f}** for E0. E1 kept stress F1 closer to the baseline "
                 f"at **{stress_f1['E1']:.4f}**.")

    with pca:
        st.markdown("#### PCA · From 20 standardized features to two axes")
        st.write("**10 EDA + 10 PPG features → PCA → PC1 + PC2**")
        figures = root / "architecture" / "visualizations"
        summary = json.loads((figures / "pca_summary.json").read_text())
        st.markdown(f"**PC1** {summary['pc1_variance_pct']:.2f}% · "
                    f"**PC2** {summary['pc2_variance_pct']:.2f}% · "
                    f"**Total** {summary['cumulative_variance_pct']:.2f}% explained variance")
        st.image(str(figures / "pca_vector_space.png"))
        neighbors = summary["k_neighbors"]
        exercise = round(neighbors * summary["query_exercise_fraction"])
        st.caption(f"Each point represents a 30-second window. The plot shows {summary['sampled_windows']:,} sampled "
                   "windows labelled REST, STRESS or EXERCISE. The star marks an exercise example. "
                   f"{exercise} of its {neighbors} nearest neighbors were exercise windows.")
        st.write("PCA shows where the groups overlap. Random Forest predicts stress. "
                 "H2 finds neighbors using all 20 standardized features.")

    with st.expander("Detailed public benchmarks"):
        st.markdown("#### E0–E3 · Context comparison")
        st.dataframe(comparison[[
            "Experiment", "macro_f1_mean", "macro_f1_std", "balanced_acc_mean",
        ]].rename(columns={
            "macro_f1_mean": "Macro-F1", "macro_f1_std": "Macro-F1 SD",
            "balanced_acc_mean": "Balanced accuracy",
        }).round(3), hide_index=True)
        st.markdown("#### Model × sensor")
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
        ).properties(height=240, width="container", title="Rest–stress classification by sensor set",
                     autosize=alt.AutoSizeParams(type="fit-x", contains="padding")))
        st.caption("PhysioNet. Means across three seeds with participant-wise held-out validation. "
                   "This model × sensor benchmark is separate from the E0–E3 context benchmark.")
        st.dataframe(grouped.round(3), hide_index=True)


def show_transfer_comparison(results, personal):
    public = pd.read_csv(results / "physionet_factorial.csv")
    public_eda = public.loc[(public["model"] == "RandomForest") & (public["sensor_config"] == "EDA")]
    macro_f1 = public_eda["macro_f1_subject_mean"].mean()
    balanced_acc = public_eda["balanced_acc"].mean()
    st.markdown("#### E0 transfer · Random Forest with EDA in both datasets")
    st.markdown(
        "| Evaluation | Macro-F1 | Balanced accuracy |\n"
        "| --- | ---: | ---: |\n"
        f"| PhysioNet · held-out participants | {macro_f1:.3f} | {balanced_acc:.3f} |\n"
        f"| EmotiBit · this marked session | {personal['Macro-F1']:.3f} | {personal['Balanced accuracy']:.3f} |"
    )
    st.caption("The public row averages three seeds. The personal row uses one recording with both rest "
               "and stress-task labels. Both rows use the EDA-only Random Forest configuration.")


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
