"""Streamlit application for PhysioNet replay, EmotiBit CSV, and live EmotiBit."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

# Streamlit executes this file as a script.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import streamlit as st
import altair as alt

from src.act.assessment import (
    Assessment, WINDOW_METHODS, assess, device_face_angle, evaluate_personal, sense_summary, session_metrics,
)
from src.act.collection_protocols import PROTOCOLS, QUICK_TEST, STROOP, STROOP_CARDS, SUBTRACTION
from src.act.emotibit import LiveReceiver, PHASES, STOCK_RATES, open_csv_files, read_events
from src.act.local_feedback import compare_feedback
from src.act.research_view import (
    EXPERIMENT_METHODS, exercise_alarms, show_alarm_chart, show_live_exercise, show_public_analysis,
    show_transfer_comparison,
)
from src.act.live_transport import AUTO, DIRECT, USB, WIFI, usb_ports
from src.act.signals import PPG_TAGS, WINDOW_SECONDS, load_checkpoint, physionet_channels, window_at
from src.config import default_config
from src.preprocessing.signal_loader import SignalLoader


st.set_page_config(page_title="Wearable Stress Lab", layout="wide")
st.title("Wearable Stress Detection")
st.caption("See what your wrist signals suggest and how movement changes the response.")
views = ("PhysioNet", "EmotiBit CSV", "EmotiBit Live")
default_view = {"csv": "EmotiBit CSV", "live": "EmotiBit Live"}.get(st.query_params.get("view"), views[0])
st.session_state.setdefault("signal_source", default_view)
mode = st.sidebar.radio("Signal source", views, key="signal_source")
rail = st.sidebar.empty()
GUIDED_PAIR = "Two guided tests"
TRANSFER_INPUTS = "EDA"
PUBLIC_RESEARCH = default_config.code_dir / "research/05_comparison"


def show_device_orientation(channels, rates, end):
    face_sign = st.session_state.get("orientation_face_sign")
    angle = device_face_angle(channels, rates, end, face_sign or 1)
    face = "LED side" if face_sign is not None else "+Z face"

    if angle is None:
        st.caption("Hold the sensor still for two seconds to read its orientation.")
    else:
        if angle <= 25:
            pose = "Facing up"
        elif angle >= 155:
            pose = "Facing down"
        elif 65 <= angle <= 115:
            pose = "Sideways"
        else:
            pose = "Tilted up" if angle < 90 else "Tilted down"

        st.markdown(f"**{pose}** · {face}")
        st.markdown(f"""
<div role="img" aria-label="{face} is {angle} degrees from vertical up. The teal edge marks that face."
     style="position:relative; height:152px; border:1px solid #8b97a855; border-radius:10px;">
  <span style="position:absolute; top:8px; left:12px; font-size:.8rem;">↑ Up</span>
  <span style="position:absolute; bottom:8px; left:12px; font-size:.8rem;">↓ Floor</span>
  <div style="position:absolute; left:56%; top:50%; width:96px; height:22px;
              transform:translate(-50%,-50%) rotate({angle}deg);
              background:#253547; border:1px solid #61748a; border-top:5px solid #36c9b7;
              border-radius:5px; box-shadow:0 2px 4px #0003;">
    <span aria-hidden="true" style="position:absolute; left:40px; top:-29px;
          color:#148579; font-size:19px; font-weight:bold;">↑</span>
    <span aria-hidden="true" style="position:absolute; right:8px; top:4px;
          width:5px; height:5px; border-radius:50%; background:#d5fff9;"></span>
  </div>
</div>
""", unsafe_allow_html=True)
        st.caption(f"Side view relative to gravity · {angle}° from up. The teal edge marks the {face}.")

    if mode == "EmotiBit Live":
        label = "Set LED side reference" if face_sign is None else "Recalibrate LED side"
        with st.popover(label):
            st.write("Place the EmotiBit flat on a table with its status lights facing up. "
                     "Keep it still for two seconds.")
            ready = angle is not None and min(angle, 180 - angle) <= 20
            if st.button("Set this side as up", disabled=not ready):
                st.session_state.orientation_face_sign = (face_sign or 1) * (1 if angle < 90 else -1)
                st.rerun()
    elif face_sign is None:
        st.caption("Use the LED reference in EmotiBit Live to identify the physical face.")


def plot_signals(channels, rates, end, duration):
    ppg = next((tag for tag, _, values in window_at(channels, end, PPG_TAGS, duration) if len(values)), None)
    ppg_title = "PPG · Blood volume pulse" if mode == "PhysioNet" else "PPG · Optical pulse"
    panes = st.columns(3)
    groups = (
        ("EDA · skin conductance", ("EA",), "Skin conductance (µS)"),
        (ppg_title + (f" ({ppg})" if ppg and mode != "PhysioNet" else ""), (ppg,) if ppg else (),
         "BVP amplitude (a.u.)" if mode == "PhysioNet" else "Optical pulse (sensor counts)"),
        ("ACC · accelerometer", ("AX", "AY", "AZ"), "Acceleration (g)"),
    )
    for pane, (title, tags, axis_label) in zip(panes, groups):
        with pane:
            st.subheader(title)
            if tags == ("AX", "AY", "AZ") and mode != "PhysioNet":
                show_device_orientation(channels, rates, end)
            series = {
                tag: pd.Series(values, index=times)
                for tag, times, values in window_at(channels, end, tags, duration)
                if len(values)
            }
            if series:
                frame = pd.DataFrame(series)
                frame.index.name = "Time (s)"
                trace = frame.reset_index().melt("Time (s)", var_name="Channel", value_name="Signal")
                st.altair_chart(alt.Chart(trace).mark_line().encode(
                    x=alt.X("Time (s):Q", title="Session time (s)", scale=alt.Scale(zero=False)),
                    y=alt.Y("Signal:Q", title=axis_label, scale=alt.Scale(zero=False)),
                    color=alt.Color("Channel:N", legend=alt.Legend(title="ACC axis") if len(tags) > 1 else None),
                    tooltip=[alt.Tooltip("Time (s):Q", format=".2f"), "Channel:N",
                             alt.Tooltip("Signal:Q", title=axis_label, format=".3f")],
                ).properties(height=205, width="container",
                             autosize=alt.AutoSizeParams(type="fit-x", contains="padding")))
                st.caption(" · ".join(f"{tag}: {len(values):,} samples" for tag, values in series.items()))
            else:
                st.caption("No samples in this interval.")


@st.cache_resource(show_spinner=False)
def load_model(path, modified_ns):
    return load_checkpoint(path)


def models_for(sensor):
    root = default_config.checkpoints_dir
    base = root / f"deploy_RF_{sensor}.pkl"
    context = root / "deploy_dashboard_context.pkl"
    compatible = root / f"deploy_dashboard_context_{sensor}.pkl"
    if compatible.is_file():
        context = compatible
    try:
        return (load_model(base, base.stat().st_mtime_ns) if base.is_file() else None,
                load_model(context, context.stat().st_mtime_ns) if context.is_file() else None)
    except (OSError, ImportError, AttributeError, TypeError, ValueError) as error:
        st.warning(f"Could not open the local models: {error}")
        return None, None


def model_comparison(result, checkpoint, context, sensor_set, personal, waiting=None):
    base_signals = {"EDA": "EDA", "PPG": "PPG", "EDA+PPG": "EDA + PPG"}
    base = base_signals[sensor_set]
    matches = context and context["sensor_set"] == sensor_set and context.get("similarity") is not None
    reference_missing = "The matching public similarity reference is missing."
    if matches:
        reference_missing = "Waiting for a usable base-model window."
    elif context and not personal and context["sensor_set"] != sensor_set:
        reference_missing = f"Select {base_signals[context['sensor_set']]} to use the available similarity reference."

    base_detail = "Random Forest score before movement or similarity checks."
    if result.binary is None:
        base_detail = "Random Forest model file is missing." if checkpoint is None else result.reason
    h1_detail = {
        True: "Wrist movement crossed the threshold. H1 holds the stress prompt.",
        False: "Wrist movement stayed below the threshold.",
    }.get(result.movement, "A usable base-model and accelerometer window are required." if context
          else "Movement reference file is missing.")
    h2_detail = (f"{result.exercise_neighbors:.0%} of the 7 nearest public windows were from exercise sessions."
                 if result.exercise_neighbors is not None else reference_missing)
    fusion_detail = "Applies the ACC movement check and the k-NN similarity check."
    if result.h2 is None:
        fusion_detail = reference_missing
    elif result.h1 is None:
        fusion_detail = "Waiting for a usable accelerometer window."

    rows = (
        ("E0", base, result.binary, base_detail),
        ("E1", f"{base} + ACC", result.h1, h1_detail),
        ("E2", base, result.h2, h2_detail),
        ("E3", f"{base} + ACC", result.fusion, fusion_detail),
    )
    return pd.DataFrame([
        {"Experiment": experiment, "Method": EXPERIMENT_METHODS[experiment], "Model inputs": signals,
         "Result": {0: "Non-stress", 1: "Stress"}.get(value, "Waiting" if waiting else "Unavailable"),
         "What it means": waiting or detail}
        for experiment, signals, value, detail in rows
    ])


def show_assessment(rail, channels, rates, end, sensor_set, *, personal, waiting=None, activity=None):
    checkpoint, context = models_for(sensor_set) if waiting is None else (None, None)
    if waiting is None:
        eda, pulse = sense_summary(channels, rates, end)
        result = assess(checkpoint, context, channels, rates, end)
    else:
        eda = pulse = None
        result = Assessment("Uncertain", waiting)

    with rail.container(), st.container(key="sta-sidebar"):
        with st.container(border=True):
            st.subheader("Sense · Measure")
            has_ppg = any(len(values) for _, _, values in window_at(channels, end, PPG_TAGS))
            if pulse is not None:
                pulse_label = f"{pulse} bpm"
            elif has_ppg:
                pulse_label = "Samples present · no reliable bpm"
            else:
                pulse_label = "Waiting for samples" if waiting else "No samples in this window"
            eda_label = f"{eda:.2f} µS" if eda is not None else "—"
            motion = {True: "High", False: "Low"}.get(result.movement, "—")
            st.markdown(f"**PPG · Optical pulse** · {pulse_label}  \n"
                        f"**EDA · Skin conductance** · {eda_label}  \n**ACC · Movement** · {motion}")
        with st.container(border=True):
            st.subheader("Think · Estimate")
            st.caption(f"E0 model input · {sensor_set.replace('+', ' + ')}")
            state_display = {
                "No stress signal": st.success, "Possible mental stress": st.warning,
                "Possible physical exertion": st.info, "Uncertain": st.info,
            }[result.state]
            state_display(result.state)
            if result.score is not None:
                st.markdown(f"**E0 stress score** · {result.score:.0%}")
            st.caption(result.reason)
            if activity and activity != "END":
                st.caption(f"Recorded activity · {activity}")
        with st.container(border=True):
            st.subheader("Act · Respond")
            st.write(result.action)
            st.caption("E1 guides feedback. E2 and E3 are research comparisons.")

    with st.expander("E0–E3 · Model comparison and signal quality", expanded=waiting is None):
        if waiting is None:
            st.caption(f"30-second window ending at {end:.1f} s")
        st.caption("H1 uses ACC to check movement. H2 uses k-NN to compare the signal with seven public examples.")
        st.dataframe(model_comparison(result, checkpoint, context, sensor_set, personal, waiting), hide_index=True)
        if personal:
            st.caption("EmotiBit records EDA, PPG and ACC. PPG provides the pulse trace and bpm estimate. "
                       "Stress inference transfers the public EDA-only classifier, with ACC in E1 and E3.")
        else:
            st.caption(f"Selected Random Forest inputs for replay: {sensor_set.replace('+', ' + ')}. "
                       "The held-out benchmark above provides independent evaluation.")

    if waiting is None:
        with st.expander("Signal traces · EDA, PPG and ACC", expanded=True):
            plot_signals(channels, rates, end, WINDOW_SECONDS)
        with st.expander("ACT research · Compare feedback"):
            st.caption("Compare the displayed rule with a local model using the state and movement labels. This is separate from the live guidance.")
            if st.button("Compare with the on-device model", disabled=sys.platform != "darwin"):
                try:
                    st.session_state.act_comparison = (mode, compare_feedback(result))
                except (OSError, ValueError, subprocess.TimeoutExpired) as error:
                    st.error(str(error))
            comparison = st.session_state.get("act_comparison")
            if comparison and comparison[0] == mode:
                report = comparison[1]
                st.caption(f"Compared assessment · {report['assessment']}")
                left, right = st.columns(2)
                left.markdown("**Rules**")
                left.text(report["rules"])
                right.markdown("**On-device model**")
                right.text(report["local_model"])
                right.caption(f"{report['latency_ms']:,} ms including the local process")
                with st.popover("Rate this comparison"):
                    st.caption("Score each criterion from 1 (poor) to 5 (strong). Leave unreviewed criteria blank.")
                    rubric = {}
                    for criterion in ("Consistency with evidence", "Usefulness", "Handles uncertainty",
                                      "Avoids invented facts", "Avoids medical claims"):
                        first, second = st.columns(2)
                        key = f"{report['recorded_utc']}-{criterion}"
                        rubric[criterion] = {
                            "rules": first.selectbox(f"Rules · {criterion}", (None, 1, 2, 3, 4, 5),
                                                     key=f"rules-{key}"),
                            "local_model": second.selectbox(f"Local model · {criterion}", (None, 1, 2, 3, 4, 5),
                                                             key=f"model-{key}"),
                        }
                st.download_button("Download ACT comparison", json.dumps({**report, "rubric": rubric}, indent=2),
                                   file_name="act-comparison.json", mime="application/json")
    return result, checkpoint, context


def replay_end(channels):
    last = max(float(times[-1]) for times, _ in channels.values())
    if last <= WINDOW_SECONDS:
        st.caption("Showing the full recording. A prediction needs 30 seconds of continuous signal.")
        return last + 1e-7
    return st.slider("Window ending at (seconds)", float(WINDOW_SECONDS), last, float(WINDOW_SECONDS),
                     step=1.0, key=f"timeline-{mode}")


@st.cache_data(show_spinner=False)
def load_public(root, subject, activity):
    loader = SignalLoader(str(root))
    if activity == "STRESS":
        return loader.load_subject_stress_session(subject)
    return loader.load_subject_exercise_session(subject, activity)


def public_mode(rail):
    show_public_analysis(PUBLIC_RESEARCH)
    st.header("PhysioNet replay")
    wearable = default_config.raw_data_dir / "Wearable_Dataset"
    if not wearable.is_dir():
        show_assessment(rail, {}, {}, 0, TRANSFER_INPUTS, personal=False,
                        waiting="Install the public dataset to replay a session.")
        return
    st.subheader("Recorded signal replay")
    activity = st.sidebar.selectbox("Session type", ("STRESS", "AEROBIC", "ANAEROBIC"))
    folder = wearable / activity
    subjects = sorted({path.parent.name.split("_")[0] for path in folder.glob("*/EDA.csv")}
                      - ({"S02"} if activity == "STRESS" else set()))
    if not subjects:
        st.info("No local recordings found for this session type.")
        return
    subject = st.sidebar.selectbox("Participant", subjects)
    session = load_public(default_config.raw_data_dir, subject, activity)
    if not session:
        st.warning("This participant has no usable recording for the selected session.")
        return
    channels = physionet_channels(session)
    end = replay_end(channels)
    if activity == "STRESS":
        phase = next((interval["phase"] for interval in session["labeled_intervals"]
                      if interval["start_s"] <= end - WINDOW_SECONDS and end <= interval["end_s"]), None)
    else:
        phase = f"{activity.title()} exercise"
    sensor_sets = (TRANSFER_INPUTS, "EDA+PPG", "PPG") if "PG" in channels else (TRANSFER_INPUTS,)
    sensor_set = st.sidebar.selectbox(
        "Replay model inputs", sensor_sets, format_func=lambda value: value.replace("+", " + "),
        help="EDA matches EmotiBit CSV and Live. Choose a PPG input to explore the public recordings.",
    )
    rates = {"EA": session["eda_fs"], "PG": session["bvp_fs"], **dict.fromkeys(("AX", "AY", "AZ"), session["acc_fs"])}
    show_assessment(rail, channels, rates, end, sensor_set, personal=False, activity=phase)


def recording_id(file):
    return (file, file.stat().st_mtime_ns) if isinstance(file, Path) else file.file_id


def recording_bytes(file):
    return file.read_bytes() if isinstance(file, Path) else file.getvalue()


def read_recordings(files, rates):
    key = tuple(recording_id(file) for file in files), tuple(rates.items())
    previous = st.session_state.get("personal_signals")
    if previous is None or previous[0] != key:
        decoded = open_csv_files([recording_bytes(file) for file in files], rates)
        st.session_state.personal_signals = (key, decoded)
    return st.session_state.personal_signals[1]


def matching_events(recording):
    return recording.with_name(f"{recording.stem}_events.csv")


def recording_label(path):
    if path is None:
        return "Choose a test or upload a CSV"
    try:
        prefix, stamp, _ = path.stem.rsplit("-", 2)
        timestamp = datetime.strptime(stamp, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc).astimezone()
    except ValueError:
        return path.name
    label = {
        "subtraction": "Counting test", "exercise": "Movement test",
        "quick": "5-minute demo", "stroop": "Colour test",
    }.get(prefix.rsplit("-", 1)[-1], "EmotiBit recording")
    return f"{label} · {timestamp:%b %d, %H:%M}"


def open_saved_tests():
    st.session_state.signal_source = "EmotiBit CSV"
    st.query_params["view"] = "csv"


def show_session_results(rows):
    frame = pd.DataFrame(rows)
    metrics = pd.DataFrame(session_metrics(rows))
    if metrics.empty or not (metrics["Scored rest/task windows"] + metrics["Exercise windows"]).any():
        st.info("There are no comparable rest, task or exercise windows with usable signals.")
    else:
        st.dataframe(metrics, hide_index=True)
        e0 = metrics.loc[metrics["Method"].eq("E0")].dropna(subset=["Macro-F1", "Balanced accuracy"])
        if not e0.empty:
            show_transfer_comparison(PUBLIC_RESEARCH / "results", e0.iloc[0])
    alarms = exercise_alarms(frame, WINDOW_METHODS)
    if not alarms.empty:
        show_alarm_chart(alarms)
        st.caption("Personal recording. Each count uses the same eligible windows inside its marked exercise phase.")
    window_counts = frame.groupby("phase", sort=False).agg(
        complete=("end_s", "size"), scored=("score", "count")
    )
    window_counts["Excluded by E0 quality checks"] = window_counts["complete"] - window_counts["scored"]
    st.dataframe(window_counts.reset_index().rename(columns={
        "phase": "Recorded phase", "complete": "Complete windows", "scored": "E0 scored",
    }), hide_index=True)

    if frame["score"].notna().any():
        timeline_data = frame.assign(phase=frame["phase"].map({
            "REST": "Rest", "STRESS_TASK": "Arithmetic / cognitive task",
            "EXERCISE": "Exercise", "RECOVERY": "Recovery",
        }))
        timeline = alt.Chart(timeline_data).mark_point(filled=True, size=50).encode(
            x=alt.X("end_s:Q", title="Window end (seconds)"),
            y=alt.Y("score:Q", title="E0 stress score (%)", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
            color=alt.Color("phase:N", title="Recorded phase"),
            tooltip=[alt.Tooltip("end_s:Q", title="Window end (s)"), alt.Tooltip("phase:N", title="Phase"),
                     alt.Tooltip("score:Q", title="E0 score", format=".0%"), "state:N"],
        )
        threshold = alt.Chart(pd.DataFrame({"threshold": [0.5]})).mark_rule(
            strokeDash=[4, 4], color="#687485"
        ).encode(y="threshold:Q")
        st.altair_chart((timeline + threshold).properties(
            height=210, width="container", title="Stress score by recorded phase",
            autosize=alt.AutoSizeParams(type="fit-x", contains="padding"),
        ))
        st.caption("The dashed line marks E0’s 50% decision threshold. Missing points indicate windows rejected by its signal checks.")
    st.download_button("Download window predictions", frame.rename(columns=WINDOW_METHODS).to_csv(index=False),
                       file_name="personal-window-results.csv", mime="text/csv")


def csv_mode(rail, rates):
    st.header("EmotiBit CSV replay")
    try:
        directory = default_config.data_dir / "personal" / "raw"
        local = sorted((path for path in directory.glob("emotibit-*.csv") if matching_events(path).is_file()),
                       key=lambda path: path.stat().st_mtime_ns, reverse=True)
        selected = None
        if local:
            selected = st.selectbox("Saved test on this Mac", [None, *local], format_func=recording_label)
        if selected:
            files, events_file = [selected], matching_events(selected)
            if selected.name.startswith(("emotibit-usb-quick-", "emotibit-wifi-quick-")):
                st.caption("Short demo. Compare its phases separately from the two standard tests.")
        else:
            files = st.file_uploader("EmotiBit recording CSV or DataParser channel CSVs from one session",
                                     type="csv", accept_multiple_files=True)
            if not files:
                show_assessment(rail, {}, {}, 0, TRANSFER_INPUTS, personal=True,
                                waiting="Choose a saved test or add a recording.")
                return
            events_file = st.file_uploader("Matching phase markers CSV (optional)", type="csv")
        channels, origin_ms = read_recordings(files, rates)
        events = read_events(recording_bytes(events_file), origin_ms) if events_file else []
        session_key = (recording_id(files[0]), recording_id(events_file)) if events else None
    except (OSError, ValueError, UnicodeError) as exc:
        st.error(str(exc))
        return
    end = replay_end(channels)
    phase = next((tag for (start, tag), (stop, _) in zip(events, events[1:])
                  if start <= end - WINDOW_SECONDS and end <= stop), None)
    _, checkpoint, context = show_assessment(rail, channels, rates, end, TRANSFER_INPUTS, personal=True, activity=phase)
    if events:
        with st.expander("Experiment · Compare predictions with marked activities", expanded=bool(selected)):
            st.caption("Phase markers label the activities. The comparison uses the same valid windows for available methods. "
                       "Recovery stays separate from the rest–stress and exercise metrics.")
            st.dataframe(pd.DataFrame(events, columns=["Session time (s)", "Marked phase"]), hide_index=True)
            if st.button("Evaluate marked recording", disabled=checkpoint is None):
                duration = max(float(times[-1]) + 1 / rates[tag] for tag, (times, _) in channels.items())
                rows = evaluate_personal(checkpoint, context, channels, rates, events, duration)
                st.session_state.personal_report = (session_key, rows)
            saved = st.session_state.get("personal_report")
            if saved and saved[0] == session_key:
                rows = saved[1]
                if not rows:
                    st.info("This session has no complete windows inside its marked phases.")
                else:
                    show_session_results(rows)


def phase_duration(seconds):
    minutes, remaining = divmod(seconds, 60)
    return f"{minutes}:{remaining:02d}"


def save_capture(receiver, message):
    try:
        path = receiver.finish_capture()
    except OSError as error:
        st.error(f"Could not save the recording: {error}")
        return False
    st.session_state.saved_capture = path.name
    st.session_state.recording_message = message
    return True


def save_guided_capture(receiver, plan, suggested):
    if save_capture(receiver, "Test saved."):
        if suggested:
            st.session_state.suggested_protocol = "Exercise" if plan == "Mental arithmetic" else "Complete"
        st.rerun()


def choose_protocol(plan):
    st.session_state.live_protocol_choice = plan
    st.session_state.pop("recording_message", None)


def live_protocol(receiver, plan, phases, slug, suggested):
    if not phases and plan != "Complete":
        return
    st.header("Guided test")
    if receiver is None or receiver.capture is None:
        if message := st.session_state.get("recording_message"):
            st.success(message)
        if plan == "Complete":
            st.write("Both tests are saved. You can take off the sensor.")
            st.button("Review saved tests", type="primary", on_click=open_saved_tests)
            st.button("Try the 5-minute demo", on_click=choose_protocol, args=(QUICK_TEST,))
            if st.button("Start a new pair of tests"):
                st.session_state.suggested_protocol = "Mental arithmetic"
                st.session_state.pop("recording_message", None)
                st.rerun()
            return
        ready = receiver is not None and receiver.ready_to_record
        st.write("Put on the wrist sensor. Sit down and rest your arm on a table.")
        if not ready:
            st.info("Waiting for the sensor. Check that it is switched on.")
        if plan == QUICK_TEST and message == "Test saved.":
            st.button("Review saved tests", on_click=open_saved_tests)
        name = {"Mental arithmetic": "counting test", "Stroop": "colour test",
                "Exercise": "movement test", QUICK_TEST: "quick demo"}[plan]
        duration = sum(phase.seconds for phase in phases) // 60
        if st.button(f"Start {name} ({duration} min)", type="primary", disabled=not ready):
            try:
                receiver.start_capture(default_config.data_dir / "personal/raw",
                                       protocol=slug, first_phase=phases[0].label)
            except (OSError, ValueError) as error:
                st.error(f"Could not start the test: {error}")
            else:
                st.session_state.pop("recording_message", None)
                st.rerun()
        if plan == QUICK_TEST:
            st.caption("One session: sit, count backwards, walk or pedal, then sit again.")
            st.button("Back to the two tests", on_click=choose_protocol, args=(GUIDED_PAIR,))
        elif suggested and plan == "Mental arithmetic":
            st.button("Try the 5-minute demo", on_click=choose_protocol, args=(QUICK_TEST,))
        return

    if receiver.capture_error:
        st.error(receiver.capture_error)
        return
    if not receiver.events:
        st.info("Starting. Stay seated while the sensor sends the first samples.")
        return
    current = receiver.events[-1]
    if current[1] == "END":
        if st.button("Save test", type="primary"):
            save_guided_capture(receiver, plan, suggested)
        return

    index = len(receiver.events)
    phase = phases[index - 1]
    elapsed = max(0, int((receiver.capture.last_ms - current[0]) / 1000))
    remaining = max(0, phase.seconds - elapsed)
    title, timer = st.columns([3, 1])
    title.subheader(phase.title)
    timer.metric("Time left", phase_duration(remaining))
    st.progress(min(1.0, elapsed / phase.seconds))
    ready = receiver.ready_to_record and not receiver.capture_stopped
    if not ready:
        st.warning("Sensor connection interrupted. Keep the app open while it reconnects.")
    if remaining:
        st.info(phase.instructions)
        if phase.title == SUBTRACTION.title:
            st.markdown("## 1022 → 1009 → 996 → …")
        if phase == STROOP:
            word, colour = STROOP_CARDS[(elapsed // 2) % len(STROOP_CARDS)]
            st.markdown(f'<div style="font-size:2rem;font-weight:bold;color:{colour}">{word}</div>',
                        unsafe_allow_html=True)
        return

    next_phase = phases[index] if index < len(phases) else None
    st.subheader("How stressed did you feel?")
    if next_phase:
        st.write(f"Tap a number, then follow the next instruction. Next up is {next_phase.title.lower()}.")
    else:
        st.write("Tap a number to finish and save this test.")
    st.caption("1 = very low stress · 5 = very high stress")
    for button, rating in zip(st.columns(5), range(1, 6)):
        if button.button(str(rating), key=f"guided_rating_{index}_{rating}",
                         type="primary", use_container_width=True, disabled=not ready):
            try:
                receiver.advance_guided_phase(current, next_phase.label if next_phase else "END", rating)
            except (OSError, ValueError) as error:
                st.error(str(error))
            else:
                if next_phase:
                    st.rerun()
                else:
                    save_guided_capture(receiver, plan, suggested)


def mark_phase(receiver, label):
    try:
        receiver.mark(label)
    except OSError as exc:
        st.error(f"Could not save the phase marker: {exc}")
        return False
    return True


def live_mode(rail, rates):
    receiver = st.session_state.get("receiver")
    plans = (GUIDED_PAIR, *PROTOCOLS, "Manual markers")
    default_plan = QUICK_TEST if st.query_params.get("test") == "quick" else GUIDED_PAIR
    st.session_state.setdefault("live_protocol_choice", default_plan)
    with st.expander("Connection and recording options"):
        plan = st.selectbox("Recording protocol", plans, key="live_protocol_choice",
                            disabled=receiver is not None and receiver.capture is not None)
        transport = st.selectbox("Connection", (AUTO, DIRECT, USB, WIFI), key="live_transport",
                                 disabled=receiver is not None)
        device_id = device_ip = ""
        if transport in (AUTO, DIRECT):
            device_id = st.text_input("EmotiBit ID (optional)", os.getenv("WEARABLE_EMOTIBIT_ID", ""),
                                      disabled=receiver is not None)
            device_ip = st.text_input("EmotiBit IPv4 address (optional)", os.getenv("WEARABLE_EMOTIBIT_IP", ""),
                                      disabled=receiver is not None)
        if transport == WIFI:
            st.caption("In Oscilloscope, select the EmotiBit and enable Output List → UDP.")
        if transport == USB:
            st.caption("USB requires labelled physiological packets from the firmware.")
        stimulus = default_config.code_dir / "research/06_emotibit/protocol.html"
        if stimulus.is_file():
            st.download_button("Download interactive trial (HTML)", stimulus.read_bytes(),
                               file_name="emotibit-guided-session.html")
        start, stop = st.columns(2)
        requested = start.button("Start receiver", disabled=receiver is not None)
        stop_requested = stop.button("Stop receiver", disabled=receiver is None or receiver.capture is not None)
    suggested = plan == GUIDED_PAIR
    if suggested:
        plan = st.session_state.get("suggested_protocol", "Mental arithmetic")
    slug, phases = PROTOCOLS.get(plan, (None, ()))
    auto_start = st.session_state.get("live_auto_start", True)
    if receiver is None and (requested or auto_start):
        st.session_state.live_auto_start = False
        try:
            receiver = LiveReceiver(mode=transport, device_id=device_id, device_ip=device_ip)
            receiver.start_background(rates)
        except (OSError, ValueError) as exc:
            st.error(f"Could not start the receiver: {exc}")
        else:
            st.session_state.receiver = receiver
            st.rerun()
    if stop_requested:
        receiver.close()
        st.session_state.pop("receiver")
        st.rerun()
    if receiver is None:
        st.caption("USB serial port detected." if usb_ports() else "USB serial port not detected.")
        show_assessment(rail, {}, {}, 0, TRANSFER_INPUTS, personal=True,
                        waiting="Start the receiver to connect your EmotiBit.")
        live_protocol(None, plan, phases, slug, suggested)
        return

    @st.fragment(run_every=1.0)
    def refresh_live():
        if receiver.closed:
            if receiver.capture is not None:
                st.session_state.saved_capture = receiver.capture.path.name
            st.session_state.pop("receiver", None)
            st.session_state.live_auto_start = True
            st.rerun()
        channels = receiver.poll(rates)
        receiving = receiver.status == "Receiving EmotiBit packets"
        live_protocol(receiver, plan, phases, slug, suggested)
        with st.expander("Connection and channel status"):
            st.caption(f"{receiver.status} · {receiver.source}" if receiver.source else receiver.status)
            if DIRECT in receiver.inputs:
                st.caption(receiver.inputs[DIRECT].status)
            usb = receiver.inputs.get(USB)
            detected = bool(usb_ports())
            st.caption("USB serial port detected." if detected else "USB serial port not detected.")
            if usb and usb.error and detected:
                st.caption(usb.error)
            for source in receiver.inputs:
                tags = sorted(receiver.active_tags(source))
                detail = ", ".join(tags) if tags else "waiting for sensor packets"
                st.caption(f"{source} · {detail}")
            for source, error in receiver.errors.items():
                st.warning(f"{source}: {error}")

        phase = receiver.events[-1][1] if receiver.events else None
        if channels and receiving:
            end = (receiver.view_latest - receiver.view_origin) / 1000 + 1e-7
            result, _, _ = show_assessment(rail, channels, rates, end, TRANSFER_INPUTS, personal=True, activity=phase)
            if receiver.capture is not None:
                try:
                    receiver.record_assessment(result)
                except OSError as error:
                    st.error(f"Could not write the prediction log: {error}")
        else:
            show_assessment(rail, {}, {}, 0, TRANSFER_INPUTS, personal=True,
                            waiting="Waiting for fresh device signals.", activity=phase)

        if receiver.capture is not None:
            show_live_exercise(receiver.capture)
        if phases:
            if receiver.capture is not None:
                with st.expander("Recording controls"):
                    st.caption(f"{receiver.capture.packet_count:,} packets saved")
                    if st.button("Stop test early") and save_capture(receiver, "Partial recording saved."):
                        st.rerun()
            return
        if plan == "Complete":
            return

        st.subheader("Experiment · Record a session")
        st.caption("The CSV is written while this page is open. Start when EDA, PPG and all three accelerometer axes are arriving.")
        if receiver.capture is None:
            if st.button("Start CSV capture", disabled=not receiver.ready_to_record):
                try:
                    receiver.start_capture(default_config.data_dir / "personal/raw", protocol=slug)
                except (OSError, ValueError) as exc:
                    st.error(f"Could not start recording: {exc}")
                else:
                    st.rerun()
        else:
            capture = receiver.capture
            st.caption(f"{capture.path.name} · {capture.packet_count:,} packets · {capture.bytes_written / 1000:,.1f} kB written")
            if receiver.capture_error:
                st.warning(receiver.capture_error)
            phase = st.selectbox("Session event", PHASES)
            if st.button("Mark event", disabled=not receiver.ready_to_record or receiver.capture_stopped):
                if mark_phase(receiver, phase):
                    st.caption(f"Marked {phase}.")
            rating = st.selectbox("Self-reported stress", (None, 1, 2, 3, 4, 5),
                                  format_func=lambda x: "Choose a rating" if x is None else str(x))
            st.caption("1 = very low, 5 = very high. Stored separately from model predictions.")
            if st.button("Save rating", disabled=rating is None or not receiving or receiver.capture_stopped):
                try:
                    receiver.record_rating(rating)
                except OSError as error:
                    st.error(f"Could not save rating: {error}")
                else:
                    st.success("Rating saved.")
            if st.button("Stop CSV capture") and save_capture(receiver, "Recording saved."):
                st.rerun()
        if receiver.capture is None and "saved_capture" in st.session_state:
            st.success(f"Saved under data/personal/raw: {st.session_state.saved_capture}")

    refresh_live()


receiver = st.session_state.get("receiver")
if receiver is not None and mode != "EmotiBit Live":
    if receiver.capture is not None:
        st.warning("Stop the active CSV capture in EmotiBit Live before changing source.")
        st.stop()
    receiver.close()
    st.session_state.pop("receiver")
    st.session_state.live_auto_start = True

if mode == "PhysioNet":
    public_mode(rail)
else:
    st.sidebar.caption("Keep personal data on this Mac. Use a local dashboard session.")
    with st.sidebar.expander("Device sample rates"):
        rates_locked = mode == "EmotiBit Live" and receiver is not None
        eda_rate = st.number_input("EDA (Hz)", min_value=5.0, max_value=100.0, value=15.0, disabled=rates_locked)
        ppg_rate = st.number_input("PPG (Hz)", min_value=10.0, max_value=200.0, value=25.0, disabled=rates_locked)
        acc_rate = st.number_input("Accelerometer (Hz)", min_value=10.0, max_value=200.0, value=25.0, disabled=rates_locked)
    rates = {tag: eda_rate if tag == "EA" else ppg_rate if tag.startswith("P") else acc_rate for tag in STOCK_RATES}
    if mode == "EmotiBit CSV":
        csv_mode(rail, rates)
    else:
        live_mode(rail, rates)
