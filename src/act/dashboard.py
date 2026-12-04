"""Streamlit application for PhysioNet replay, EmotiBit CSV, and live EmotiBit."""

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

from src.act.assessment import Assessment, assess, evaluate_personal, sense_summary, session_metrics
from src.act.collection_protocols import PROTOCOLS, STROOP, STROOP_CARDS, SUBTRACTION
from src.act.emotibit import LiveReceiver, PHASES, STOCK_RATES, open_csv_files, read_events
from src.act.local_feedback import compare_feedback
from src.act.live_transport import AUTO, DIRECT, USB, WIFI, usb_ports
from src.act.signals import WINDOW_SECONDS, load_checkpoint, physionet_channels, window_at
from src.config import default_config
from src.preprocessing.signal_loader import SignalLoader


st.set_page_config(page_title="Wearable Stress Lab", layout="wide")
st.title("Wearable Stress Detection")
st.caption("See what your wrist signals suggest and how movement changes the response.")
views = ("PhysioNet", "EmotiBit CSV", "EmotiBit Live")
default_view = {"csv": 1, "live": 2}.get(st.query_params.get("view"), 0)
mode = st.sidebar.radio("Signal source", views, index=default_view)
st.sidebar.caption("Choose a public recording, your own CSV, or the live sensor. Each view uses the same Sense–Think–Act flow.")
load_model = st.cache_resource(show_spinner=False)(load_checkpoint)


def plot_signals(channels, end, duration):
    ppg = next((tag for tag in ("PG", "PI", "PR") if tag in channels), None)
    panes = st.columns(3)
    groups = (
        ("EDA · skin conductance (µS)", ("EA",)),
        ("PPG · optical pulse" + (f" ({ppg})" if ppg else ""), (ppg,) if ppg else ()),
        ("ACC · acceleration (g)", ("AX", "AY", "AZ")),
    )
    for pane, (title, tags) in zip(panes, groups):
        with pane:
            st.subheader(title)
            series = {
                tag: pd.Series(values, index=times)
                for tag, times, values in window_at(channels, end, tags, duration)
                if len(values)
            }
            if series:
                frame = pd.DataFrame(series)
                frame.index.name = "Session time (s)"
                st.line_chart(frame, height=205)
                st.caption(" · ".join(f"{tag}: {len(values):,} samples" for tag, values in series.items()))
            else:
                st.caption("No samples in this interval.")


def models_for(sensor):
    root = default_config.checkpoints_dir
    base = root / f"deploy_RF_{sensor}.pkl"
    context = root / "deploy_dashboard_context.pkl"
    try:
        return (load_model(base) if base.is_file() else None,
                load_model(context) if context.is_file() else None)
    except (OSError, ImportError, AttributeError, TypeError, ValueError) as error:
        st.warning(f"Could not open the local models: {error}")
        return None, None


def binary_label(value):
    return {0: "Non-stress", 1: "Stress"}.get(value, "—")


def show_assessment(channels, rates, end, sensor_set, *, personal, waiting=None, activity=None):
    checkpoint, context = models_for(sensor_set) if waiting is None else (None, None)
    if waiting is None:
        eda, pulse = sense_summary(channels, rates, end)
        result = assess(checkpoint, context, channels, rates, end, personal=personal)
    else:
        eda = pulse = None
        result = Assessment("Uncertain", waiting)

    sense, think, act = st.columns([1, 1.25, 1.15])
    with sense, st.container(border=True):
        st.subheader("Sense · Measure")
        st.metric("Pulse estimate", f"{pulse} bpm" if pulse is not None else "—")
        st.metric("Skin conductance", f"{eda:.2f} µS" if eda is not None else "—")
        motion = {True: "High", False: "Low"}.get(result.movement, "—")
        st.metric("Wrist movement", motion)
        if pulse is None:
            st.caption("Pulse needs a clear optical signal.")
    with think, st.container(border=True):
        st.subheader("Think · Estimate")
        state_display = {
            "No stress signal": st.success, "Possible mental stress": st.warning,
            "Possible physical exertion": st.info, "Uncertain": st.info,
        }[result.state]
        state_display(result.state)
        st.write(result.reason)
        if result.score is not None:
            st.metric("Base model stress score", f"{result.score:.0%}")
        if activity and activity != "END":
            st.caption(f"Recorded activity · {activity}")
        if personal:
            st.caption("Random Forest with skin conductance. Transfer from the public wristband is exploratory.")
        elif waiting is None:
            st.caption(f"Random Forest · {sensor_set} · public deployment replay")
    with act, st.container(border=True):
        st.subheader("Act · Respond")
        st.write(result.action)
        st.caption("The guidance uses the signal estimate and movement context.")

    if waiting is None:
        with st.expander("Signal traces"):
            plot_signals(channels, end, WINDOW_SECONDS)
        with st.expander("Model comparison and signal quality"):
            st.write("The classifier has two outputs. Movement and similarity can change when the app issues a stress prompt.")
            decisions = [
                ("Base model", result.binary, "Random Forest"),
                ("H1 · Movement", result.h1, {True: "Above threshold", False: "Below threshold"}.get(result.movement, "No usable movement window or H1 artifact")),
                ("H2 · Similarity", result.h2,
                 f"{result.exercise_neighbors:.0%} exercise neighbors" if result.exercise_neighbors is not None
                 else "Requires the matching public EDA + PPG feature space"),
                ("Fusion · H1 + H2", result.fusion, "Uses both contextual checks when available"),
            ]
            st.dataframe(pd.DataFrame([
                {"Method": name, "Binary output": binary_label(value), "Evidence": explanation}
                for name, value, explanation in decisions
            ]), hide_index=True)
            if not personal:
                st.caption("Replay uses models fitted on the public cohort. The held-out benchmark below is the independent evaluation.")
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


def public_results():
    metrics = default_config.code_dir / "research/05_comparison/results/physionet_factorial.csv"
    with st.expander("Public test results · held-out participants"):
        data = pd.read_csv(metrics)
        selected = data.groupby(["model", "sensor_config"], as_index=False)[
            ["macro_f1_subject_mean", "balanced_acc", "exercise_far"]
        ].mean().round(3)
        st.dataframe(selected.rename(columns={"macro_f1_subject_mean": "Macro-F1",
                                             "balanced_acc": "Balanced accuracy",
                                             "exercise_far": "Exercise false alarm rate"}),
                     hide_index=True)
        st.caption("Mean across three seeds. Exercise is a separate challenge set for a binary REST/STRESS classifier.")
    with st.expander("Research results · movement and similarity"):
        path = default_config.code_dir / "research/05_comparison/results/movement_context.csv"
        st.dataframe(pd.read_csv(path)[["description", "macro_f1_mean", "balanced_acc_mean", "exercise_far_mean"]],
                     hide_index=True)
        st.caption("These are the recorded public H1 and H2 results across held-out folds.")


def public_mode():
    st.header("PhysioNet replay")
    wearable = default_config.raw_data_dir / "Wearable_Dataset"
    if not wearable.is_dir():
        show_assessment({}, {}, 0, "EDA+PPG", personal=False, waiting="Install the public dataset to replay a session.")
        public_results()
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
    sensor_set = st.sidebar.selectbox("Model inputs", ("EDA+PPG", "EDA", "PPG") if "PG" in channels else ("EDA",))
    rates = {"EA": session["eda_fs"], "PG": session["bvp_fs"], **dict.fromkeys(("AX", "AY", "AZ"), session["acc_fs"])}
    show_assessment(channels, rates, end, sensor_set, personal=False, activity=phase)
    public_results()


def read_uploads(files, rates):
    key = tuple(file.file_id for file in files), tuple(rates.items())
    previous = st.session_state.get("personal_signals")
    if previous is None or previous[0] != key:
        decoded = open_csv_files([file.getvalue() for file in files], rates)
        st.session_state.personal_signals = (key, decoded)
    return st.session_state.personal_signals[1]


def csv_mode(rates):
    st.header("EmotiBit CSV replay")
    files = st.file_uploader("EmotiBit recording CSV or DataParser channel CSVs from one session",
                             type="csv", accept_multiple_files=True)
    if not files:
        show_assessment({}, {}, 0, "EDA", personal=True, waiting="Add a recording to see its results.")
        return
    events_file = st.file_uploader("Matching phase markers CSV (optional)", type="csv")
    try:
        channels, origin_ms = read_uploads(files, rates)
        events = read_events(events_file.getvalue(), origin_ms) if events_file else []
    except (ValueError, UnicodeError) as exc:
        st.error(str(exc))
        return
    end = replay_end(channels)
    phase = next((tag for (start, tag), (stop, _) in zip(events, events[1:])
                  if start <= end - WINDOW_SECONDS and end <= stop), None)
    _, checkpoint, context = show_assessment(channels, rates, end, "EDA", personal=True, activity=phase)
    if events:
        with st.expander("Experiment · Compare predictions with marked activities"):
            st.caption("Activity markers are protocol labels. Recovery stays separate. When H1 is available, both methods use the same eligible windows.")
            st.dataframe(pd.DataFrame(events, columns=["Session time (s)", "Marked phase"]), hide_index=True)
            if st.button("Evaluate marked recording", disabled=checkpoint is None):
                duration = max(float(times[-1]) + 1 / rates[tag] for tag, (times, _) in channels.items())
                rows = evaluate_personal(checkpoint, context, channels, rates, events, duration)
                st.session_state.personal_report = (files[0].file_id, events_file.file_id, rows)
            saved = st.session_state.get("personal_report")
            if saved and saved[:2] == (files[0].file_id, events_file.file_id):
                rows = saved[2]
                if not rows:
                    st.info("This session has no complete windows inside its marked phases.")
                else:
                    st.dataframe(pd.DataFrame(session_metrics(rows)), hide_index=True)
                    st.download_button("Download window predictions", pd.DataFrame(rows).to_csv(index=False),
                                       file_name="personal-window-results.csv", mime="text/csv")


def phase_duration(seconds):
    minutes, remaining = divmod(seconds, 60)
    return f"{minutes}:{remaining:02d}"


def live_protocol(receiver, phases, receiving):
    if not phases:
        return
    with st.expander("Session plan", expanded=True):
        st.caption("Personal pilot adapted from [PhysioNet's protocol]"
                   "(https://physionet.org/content/wearable-device-dataset/1.0.1/#methods).")
        if receiver is None or receiver.capture is None:
            for column, phase in zip(st.columns(len(phases)), phases):
                column.metric(phase.title, phase_duration(phase.seconds))
            stimulus = default_config.code_dir / "research/06_emotibit/protocol.html"
            if stimulus.is_file():
                st.download_button("Download interactive trial (HTML)", stimulus.read_bytes(),
                                   file_name="emotibit-guided-session.html", mime="text/html")
            st.caption("Start CSV capture to run the guided phases with device-clock markers.")
            return

        completed = bool(receiver.events and receiver.events[-1][1] == "END")
        if completed:
            st.success("Session marked complete. Stop the recording below.")
            return

        index = len(receiver.events)
        if index:
            phase = phases[index - 1]
            elapsed = max(0, int((receiver.latest_ms - receiver.events[-1][0]) / 1000))
            remaining = max(0, phase.seconds - elapsed)
            instruction, timer = st.columns([3, 2])
            instruction.subheader(phase.title)
            instruction.write(phase.instructions)
            timer.metric("Time remaining", phase_duration(remaining))
            st.progress(min(1.0, elapsed / phase.seconds))
            if phase == SUBTRACTION and receiving and remaining:
                st.markdown("## 1022 → −13 → ?")
            if phase == STROOP and receiving and remaining:
                word, colour = STROOP_CARDS[(elapsed // 2) % len(STROOP_CARDS)]
                st.markdown(f'<div style="font-size:2em;font-weight:bold;color:{colour}">{word}</div>',
                            unsafe_allow_html=True)
            if remaining == 0:
                st.caption("Time is up. Continue when ready.")

        next_phase = phases[index] if index < len(phases) else None
        label = f"Start {next_phase.title.lower()}" if next_phase else "Finish session"
        if st.button(label, disabled=not receiver.ready_to_record or receiver.capture_stopped):
            if mark_phase(receiver, next_phase.label if next_phase else "END"):
                st.rerun()


def mark_phase(receiver, label):
    try:
        receiver.mark(label)
    except OSError as exc:
        st.error(f"Could not save the phase marker: {exc}")
        return False
    return True


def live_mode(rates):
    st.header("Live EmotiBit")
    receiver = st.session_state.get("receiver")
    transport = st.selectbox("Connection", (AUTO, DIRECT, USB, WIFI), key="live_transport",
                             disabled=receiver is not None)
    plan = st.selectbox("Recording protocol", (*PROTOCOLS, "Manual markers"), key="live_protocol_choice",
                        disabled=receiver is not None and receiver.capture is not None)
    slug, phases = PROTOCOLS.get(plan, (None, ()))
    device_id = device_ip = ""
    if transport in (AUTO, DIRECT):
        with st.expander("Connection settings"):
            device_id = st.text_input("EmotiBit ID (optional)", os.getenv("WEARABLE_EMOTIBIT_ID", ""),
                                      disabled=receiver is not None)
            device_ip = st.text_input("EmotiBit IPv4 address (optional)", os.getenv("WEARABLE_EMOTIBIT_IP", ""),
                                      disabled=receiver is not None)
    if transport == WIFI:
        st.caption("In Oscilloscope, select the EmotiBit and enable Output List → UDP.")
    if transport == USB:
        st.caption("USB requires labelled physiological packets from the firmware.")
    start, stop = st.columns(2)
    requested = start.button("Start receiver", disabled=receiver is not None)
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
    if stop.button("Stop receiver", disabled=receiver is None or receiver.capture is not None):
        receiver.close()
        st.session_state.pop("receiver")
        st.rerun()
    if receiver is None:
        st.caption("USB serial port detected." if usb_ports() else "USB serial port not detected.")
        show_assessment({}, {}, 0, "EDA", personal=True, waiting="Start the receiver to connect your EmotiBit.")
        live_protocol(None, phases, False)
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
        if receiver.source:
            detail = " · some channels missing" if receiving and not receiver.ready_to_record else ""
            st.info(f"{receiver.status} · {receiver.source}{detail}")
        elif DIRECT in receiver.inputs:
            st.info(receiver.inputs[DIRECT].status)
        else:
            st.info(receiver.status)
        with st.expander("Connection and channel status"):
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
            result, _, _ = show_assessment(channels, rates, end, "EDA", personal=True, activity=phase)
            if receiver.capture is not None:
                try:
                    receiver.record_assessment(result)
                except OSError as error:
                    st.error(f"Could not write the prediction log: {error}")
        else:
            show_assessment({}, {}, 0, "EDA", personal=True, waiting="Waiting for fresh device signals.", activity=phase)

        live_protocol(receiver, phases, receiving)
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
            if not phases:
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
            if st.button("Stop CSV capture"):
                try:
                    path = receiver.finish_capture()
                except OSError as exc:
                    st.error(f"Could not finish the capture: {exc}")
                else:
                    st.session_state.saved_capture = path.name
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
    public_mode()
else:
    st.sidebar.caption("Keep personal data on this Mac. Use a local dashboard session.")
    with st.sidebar.expander("Device sample rates"):
        rates_locked = mode == "EmotiBit Live" and receiver is not None
        eda_rate = st.number_input("EDA (Hz)", min_value=5.0, max_value=100.0, value=15.0, disabled=rates_locked)
        ppg_rate = st.number_input("PPG (Hz)", min_value=10.0, max_value=200.0, value=25.0, disabled=rates_locked)
        acc_rate = st.number_input("Accelerometer (Hz)", min_value=10.0, max_value=200.0, value=25.0, disabled=rates_locked)
    rates = {tag: eda_rate if tag == "EA" else ppg_rate if tag.startswith("P") else acc_rate for tag in STOCK_RATES}
    if mode == "EmotiBit CSV":
        csv_mode(rates)
    else:
        live_mode(rates)
