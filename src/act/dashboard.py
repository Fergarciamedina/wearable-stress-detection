"""Streamlit application for PhysioNet replay, EmotiBit CSV, and live EmotiBit."""

import os
from pathlib import Path
import sys

# Streamlit executes this file as a script.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import streamlit as st

from src.act.collection_protocols import PROTOCOLS, STROOP, STROOP_CARDS, SUBTRACTION
from src.act.emotibit import LiveReceiver, PHASES, STOCK_RATES, open_csv_files, read_events
from src.act.live_transport import AUTO, DIRECT, USB, WIFI, usb_ports
from src.act.signals import WINDOW_SECONDS, load_checkpoint, physionet_channels, predict, window_at
from src.config import default_config
from src.preprocessing.signal_loader import SignalLoader


st.set_page_config(page_title="Wearable Stress Lab", layout="wide")
st.title("Wearable Stress Lab")
views = ("PhysioNet", "EmotiBit CSV", "EmotiBit Live")
default_view = {"csv": 1, "live": 2}.get(st.query_params.get("view"), 0)
mode = st.sidebar.radio("Signal source", views, index=default_view)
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


def inference(channels, rates, end, sensor_set, experimental=False):
    st.subheader("Stress model")
    if experimental:
        st.caption("Exploratory EDA transfer from Empatica E4 to EmotiBit. PPG and ACC are shown for inspection. Personal accuracy has yet to be measured.")
    else:
        st.caption("Deployment model fitted on the public cohort. See Held-out results for the independent fold scores.")
    path = default_config.checkpoints_dir / f"deploy_RF_{sensor_set}.pkl"
    if not path.is_file():
        st.info("Train the deployment checkpoint using the reproduction guide to enable predictions.")
        return
    try:
        probability = predict(load_model(path), channels, rates, end)
    except ValueError as exc:
        st.info(str(exc))
        return
    except (OSError, ImportError, AttributeError, TypeError) as exc:
        st.error(f"Could not load the local checkpoint: {exc}")
        return
    label = "STRESS" if probability >= 0.5 else "REST"
    st.metric(f"Random Forest · {sensor_set}", label, f"Stress score {probability:.0%}", delta_color="off")
    with st.expander("Action"):
        if label == "STRESS":
            st.write("Check whether the window includes movement or a task. If you were seated and want a break, pause briefly.")
        else:
            st.write("Continue the current task. Check sensor contact if the signals are flat or interrupted.")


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


def public_mode():
    st.header("PhysioNet benchmark")
    metrics = default_config.code_dir / "research/05_comparison/results/physionet_factorial.csv"
    with st.expander("Held-out results · leave one participant out", expanded=True):
        data = pd.read_csv(metrics)
        selected = data.groupby(["model", "sensor_config"], as_index=False)[
            ["macro_f1_subject_mean", "balanced_acc", "exercise_far"]
        ].mean().round(3)
        st.dataframe(selected.rename(columns={"macro_f1_subject_mean": "Macro-F1",
                                             "balanced_acc": "Balanced accuracy",
                                             "exercise_far": "Exercise false alarm rate"}),
                     hide_index=True)
        st.caption("Mean across three seeds. Exercise is a separate challenge set for a binary REST/STRESS classifier.")
    wearable = default_config.raw_data_dir / "Wearable_Dataset"
    if not wearable.is_dir():
        st.info("Download PhysioNet v1.0.1 and follow the reproduction guide to enable signal replay.")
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
        st.caption(f"Protocol phase for this window · {phase or 'transition or unlabelled'}")
    else:
        st.caption(f"Recorded activity · {activity.lower()} exercise")
    plot_signals(channels, end, WINDOW_SECONDS)
    sensor_set = st.sidebar.selectbox("Model inputs", ("EDA", "PPG", "EDA+PPG") if "PG" in channels else ("EDA",))
    inference(channels, {"EA": session["eda_fs"], "PG": session["bvp_fs"]}, end, sensor_set)


def csv_mode(rates):
    st.header("Personal EmotiBit recording")
    files = st.file_uploader("Raw recording CSV or DataParser channel CSVs from one session",
                             type="csv", accept_multiple_files=True)
    if not files:
        return
    events_file = st.file_uploader("Session events CSV (optional)", type="csv")
    try:
        channels, origin_ms = open_csv_files([file.getvalue() for file in files], rates)
        events = read_events(events_file.getvalue(), origin_ms) if events_file else []
    except (ValueError, UnicodeError) as exc:
        st.error(str(exc))
        return
    end = replay_end(channels)
    if events:
        idx = next((i for i in range(len(events) - 1, -1, -1) if events[i][0] <= end - WINDOW_SECONDS), -1)
        phase = events[idx][1] if idx >= 0 and (idx + 1 == len(events) or events[idx + 1][0] >= end) else None
        if phase == "END":
            phase = None
        st.caption(f"Recorded phase for this window · {phase or 'transition or unlabelled'}")
        st.dataframe(pd.DataFrame(events, columns=["Session time (s)", "Marked phase"]), hide_index=True)
    plot_signals(channels, end, WINDOW_SECONDS)
    if st.checkbox("Show experimental stress score"):
        inference(channels, rates, end, "EDA", experimental=True)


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


def live_mode(rates, show_prediction):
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
        usb = receiver.inputs.get(USB)
        usb_state = "USB serial port detected" if usb_ports() else "USB serial port not detected"
        st.caption(usb_state)
        if usb and usb.error and usb_ports():
            st.caption(usb.error)
        for source in receiver.inputs:
            tags = sorted(receiver.active_tags(source))
            detail = ", ".join(tags) if tags else "waiting for sensor packets"
            if source == DIRECT:
                st.caption(receiver.inputs[source].status)
            st.caption(f"{source} · {detail}")
        for source, error in receiver.errors.items():
            st.warning(f"{source}: {error}")
        if receiver.source:
            detail = " · partial signal set" if receiving and not receiver.ready_to_record else ""
            st.info(f"{receiver.status} · {receiver.source}{detail}")
        else:
            st.info(receiver.status)

        live_protocol(receiver, phases, receiving)
        if channels and receiving:
            end = (receiver.latest_ms - receiver.origin_ms) / 1000 + 1e-7
            plot_signals(channels, end, WINDOW_SECONDS)
            if show_prediction:
                inference(channels, rates, end, "EDA", experimental=True)

        st.subheader("Local CSV recording")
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
        show_prediction = st.sidebar.checkbox("Show experimental stress score")
        live_mode(rates, show_prediction)
