# Stress vs. Exercise in Wrist Wearables

This project measures how the choice of wrist signals affects stress detection and how often physical activity triggers a false stress alarm. The public benchmark compares a majority classifier, Random Forest and 1D CNN using EDA, PPG and their combination. Accelerometry (ACC) adds movement context in a separate experiment.

## Dashboard

| Mode | What you see |
| --- | --- |
| **PhysioNet** | Held-out benchmark results by model and signal set. With the original dataset, replay a stress, aerobic or anaerobic session and inspect the recorded activity and deployment model output. |
| **EmotiBit CSV** | Replay a raw EmotiBit recording or a set of DataParser channel CSVs. View skin conductance (EDA), optical pulse (PPG) and accelerometer axes (ACC), with optional session event markers. |
| **EmotiBit Live** | Receive those signals from Oscilloscope on the same Mac. Start and save a local CSV, and mark the start of each task or activity. |

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
make demo PYTHON=python
```

Open [the local dashboard](http://127.0.0.1:8501). The saved PhysioNet test results are included in the repository. Signal replay requires the dataset, and stress scores require the locally trained checkpoints. Follow the [reproduction guide](research/REPRODUCTION.md) and the [EmotiBit guide](research/EMOTIBIT.md).

## Repository map

| Path | Contents |
| --- | --- |
| [src/](src/CODE_GUIDE.md) | Reusable loading, windowing, features, model definitions and the Streamlit dashboard |
| [research/](research/README.md) | Reproduction commands, dataset provenance, benchmark runners, movement context experiment, aggregate results and collection protocol |
| [tests/](tests/README.md) | Pipeline and research checks |

The [recorded benchmark](research/results/README.md) uses leave-one-participant-out validation on 34 paired participants. The saved exercise false alarm rate measures how many exercise windows the binary model labelled as stress. The highest mean subject Macro-F1 in the factorial benchmark was **0.653** for Random Forest with EDA + PPG. EmotiBit plots all three signal types. Its optional stress score currently uses EDA only and is an exploratory transfer from Empatica E4. The personal test requires labelled EmotiBit recordings.

Recordings, event files, raw datasets and model checkpoints are kept outside version control. See the [dataset citation](research/reference/CITATION.md).
