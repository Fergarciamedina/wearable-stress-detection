# Stress vs. Exercise in Wrist Wearables

This project measures how the choice of wrist signals affects stress detection and how often physical activity triggers a false stress alarm. The public benchmark compares a majority classifier, Random Forest and 1D CNN using EDA, PPG and their combination. Accelerometry (ACC) adds movement context in a separate experiment.

## Dashboard

| Mode | What you see |
| --- | --- |
| **PhysioNet** | Held-out benchmark results by model and signal set. With the original dataset, replay a stress, aerobic or anaerobic session and inspect the recorded activity and deployment model output. |
| **EmotiBit CSV** | Replay a raw EmotiBit recording or a set of DataParser channel CSVs. View skin conductance (EDA), optical pulse (PPG) and accelerometer axes (ACC), with optional session event markers. |
| **EmotiBit Live** | Connect directly by Wi-Fi, visualize signals, guide timed sessions and write CSVs as packets arrive. USB and Oscilloscope relay inputs are also available. |

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
make demo PYTHON=python
```

Open [the local dashboard](http://127.0.0.1:8501). The saved PhysioNet test results are included in the repository. Signal replay requires the dataset, and stress scores require the locally trained checkpoints. Follow the [reproduction guide](research/05_comparison/REPRODUCTION.md) and the [EmotiBit guide](research/06_emotibit/STUDY.md). The [storage estimate](research/06_emotibit/CSV_STORAGE.md) is about 9–15 MB per hour for the dashboard packet CSV.

## Repository map

```text
src/                            Reusable implementation
  m00_majority/
  m01_random_forest/
  m02_cnn1d/
  m03_movement_gate/
  m04_similarity_retrieval/
  act/                          Dashboard and EmotiBit integration
research/                       Studies and reproduction
  00_majority/ ... 04_similarity_retrieval/
  05_comparison/
    configs/                    YAML run settings
    results/                    Published public metrics
    architecture/               Pipeline diagrams
  06_emotibit/                   Wireless demo and collection protocol
  data/                         Dataset provenance and reference notebook
tests/                          Verification suite
```

[Code catalog](src/CODE_CATALOG.md) · [Research catalog](research/RESEARCH_CATALOG.md) · [Tests](tests/README.md)

The [recorded benchmark](research/05_comparison/results/README.md) uses leave-one-participant-out validation on 34 paired participants. The saved exercise false alarm rate measures how many exercise windows the binary model labelled as stress. The highest mean subject Macro-F1 in the factorial benchmark was **0.653** for Random Forest with EDA + PPG. EmotiBit plots all three signal types. Its optional stress score currently uses EDA only and is an exploratory transfer from Empatica E4. The personal test requires labelled EmotiBit recordings.

Recordings, event files, raw datasets and model checkpoints are kept outside version control. See the [dataset citation](research/data/CITATION.md).
