# Wearable Stress Detection

An EmotiBit dashboard and a benchmark for studying when wrist-worn sensors mistake physical activity for mental stress. The app measures skin conductance (EDA), optical pulse (PPG) and motion (ACC), estimates stress from usable 30-second windows, and shows feedback alongside the evidence.

## Open the dashboard

Run these commands from this repository with Python 3.11:

~~~sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
make demo PYTHON=python
~~~

Open [Streamlit](http://127.0.0.1:8501). Choose a signal source:

| Source | What you can do |
| --- | --- |
| **PhysioNet** | Explore the included benchmark results. With the dataset, replay a stress or exercise session. |
| **EmotiBit CSV** | Open a recording and its optional phase markers. Compare predictions, signal quality and false alarms. |
| **EmotiBit Live** | Connect over local Wi-Fi, see new predictions and save a guided trial. Keep the EmotiBit and Mac on the same network. |

Start with the [EmotiBit guide](research/06_emotibit/EMOTIBIT_GUIDE.md) for the five-minute demo or the full tests. The [reproduction guide](research/05_comparison/REPRODUCTION.md) explains how to obtain the dataset and build the model checkpoints for scoring. The repository includes public aggregate results. Raw datasets, checkpoints and personal recordings stay local.

## Study and code

| Location | Contents |
| --- | --- |
| [src](src/CODE_CATALOG.md) | Reusable signal processing, models and dashboard code |
| [research](research/RESEARCH_CATALOG.md) | Five method studies, benchmark scripts, YAML settings and results |
| [tests](tests/) | Unit and regression tests. Run with **make test PYTHON=python**. |

[Public results](research/05_comparison/results/PUBLIC_RESULTS.md) · [E0–E3 and sensor inputs](research/05_comparison/BENCHMARK.md#stress-alert-policies) · [Sense–Think–Act](research/05_comparison/architecture/ARCHITECTURE.md) · [Dataset citation](research/data/DATASET_CITATION.md)

The public benchmark compares a majority baseline, Random Forest and 1D CNN with different sensor inputs. Random Forest with EDA and PPG achieved the highest mean participant Macro-F1 (0.653). A separate test measured how much movement and similarity checks reduced false stress alerts during exercise and how often they missed stress-task windows.
