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

[Public results](research/05_comparison/results/PUBLIC_RESULTS.md) · [Sense–Think–Act](research/05_comparison/architecture/ARCHITECTURE.md) · [Dataset citation](research/data/DATASET_CITATION.md)

Open the [interactive learning lesson](learning/wearable_stress_learning.html) to explore the signals, E0–E3 decisions and measured results in one offline HTML file.

### E0–E3 and PCA

Four experiments test two hypotheses. **H1** checks movement with the accelerometer (ACC). **H2** uses seven nearest neighbors (k-NN) to check whether the signal resembles exercise.

**Recorded by EmotiBit** · EDA, **PPG** and ACC. PPG is saved in the CSV and powers the waveform and pulse estimate in Sense.

**Shared dashboard configuration.** PhysioNet replay, EmotiBit CSV and EmotiBit Live default to the public EDA classifier. E0 and E2 use EDA. E1 and E3 use EDA + ACC. E1 guides feedback in all three views. Choose EDA + PPG in PhysioNet replay to explore the public optical input. Evaluating a marked EmotiBit session with rest and stress-task windows shows the EDA-only E0 comparison with the public baseline.

**PhysioNet E0–E3 benchmark.** This separate experiment uses Empatica E4 PPG at 64 Hz.

| Experiment | Method | Benchmark inputs | Exercise false alarms |
| --- | --- | --- | ---: |
| E0 · Baseline | Random Forest | EDA + PPG | 61.58% |
| E1 · H1 | Random Forest + ACC | EDA + PPG + ACC | 15.58% |
| E2 · H2 | Random Forest + k-NN | EDA + PPG | 2.79% |
| E3 · H1 + H2 | Random Forest + ACC + k-NN | EDA + PPG + ACC | 0.98% |

E3 had the fewest exercise alerts. Its stress-class F1 fell from 0.4660 for E0 to 0.1785. E1 retained a stress-class F1 of 0.4627. [Benchmark methods](research/05_comparison/BENCHMARK.md#stress-alert-policies)

**10 EDA + 10 PPG features → PCA → PC1 (36.27%) + PC2 (20.83%)**. The two axes explain **57.10%** of variance in the plotted sample. The [PCA plot](research/05_comparison/architecture/visualizations/pca_vector_space.png) shows how rest, stress-task and exercise windows overlap. Random Forest predicts stress, and k-NN searches all 20 standardized features. [PCA methods](research/05_comparison/architecture/visualizations/PCA_EXPLORATION.md)

## Software and protocol sources

- The dashboard uses Streamlit. Filtering and resampling use SciPy. [Streamlit API](https://docs.streamlit.io/) · [SciPy signal processing](https://docs.scipy.org/doc/scipy/reference/signal.html)
- The project calls scikit-learn for Random Forest and nearest-neighbor search and defines the 1D-CNN using PyTorch layers. [RandomForestClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html) · [NearestNeighbors](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.NearestNeighbors.html) · [PyTorch Conv1d](https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv1d.html)
- The Python receiver follows the Wi-Fi packet exchange in EmotiBit's public firmware. [EmotiBitWiFi.cpp](https://github.com/EmotiBit/EmotiBit_FeatherWing/blob/master/EmotiBitWiFi.cpp)

## AI Disclosure

I used OpenAI Codex (GPT-6.2 Sol, high reasoning effort) to help build the Streamlit dashboard. I asked it to create an interface that shows the wearable signals, stress predictions, and feedback together. Spanish is my first language. I also used Codex to translate selected phrases I wrote in Spanish and to rephrase sentences in English while preserving my intended meaning.

I formulated the research questions, proposed the approach, designed the evaluation, selected the experiments, and interpreted the results. I checked the dashboard with my own EmotiBit recordings.
