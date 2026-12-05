# Reproduce the project

Run the commands from the repository root in the environment from the [README](../../README.md).

## Data and paths

Download [PhysioNet Wearable Device Dataset v1.0.1](https://physionet.org/content/wearable-device-dataset/1.0.1/) and keep the unmodified files under `public/raw/DS1_Hongn_Stress_Exercise` inside a local data directory. The root of the extracted dataset contains `Wearable_Dataset/` and `subject-info.csv`.

The course workspace already uses the sibling `../data` directory. For any other location, set:

```sh
export WEARABLE_DATA_DIR=/absolute/path/to/local/data
```

## Commands

```sh
python -m unittest discover tests
make audit PYTHON=python
make train PYTHON=python
make context PYTHON=python
python research/05_comparison/export_dashboard_context.py
make figures PYTHON=python
make demo PYTHON=python
```

The runners read [factorial.yaml](configs/factorial.yaml) and [context.yaml](configs/context.yaml). Both resume from existing outputs when present. Use a fresh output directory after changing a configuration:

```sh
WEARABLE_RESULTS_DIR=/absolute/path/to/results-new make train PYTHON=python
```

The factorial run trains 3 models × 3 signal sets with seeds 42, 123 and 999. Its outer split holds out a participant. Results go to `results/metrics/` and the split manifest goes to `public/splits/`. After evaluating the held-out folds, the runner trains deployment models on the full eligible public cohort and saves them in `results/checkpoints/`. A checkpoint loaded by the dashboard is the deployment model. Its prediction on a PhysioNet replay is separate from the held-out scores.

The contextualization runner writes `results/research/comparison/`. If only the recorded aggregate scores are needed, they are already in [results/](results/PUBLIC_RESULTS.md).

Use a native installation of the dashboard for live EmotiBit on macOS. Docker Compose can show PhysioNet and replay CSV locally. The default Docker network does not expose the host LAN discovery and inbound device connection needed for native acquisition on macOS.

The dashboard context export fits H1 and H2 on the full eligible public cohort. It writes `deploy_dashboard_context.pkl` (EDA + PPG) and `deploy_dashboard_context_EDA.pkl` (EDA only) under the checkpoints directory. The EDA-only reference allows E2 and E3 to run on EmotiBit without fitting any parameters on the personal recordings. Its exercise vote uses the same 7 neighbors and 40% threshold as the original public configuration. The published E2/E3 benchmark uses EDA + PPG on held-out participants. Dashboard deployment outputs and personal transfer results have their own denominators.
