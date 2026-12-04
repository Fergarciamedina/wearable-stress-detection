# Sense, Think and Act

Open the dashboard and select PhysioNet, EmotiBit CSV or EmotiBit Live. The three sources share the same cards, evidence table and feedback rules.

| Card | What it shows |
| --- | --- |
| Sense | Skin conductance, a pulse estimate when the optical signal is usable, and accelerometer context. Open Signal traces for the original channels. |
| Think | A 30-second binary Random Forest score and a contextual result. The result distinguishes no stress signal, possible mental stress, possible physical exertion and insufficient evidence. |
| Act | Guidance from the contextual result. Movement can hold a stress alert. A weak or incomplete signal produces guidance to wait or check contact. |
| Experiment | Live phase markers, a separate 1–5 self-rating and window predictions. Replay a marked session to compare predicted labels with activities. |

PhysioNet replay defaults to EDA + PPG and shows the base classifier, H1, H2 and fusion. These are deployment predictions. Independent evaluation comes from the recorded held-out results. EmotiBit uses EDA for the Random Forest and converts acceleration to the public 32 Hz reference grid for H1. The PPG sensor signal is measured separately. The public H2 reference expects E4 EDA + BVP features, so the EmotiBit views report it as unavailable. The H1 transfer and EDA score require personal validation. The four contextual display states do not replace the two training labels.

## Evaluate a personal session

1. Record a guided cognitive session and a separate exercise session. Mark phase changes and capture the subjective rating separately.
2. In EmotiBit CSV, upload a raw signal CSV and its matching `_events.csv`. Select **Evaluate marked recording**. Complete 30-second windows are scored every 15 seconds. Windows that straddle phases and recovery windows are excluded from the rest/stress metrics. Exercise false alarms are reported independently. If both methods have usable windows, evaluate them on the same windows.
3. Live recordings also write `_predictions.csv` and `_ratings.csv` when those data are available. Keep these files beside the recording. Compare actual runs across sessions and document windows excluded for quality.

## Compare ACT feedback

The rules are the default feedback. In **ACT research**, a supported Mac can generate an alternative using Apple's [on-device language model](https://developer.apple.com/documentation/FoundationModels/generating-content-and-performing-tasks-with-foundation-models). The comparison receives the state and movement labels and displays the result beside the saved rule. Use **Rate this comparison** to score both responses, then export the rubric with the prompt and outputs. The JSON also records wall-time latency, model family, system version, temperature and zero external API cost. Apple exposes the system model through the OS rather than a pinned checkpoint version. Assess both responses with the course rubric across repeated, labelled cases. Running the model in the dashboard is separate from completing that study.
