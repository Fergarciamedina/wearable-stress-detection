# Sense, Think and Act

Open the dashboard and select PhysioNet, EmotiBit CSV or EmotiBit Live. The three sources share the same cards, evidence table and feedback rules.

| Card | What it shows |
| --- | --- |
| Sense | EDA (skin conductance), PPG (optical pulse) and ACC (movement). PPG can have samples even when the window cannot support a reliable bpm estimate. The expanded signal traces show the recorded waveforms. |
| Think | A 30-second binary Random Forest score and a contextual result. The result distinguishes no stress signal, possible mental stress, possible physical exertion and insufficient evidence. |
| Act | Guidance from the contextual result. Movement can hold a stress alert. A weak or incomplete signal produces guidance to wait or check contact. |
| Experiment | Live phase markers, a separate 1–5 self-rating and window predictions. Replay a marked session to compare predicted labels with activities. |

PhysioNet replay defaults to EDA + PPG. The four methods are E0 (the base Random Forest), E1 (H1 movement check), E2 (H2 similarity check) and E3 (H1 and H2 together). Independent public evaluation comes from the held-out benchmarks. For EmotiBit, E0 uses EDA and E1 adds acceleration on the public 32 Hz reference grid. E2 uses a separate EDA-only neighbor index fitted on the public cohort, and E3 combines both checks. The PPG sensor signal is displayed separately. E2 and E3 are exploratory on EmotiBit. The live ACT guidance uses E1.

**Model comparison and signal quality** lists the inputs for each method and explains unavailable results. In the ACC trace, the board diagram shows the face orientation relative to gravity when the device is steady. The angle is 0° facing up, 90° sideways and 180° facing down. The diagram initially marks the sensor's +Z face. In Live, use **Set LED side reference** with the lights facing up on a flat table to identify the device's physical face. That reference also applies to CSV replay in the same app session. Compass heading requires magnetometer data.

## Show the research figures

- **PhysioNet** opens with E0–E3, the algorithms and sensors for each variant, and the held-out exercise false alarm rates. Stress-class F1 shows the cost of suppressing alerts. The PCA plot beside the false alarm chart shows the overlap among REST, STRESS and EXERCISE and the variance explained by PC1 and PC2. H2 uses the original standardized features.
- **Detailed public benchmarks** shows the context experiment metrics and plots participant-mean Macro-F1 for each classifier and input combination.
- **EmotiBit CSV** shows alerts and denominators for a saved exercise phase. During an active exercise recording, **Live research · exercise alerts** updates from the prediction log once a complete marked exercise window becomes available.

## Evaluate a personal session

1. Start the guided counting and movement tests in EmotiBit Live. Tap a stress rating when each timer ends. The app saves the ratings, phase markers and separate recordings automatically.
2. Click **Review saved tests** and choose a local recording. You can also upload a raw signal CSV and its matching `_events.csv`. Select **Evaluate marked recording**. Complete 30-second windows are scored every 15 seconds. Windows that straddle phases and recovery windows are excluded from the rest/stress metrics. Exercise false alarms are reported independently. Compare methods on the same eligible windows. The timeline plots E0 scores by task phase and the coverage table shows how many windows passed its signal checks.
3. Live recordings also write `_predictions.csv` and `_ratings.csv` when those data are available. Keep these files beside the recording. Compare actual runs across sessions and document windows excluded for quality.

## Compare ACT feedback

The rules are the default feedback. In **ACT research**, a supported Mac can generate an alternative using Apple's [on-device language model](https://developer.apple.com/documentation/FoundationModels/generating-content-and-performing-tasks-with-foundation-models). The comparison receives the state and movement labels and displays the result beside the saved rule. Use **Rate this comparison** to score both responses, then export the rubric with the prompt and outputs. The JSON also records wall-time latency, model family, system version, temperature and zero external API cost. Apple exposes the system model through the OS rather than a pinned checkpoint version. Assess both responses with the course rubric across repeated, labelled cases. Running the model in the dashboard is separate from completing that study.
