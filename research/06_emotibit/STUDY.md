# EmotiBit demonstration and recording protocol

## Live connection on battery

The USB cable is used for charging, serial setup and troubleshooting. With a charged battery plugged into the Feather and the switch on, unplug USB before wearing the sensor. The EmotiBit joins the configured 2.4 GHz Wi-Fi network. Connect the Mac to the same local network or hotspot with communication between connected devices enabled. [EmotiBit wireless setup](https://github.com/EmotiBit/EmotiBit_Docs/blob/master/Getting_Started.md#how-emotibit-works--communicates)

```text
EmotiBit on battery → local Wi-Fi → Oscilloscope on Mac → localhost UDP → dashboard on Mac
```

You can move with the device within Wi-Fi range while the Mac stays in place. For live capture, keep the Mac awake, Oscilloscope running and the dashboard's Live page open. This setup is for local acquisition. For capture outside Wi-Fi range, start SD recording in Oscilloscope while connected and confirm the blinking red indicator before leaving the network. The EmotiBit continues recording on its SD card. Reconnect to stop recording and transfer the file for CSV replay. [Manufacturer recording options](https://github.com/EmotiBit/EmotiBit_Docs/blob/master/EmotiBitOscilloscope_reference_manual.md#using-emotibit-oscilloscope-to-record-data)

## Verify the setup

1. In EmotiBit Oscilloscope, select the device and confirm scrolling traces. Turn on **Output List → UDP**. The factory destination is localhost port 12346. [Oscilloscope manual](https://github.com/EmotiBit/EmotiBit_Docs/blob/master/EmotiBitOscilloscope_reference_manual.md#output-list)
2. In the local dashboard, open **EmotiBit Live → Start UDP receiver**. Check that EDA, at least one PPG channel, and all three acceleration axes show samples. Briefly change wrist position and observe the accelerometer. Keep the dashboard open during capture.
3. Capture a 60–90 second pilot using **Start CSV capture → Stop and save local CSV**. Replay it in **EmotiBit CSV**. The dashboard shows the save location under the configured data root, in `personal/raw/`. Use this workflow when the SD card reader is unavailable. Oscilloscope can independently save the vendor's raw recording to the device SD card.
4. For an Oscilloscope recording, use the raw CSV or select all relevant channel exports from one DataParser session. Use the sampling rates in its `_info.json` when they differ from the stock settings (EDA 15 Hz, PPG 25 Hz, ACC 25 Hz). The dashboard retains the device clock across channels and reconstructs sample spacing within packets using these rates. [EmotiBit file formats](https://github.com/EmotiBit/EmotiBit_Docs/blob/master/Working_with_emotibit_data.md)

## Record a personal comparison

Hongn et al. used a seated baseline and cognitive tasks between rest periods. Protocol V1 included a Stroop colour-word task, a modified Trier mental challenge, opinion tasks and subtraction. The authors ran aerobic and anaerobic cycling separately. [Study protocol](https://doi.org/10.1038/s41597-025-04845-9)

The following abbreviated pilot is a practical adaptation. Use the complete published method and match its tasks, timings and exercise equipment if claiming protocol replication.

| Block | Duration | Mark in the dashboard |
| --- | ---: | --- |
| Seated quietly | 3 min | REST |
| Timed Stroop colour-word task while seated | 2 min | STRESS_TASK |
| Seated recovery | 5 min | RECOVERY |
| Timed serial subtraction while seated (optional second task) | 2 min | STRESS_TASK |
| Seated recovery | 5 min | RECOVERY |
| Separate session of comfortable walking or stationary cycling, after a seated baseline | 3 min | EXERCISE |

For each recording, mark **END** before saving. Start a new file for the exercise session so the conditions remain distinct. Keep the `*_events.csv` next to its matching recording, then select it as **Session events CSV** in replay. An event marks the start of a phase and uses the same device clock as the signal packets. Keep a short local note on the task, sensor placement, and perceived difficulty.

Treat the task label as the intended condition. For personal evaluation, use windows entirely inside a marked phase. Report REST vs. STRESS_TASK metrics and the exercise false alarm rate separately. List recovery separately unless the evaluation protocol defines it as rest in advance. Keep the classifier fixed for the personal test. If tuning on personal data, use a different session to test. EmotiBit uses different hardware and sampling rates from Empatica E4, so the EDA score is exploratory. PPG and ACC are available as signal plots and contextual evidence.

Launch using the local command in the [README](../../README.md). The recordings and events stay on the Mac.
