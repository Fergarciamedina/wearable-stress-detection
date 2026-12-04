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

Hongn et al. used seated rest, a modified Trier mental challenge with timed arithmetic, short opinion tasks and serial subtraction. The subtraction task started at 1022 and went down in steps of 13. Protocol V1 also included Stroop, which the authors removed in V2. The original exercise sessions used stationary cycling, with separate sustained aerobic and short maximal-effort anaerobic protocols. [PhysioNet methods](https://physionet.org/content/wearable-device-dataset/1.0.1/#methods)

In **EmotiBit Live**, choose a recording protocol before selecting **Start CSV capture**. Each plan is an adapted pilot.

| Recording protocol | Guided phases |
| --- | --- |
| **Mental arithmetic** | 3 min seated baseline → 2 min serial subtraction aloud → 5 min seated recovery |
| **Stroop** | 3 min seated baseline → 2 min saying the ink colours of the on-screen words → 5 min seated recovery |
| **Exercise** | 3 min seated baseline → 3 min steady walking or comfortable stationary cycling → 2 min seated recovery |
| **Manual markers** | Select phase labels yourself. This mode also works for a short sensor check. |

Click the phase button when you actually start each activity. When the timer reaches zero it waits for you, so the CSV keeps the time of your action. Click **Finish session** to add the `END` marker and then save. Run exercise in a separate file. The file name includes the selected guided protocol, and `*_events.csv` records each phase on the device clock. In **EmotiBit CSV**, select the matching file as **Session events CSV** to see the phase labels during replay.

Treat the task label as the intended condition. For personal evaluation, use windows entirely inside a marked phase. Report REST vs. STRESS_TASK metrics and the exercise false alarm rate separately. List recovery separately unless the evaluation protocol defines it as rest in advance. Keep the classifier fixed for the personal test. If tuning on personal data, use a different session to test. EmotiBit uses different hardware and sampling rates from Empatica E4, so the EDA score is exploratory. PPG and ACC are available as signal plots and contextual evidence.

Launch using the local command in the [README](../../README.md). The recordings and events stay on the Mac.
