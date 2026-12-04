# EmotiBit demonstration and recording protocol

## Live connection on battery

The USB cable is used for charging, serial setup and troubleshooting. With a charged battery plugged into the Feather and the switch on, unplug USB before wearing the sensor. The EmotiBit joins the configured 2.4 GHz Wi-Fi network. Connect the Mac to the same local network or hotspot with communication between connected devices enabled. [EmotiBit wireless setup](https://github.com/EmotiBit/EmotiBit_Docs/blob/master/Getting_Started.md#how-emotibit-works--communicates)

```text
EmotiBit on battery → local Wi-Fi → Oscilloscope on Mac → localhost UDP → dashboard on Mac
```

You can move with the device within Wi-Fi range while the Mac stays in place. For live capture, keep the Mac awake, Oscilloscope running and the dashboard's Live page open. This setup is for local acquisition. For capture outside Wi-Fi range, start SD recording in Oscilloscope while connected and confirm the blinking red indicator before leaving the network. The EmotiBit continues recording on its SD card. Reconnect to stop recording and transfer the file for CSV replay. [Manufacturer recording options](https://github.com/EmotiBit/EmotiBit_Docs/blob/master/EmotiBitOscilloscope_reference_manual.md#using-emotibit-oscilloscope-to-record-data)

## Verify the live source and capture

**Auto · USB first** is the default. The receiver checks both inputs and prefers USB if it receives EDA, PPG and all three accelerometer axes. If Wi-Fi has the required channels and USB does not, the dashboard reports Wi-Fi. A recording stays on its starting source. If the source pauses, the file keeps the packets already received. If the sensor clock restarts, finish that file before recording again.

| Connection | Behaviour |
| --- | --- |
| **USB serial** | Reads labelled vendor packets at 2,000,000 baud on macOS. Detection of a USB port alone does not mean physiological packets are arriving. The stock firmware uses serial for setup and diagnostics. Its multichannel serial packet commands are in factory test mode. |
| **Wi-Fi (Oscilloscope)** | Uses the official live path. Select the sensor in Oscilloscope, then enable **Output List → UDP**. The default destination is `127.0.0.1:12346`. |

[Normal serial handling](https://github.com/EmotiBit/EmotiBit_FeatherWing/blob/master/EmotiBit.cpp#L1564-L1631) · [Factory serial packet handling](https://github.com/EmotiBit/EmotiBit_FeatherWing/blob/master/EmotiBit.cpp#L4189-L4215) · [Oscilloscope output](https://github.com/EmotiBit/EmotiBit_Docs/blob/master/EmotiBitOscilloscope_reference_manual.md#output-list)

1. Select a connection and click **Start receiver**. Check the channel tags per source. If there are multiple USB serial devices, set `WEARABLE_EMOTIBIT_PORT` to the Feather's `/dev/cu.usbserial-…` path before starting Streamlit.
2. Start a short pilot with **Start CSV capture** when the expected channels are arriving. The application writes each batch to disk as it arrives while the Live page is open. **Stop CSV capture** closes the recording. An interrupted page can leave a partial CSV. See [file sizes and report wording](CSV_STORAGE.md).
3. Replay the resulting CSV in **EmotiBit CSV**. The raw Oscilloscope file and one set of DataParser channel exports are also accepted. For vendor recordings, check the rates in `_info.json`. [Vendor file formats](https://github.com/EmotiBit/EmotiBit_Docs/blob/master/Working_with_emotibit_data.md)

## Record a personal comparison

Hongn et al. used seated rest, a modified Trier mental challenge with timed arithmetic, short opinion tasks and serial subtraction. The subtraction task started at 1022 and went down in steps of 13. Protocol V1 also included Stroop, which the authors removed in V2. The original exercise sessions used stationary cycling, with separate sustained aerobic and short maximal-effort anaerobic protocols. [PhysioNet methods](https://physionet.org/content/wearable-device-dataset/1.0.1/#methods)

In **EmotiBit Live**, choose a recording protocol before selecting **Start CSV capture**. Each plan is an adapted pilot.

| Recording protocol | Guided phases |
| --- | --- |
| **Mental arithmetic** | 3 min seated baseline → 2 min serial subtraction aloud → 5 min seated recovery |
| **Stroop** | 3 min seated baseline → 2 min saying the ink colours of the on-screen words → 5 min seated recovery |
| **Exercise** | 3 min seated baseline → 3 min steady walking or comfortable stationary cycling → 2 min seated recovery |
| **Manual markers** | Select phase labels yourself. This mode also works for a short sensor check. |

Click the phase button when you actually start each activity. When the timer reaches zero it waits for you, so the CSV keeps the time of your action. Click **Finish session** to add the `END` marker, then **Stop CSV capture**. Run exercise in a separate file. The file name includes the transport and selected guided protocol, and `*_events.csv` records each phase on the device clock. In **EmotiBit CSV**, select the matching file as **Session events CSV** to see the phase labels during replay.

Treat the task label as the intended condition. For personal evaluation, use windows entirely inside a marked phase. Report REST vs. STRESS_TASK metrics and the exercise false alarm rate separately. List recovery separately unless the evaluation protocol defines it as rest in advance. Keep the classifier fixed for the personal test. If tuning on personal data, use a different session to test. EmotiBit uses different hardware and sampling rates from Empatica E4, so the EDA score is exploratory. PPG and ACC are available as signal plots and contextual evidence.

Launch using the local command in the [README](../../README.md). The recordings and events stay on the Mac.
