# EmotiBit demonstration and recording protocol

## Direct live connection

With a charged battery plugged into the Feather and the switch on, unplug USB before wearing the EmotiBit. Put the EmotiBit and the Mac on the same local network or hotspot, with device-to-device traffic allowed. The EmotiBit needs access to the configured 2.4 GHz network. The Mac keeps running Streamlit while you move within Wi-Fi range. [EmotiBit wireless setup](https://github.com/EmotiBit/EmotiBit_Docs/blob/master/Getting_Started.md#how-emotibit-works--communicates)

```text
EmotiBit on battery → local Wi-Fi → Streamlit receiver → plots, stress score and local CSV
```

Open **EmotiBit Live**. It starts discovery automatically in the default **Auto · USB first** mode. It chooses USB only if the required sensor channels arrive and otherwise uses **Wi-Fi direct** when those channels arrive. You can select **Wi-Fi direct** explicitly after stopping the receiver. If the sensor is already paired to Oscilloscope or another host, close that connection so the device becomes available for Streamlit.

| Connection | Behaviour |
| --- | --- |
| **Wi-Fi direct** | Discovers the sensor, establishes its control and data connection, and reconnects when the stream drops. |
| **USB serial** | Mac input for labelled native packets. Stock USB firmware normally exposes setup and diagnostics. |
| **Wi-Fi (Oscilloscope fallback)** | Receives legacy relay packets on `127.0.0.1:12346`. Use this mode when you explicitly want Oscilloscope as the host. |

If several EmotiBits respond, use **Connection settings** to enter the device ID. An IPv4 address on the same LAN can help when broadcast is filtered. Small private hotspot subnets also get directed vendor discovery. `WEARABLE_EMOTIBIT_ID` and `WEARABLE_EMOTIBIT_IP` provide optional local defaults.

### Protocol and verification

The Python receiver uses the manufacturer's UDP `HE` / `HH` discovery on port 3131 and `EC` connection request. The device opens a TCP control connection to the host and sends data to its advertised UDP port. The host keeps the session alive using `PN`. It preserves the device clock and original packet tags for CSV replay. BrainFlow also supports direct streaming from this device. The dashboard uses the packet protocol directly so its recordings can preserve the original packet timestamps. [Firmware Wi-Fi protocol](https://github.com/EmotiBit/EmotiBit_FeatherWing/blob/master/EmotiBitWiFi.cpp#L294-L376) · [BrainFlow EmotiBit support](https://brainflow.readthedocs.io/en/stable/SupportedBoards.html#emotibit)

Verified with the physical MD-V5 running stock firmware **1.14.0** on macOS. Direct streaming received `EA`, `PI`, `PG`, `PR`, `AX`, `AY`, and `AZ` with Oscilloscope closed. A Streamlit check rendered the three plots, wrote a local CSV, and resumed writing to that file after closing the TCP control connection. Live automatically shows a stress estimate once it has a usable 30-second window. See [dashboard outputs and personal evaluation](DASHBOARD_OUTPUTS.md) for the movement check and ACT comparison.

### Save and replay

1. Put on the sensor and open [EmotiBit Live](http://127.0.0.1:8501/?view=live). When the sensor is ready, click **Start counting test**. The default guided flow offers the movement test after the counting test is saved.
2. The receiver handles packets and writes them to disk in the background. Keep the Live page open. An inactive dashboard session closes its receiver after 90 seconds and leaves a partial file if it was recording.
3. A recording keeps the same input transport and device clock. The receiver retries the same EmotiBit if Wi-Fi drops. Samples missed during the gap stay missing. A device clock restart requires a new file.
4. The last rating saves the file automatically. Open it in **EmotiBit CSV**. Raw Oscilloscope files and DataParser channel exports remain supported. See [vendor file formats](https://github.com/EmotiBit/EmotiBit_Docs/blob/master/Working_with_emotibit_data.md).

### Local storage

Allow roughly **0.15–0.25 MB per minute** or **9–15 MB per hour** for the packet CSV. The dashboard reports bytes written. These estimates use stock EDA, PPG and ACC sampling rates. Packet loss, sample precision and the channels enabled affect actual size. Session ratings and markers have their own small files. Captures remain in the local data folder under personal/raw. [Vendor sampling rates](https://github.com/EmotiBit/EmotiBit_Docs/blob/master/Working_with_emotibit_data.md#data-type-sampling-rates)

## Record a personal comparison

Hongn et al. used seated rest, a modified Trier mental challenge with timed arithmetic, short opinion tasks and serial subtraction. In the published protocol, the subtraction block lasted 30 seconds. Participants started at 1022 and subtracted 13 repeatedly, saying each result aloud. Protocol V1 also included Stroop, which the authors removed in V2. The original exercise sessions used stationary cycling, with separate sustained aerobic and short maximal-effort anaerobic protocols. [PhysioNet methods](https://physionet.org/content/wearable-device-dataset/1.0.1/#methods)

Open the [interactive trial HTML](protocol.html) in a browser for a full screen guide, countdowns and task stimuli. It includes the published 30-second subtraction block as a standalone option and the three personal pilots shown below. The HTML uses its own timer. When collecting data, use the guided controls inside **EmotiBit Live** to save phase markers on the sensor clock.

The default **Two guided tests** flow runs mental arithmetic followed by exercise. To pick a specific trial, use **Connection and recording options → Recording protocol**. Each plan is an adapted pilot.

| Recording protocol | Guided phases |
| --- | --- |
| **Mental arithmetic** | 3 min seated baseline → 2 min serial subtraction aloud → 5 min seated recovery |
| **Stroop** | 3 min seated baseline → 2 min saying the ink colours of the on-screen words → 5 min seated recovery |
| **Exercise** | 3 min seated baseline → 3 min steady walking or comfortable stationary cycling → 2 min seated recovery |
| **5-minute demo** | 1 min 30 s seated baseline → 1 min serial subtraction → 1 min steady movement → 1 min 30 s seated recovery |
| **Manual markers** | Select phase labels yourself. This mode also works for a short sensor check. |

The [5-minute demo](http://127.0.0.1:8501/?view=live&test=quick) writes its own recording with `quick` in the filename. Use it to demonstrate the guided interface and score display. Report it separately from the standard tests because exercise follows arithmetic directly.

Follow the on-screen instruction until the timer reaches zero. Tap your stress rating from 1 to 5 when ready to move on. The app saves that rating for the phase just completed and marks the start of the next phase. Follow the next instruction as soon as it appears. The last rating writes the `END` marker and saves the capture. Arithmetic and exercise use separate files. The file name includes the transport and selected protocol, and `*_events.csv` records the phase changes on the device clock. In **EmotiBit CSV**, upload the matching file under **Matching phase markers CSV**.

Choose **Manual markers** to use **Start CSV capture**, **Mark event** and **Stop CSV capture** yourself. To interrupt a guided test, open **Recording controls → Stop test early** to save a partial file.

Treat the task label as the intended condition. For personal evaluation, use windows entirely inside a marked phase. Report REST vs. STRESS_TASK metrics and the exercise false alarm rate separately. List recovery separately unless the evaluation protocol defines it as rest in advance. Keep the classifier fixed for the personal test. If tuning on personal data, use a different session to test. EmotiBit uses different hardware and sampling rates from Empatica E4, so the EDA score is exploratory. PPG and ACC are available as signal plots and contextual evidence.

Launch using the local command in the [README](../../README.md). The recordings and events stay on the Mac.
