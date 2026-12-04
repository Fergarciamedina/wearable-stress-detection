# Recording size and transport

## Estimated size

The dashboard stores one vendor-format CSV row per accepted EDA, PPG or accelerometer packet. The row contains a device timestamp, packet number, sample count, channel tag, protocol version, reliability and sample values. The stock rates used for the estimate are 15 Hz for EDA, 25 Hz per PPG wavelength and 25 Hz per accelerometer axis. One EDA channel, three PPG wavelengths and three axes give up to 165 scalar samples per second. The [vendor data reference](https://github.com/EmotiBit/EmotiBit_Docs/blob/master/Working_with_emotibit_data.md#data-type-sampling-rates) describes the channel rates and [firmware](https://github.com/EmotiBit/EmotiBit_FeatherWing/blob/master/EmotiBit.h#L291-L296) defines a 100 ms send interval.

| Duration | Estimated dashboard packet CSV |
| --- | ---: |
| 1 minute | 0.15–0.25 MB |
| 10 minutes | 1.5–2.5 MB |
| 1 hour | 9–15 MB |

The reference estimate uses 4,200 representative formatted rows per minute: 177,600 bytes per minute (0.178 MB), or 10.66 MB per hour. These are decimal MB. This calculation uses generated values and stock sampling rates. Actual file size depends on the enabled channels, numeric precision, packet grouping and reception. The dashboard displays actual bytes written. The separate events file is normally only a few lines. Vendor SD recordings may include extra channels and diagnostics. DataParser output repeats metadata for each sample, so it typically takes more space than the packet CSV.

## Report wording

> For personal recordings, we wrote physiological packets incrementally to a local CSV and stored experimental phase markers in a second file on the same device clock. With one EDA channel, three PPG wavelengths, and three accelerometer axes at the stock rates, the expected packet CSV size was approximately 0.15–0.25 MB per minute (9–15 MB per hour). File size was estimated from the packet layout and channel rates. Report the measured file size and recorded duration for each actual session.

To calculate the measured rate, divide the total CSV bytes by (1,000,000) and divide by the recording duration in minutes. Multiply by 60 for MB per hour. Use the first and last device timestamps and report any transmission gaps.

## GitHub

A one-hour packet CSV is technically small enough for regular Git at these rates. GitHub warns above 50 MiB and blocks files above 100 MiB. [GitHub file limits](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github#file-size-limits)

Personal signal files and phase markers are ignored by Git and saved under the local data root in `personal/raw/`. For a public example, use synthetic data or review an intentionally selected export before releasing it. Vendor metadata can include device identifiers, MAC addresses and recording dates, and protocol notes can include identifying details. Aggregate results are suitable for the repository.
