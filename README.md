# BMW-WPI

See the [speech recognition report and walkthrough](docs/evaluation/speech-recognition.md)
for the project history, recording layout, results and final evaluation plan.

## Speech benchmark

Segment transcripts use workshop abbreviations such as `13 mm`, `15 Nm`,
`2.5 kg`, `12 V`, `90 °C` and `250 kPa`. Torque uses `Nm` and nanometres use
`nm`. Word CSVs retain separate timed words for alignment. The formatter
recognises digits and English whole numbers from zero to ninety-nine directly
before supported units. It does not convert between different measurement scales.

In new reports, compare `raw_transcript` with `transcript` and `wer_pct` with
`unit_wer_pct`. The latter applies the same unit formatting to the reference
and hypothesis. Standalone spoken numbers still count separately from digits.

From the repository root, run

```powershell
.\.venv\Scripts\python.exe src/speech_recognition/benchmark.py --stress
.\.venv\Scripts\python.exe src/speech_recognition/benchmark.py --stress --vad
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

The script processes media files in `src/speech_recognition/recordings` or a folder
given as a positional argument. Reports go in its `benchmarks/` subfolder.
Each run replaces the report for the selected model and VAD setting.
The benchmark defaults to `base.en`. Use `--model small.en` to match transcription.
The second run uses Faster Whisper's bundled Silero VAD v6 with default settings
and writes `benchmark_base.en_silero.csv`. Compare transcripts and label times
across reports. Each report uses its own original for change scores.
`retained_s` includes padding and any pauses kept by the filter.
To use Silero for normal transcription, append `--vad` to the `transcribe.py`
command. CSVs go in `outputs/small.en_silero/` with VAD or `outputs/small.en/` without it.
Omit the flag to leave filtering off.

Model weights may download on first use. Processing time excludes loading and decoding.
Real-time factor is processing seconds divided by clip seconds.

Omit `--stress` for originals only. Stress mode adds seeded white noise at
20, 10 and 0 dB signal-to-noise ratios using whole-clip RMS, then tests digital
silence. Variants stay in memory. Change versus original measures word edits
relative to the original model output. Real workshop noise needs separate recordings.

For human scoring, place an optional `clip.reference.json` beside `clip.mp4`.
An illustrative reference follows.

```json
{"text":"Step turn the bolt","keywords":["bolt"],"step_starts":[0.25]}
```

Use independently checked verbatim text for word error rate. English scoring ignores
case and punctuation except internal apostrophes. Keyword recall measures the share
of listed phrases present. Supply step starts in seconds only for labelled clips.
Start error averages absolute differences in order when counts match. These labels
do not measure inferred actions. For known speech-free recordings use
`{"no_speech":true}` to count false words. Unavailable scores stay blank.
