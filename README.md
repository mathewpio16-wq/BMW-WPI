# BMW-WPI

See the [speech recognition report and walkthrough](docs/evaluation/speech-recognition.md)
for the project history, recording layout, results and final evaluation plan.

## Speech timeline for video integration

From the repository root, run this command with a local recording.

```powershell
.\.venv\Scripts\python.exe src/speech_recognition/transcribe.py path/to/clip.mp4 --model medium.en --vad
```

Alongside both CSVs, `outputs/medium.en_silero/clip_timeline.json` contains
`schema_version` (1), the recording filename, model, processing switches
and a list of `segments`. Use the same source clip for vision. Times are
`start_seconds` and `end_seconds` relative to the original audio start.
Check for audio/video start offsets and drift before aligning events.

Each segment contains `raw_transcript`, formatted `transcript`,
`measurements` (recognised number-unit strings), `words`, `confidence`,
`review_required` and `review_flags`. Each word has text, times and the
model probability as confidence. Segment confidence is their arithmetic
mean or null without words. Silence can produce an empty segment list.

Review flags cover measurements, possible corrections or negations,
missing words and any word below 0.5 confidence (a provisional threshold).
Dictionary mode adds known mishearings. Check adjacent segments when
corrections span pauses. Flags cannot verify a value, infer a task or
guarantee correctness. Review critical instructions against the recording.

## Diagnostic decision prototype

Run on a speech timeline to create a sibling clip_diagnostics.json file.

    .\.venv\Scripts\python.exe src/speech_recognition/diagnostic_decisions.py path/to/clip_timeline.json

English phrase rules label candidate problems, inspections, observations,
plans, explicit reasons, reported actions, outcomes, uncertainty and negations.
Each candidate retains the spoken clause, zero-based source segment index and
segment times. Multiple clauses can share those times. All require review.
The rules assign at most one label per clause, may miss paraphrases or
misread negation, and cannot confirm a physical action took place.
The prototype extracted four candidates from the scripted T5 50 cm timeline.
Validation against natural speech and video is pending.

## T7 noise suppression

Use `--denoise` on transcribe.py or benchmark.py to enable an offline spectral
gate before Silero and Whisper. Default processing stays unchanged. At 16 kHz
the gate estimates noise power from the quietest fifth of complete 32 ms frames,
attenuates noisy frequency bins and reconstructs the original sample count.
This assumes fairly steady noise. Quiet speech can be attenuated too. It cannot
separate speakers. The original audio files are never edited.

Run the paired test from PowerShell in the project root.

```powershell
$root = 'src/speech_recognition'
$clip = "$root/recordings/t5/workshop_t5_50cm.mp4"
$options = @($clip, '--vad', '--model', 'medium.en', '--report-dir', "$root/recordings/t7", '--snr', 30, 20, 15, 10, 5, 0, -5)
.\.venv\Scripts\python.exe "$root/benchmark.py" @options
.\.venv\Scripts\python.exe "$root/benchmark.py" @options --denoise
```

Each run includes the original, seeded white noise mixes and silence.
Compare matching conditions across the two CSVs. Only the filtered report
has `_denoised` in its name. Processing time includes `filter_s` and excludes
decoding and model loading. A new sweep with the same settings overwrites
those reports, so use another report directory when changing levels.

For a recorded background, append `--background path/to/noise.wav` to both
commands. Use a noise-only recording at least as long as the longest clip.
The benchmark takes the first clip-length portion and scales it using whole-clip
RMS. SNR is relative to the original recording, including existing noise and
pauses. These levels do not represent measured warehouse sound pressure.

## Automotive dictionary and T6 comparison

Add `--dictionary` to transcription or benchmarking for Faster Whisper hotwords.
Edit `config/automotive_terms.json` to adjust the vocabulary. Only the terms
are supplied to Whisper. The review map flags possible mishearings after
decoding without substituting text. Check flagged phrases against audio.
Repeated values such as “15, not 15” also trigger review. Flags cannot catch
every wrong unit or number. Check critical measurements even when flags are blank.

Run from the repository root in PowerShell. The loop writes four reports to
a separate T6 folder. Repeating the loop replaces those reports.

```powershell
$folder = 'src/speech_recognition/recordings/t5'
.\.venv\Scripts\python.exe src/speech_recognition/transcribe.py "$folder/workshop_t5_50cm.mp4" --model small.en --vad --dictionary
foreach ($model in 'small.en','medium.en') {
    .\.venv\Scripts\python.exe src/speech_recognition/benchmark.py $folder --model $model --vad --report-dir "$folder/benchmarks/t6"
    .\.venv\Scripts\python.exe src/speech_recognition/benchmark.py $folder --model $model --vad --report-dir "$folder/benchmarks/t6" --dictionary
}
```

Dictionary outputs use a `_dictionary` suffix. The segment CSV adds
`raw_text` and `review_flags` while the timed word CSV keeps its three columns.
Transcription checks each segment independently, so phrases across boundaries
can be missed. Benchmark reports check the full text and list missed keywords.
Raw text is the model output for that configuration. Compare both runs to
identify errors introduced by prompting.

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
