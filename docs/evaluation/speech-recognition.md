# BMW-WPI | Speech recognition and evaluation

**Phase review · 31 December 2026**

The speech prototype produces time-aligned English transcripts for later comparison
with Matthew’s visual detections. The long-term goal is to draft work process
instructions from technicians working normally, including silent actions. A reviewer
should be able to trace each proposed instruction back to the recording.

**Decision for the next trial** — Use `small.en` with Silero enabled. On the
natural-language recording it recovered “bolts” and “no noticeable movement” and
processed 28.65 seconds in 6.17 seconds. Keep `base.en` as the faster comparison.
The two available clips contain spoken scripts only. Neither demonstrates a
physical action, so this evaluation covers speech recognition only.

## What changed and why

| Stage | Change | Evidence or limitation |
|---|---|---|
| T1 | Added local Faster Whisper transcription and CSV extraction of Step, Observation, Fix and Outcome. | Only historical CSVs remain. The source audio is unavailable for rescoring. |
| T2 | Added word timestamps alongside segment transcripts. The extractor accepts the same three columns from either file. | Original segment ranges were 0–17.04 s and 7.96–19.04 s. A shared segment caused 9.08 s of overlap. |
| Timing check | Used word rows to locate spoken labels and the last word of each section. | Earlier word ranges were 0–13.96 s and 14.78–18.26 s. The latest Small + Silero run gave 0–14.06 s and 14.90–18.36 s. Both resolved the overlap. |
| Audio testing | Added reference scoring, deterministic white noise and digital silence to the benchmark. | Allows repeatable comparisons without editing the recordings. |
| Silero | Exposed Faster Whisper’s bundled Silero v6 voice activity detector through `--vad`. | Base emitted one false word per silence test without filtering and zero with filtering. |
| T3 | Added an unlabelled script about a mounting bracket, bolts and a socket. | Tests technical vocabulary without requiring the speaker to announce fields. |
| Model selection | Changed transcription to Small. Kept the benchmark default at Base. | Small improved T3 overall but lost on two noisy comparisons below. |
| Organisation | Archived earlier CSVs, separated reports from transcripts and removed a duplicate extraction call. | Both clips were transcribed again using Small + Silero. Four unit tests passed. |

## System walkthrough

1. Place a recording and its optional matching reference in the recording folder.
   Use the same filename stem, for example `trial.mp4` and `trial.reference.json`.
   Keep the source intact so future sound and vision analysis share its timeline.
2. `transcribe.py` checks the input and runs English Faster Whisper on the CPU
   with INT8 computation. With `--vad`, Silero filters non-speech before recognition.
   The default invocation leaves filtering off.
3. Read `*_transcript.csv` for phrases or `*_words.csv` for alignment. Both contain
   `start_seconds,end_seconds,text` relative to clip start. Two decimal places express
   output precision. Timing accuracy still needs independent measurement.
4. For labelled trials only, `extract_steps.py` joins the text and maps matched
   labels back to their rows. It attaches observations, fixes and outcomes to the
   preceding step. Ordinary uses of “fix” or “step” can trigger false labels.
   T3 has no step labels. A missing-label error is expected if passed to this tool.
5. `benchmark.py` separately decodes each clip to mono 16 kHz audio and transcribes
   it for each condition. It reads the reference beside the recording. It does
   not need the previously generated transcript CSVs.

### Local files

Under `src/speech_recognition/recordings/` the layout is

```text
recordings/
  workshop_labelled_t2.mp4         + matching .reference.json
  workshop_natural_t3.mp4          + matching .reference.json
  archive/                         earlier exports grouped by t1, t2 and t3
  benchmarks/                      comparison CSVs by model and VAD setting
  outputs/
    small.en_silero/               current T2 and T3 CSVs
    small.en/                      created on first unfiltered run
```

Git ignores this folder. A fresh checkout needs separate copies of the clips
and references. Keep a dated copy of reports before rerunning experiments.
The benchmark overwrites the matching report even when run without stress tests.
Transcription replaces files for the same clip and configuration.

### Reproduce from PowerShell

Run from the repository root. Use Python 3.12 and create the virtual environment
only on first setup. The initial model download requires internet access.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

For an existing environment start here.

```powershell
$python = '.\.venv\Scripts\python.exe'
$src = 'src/speech_recognition'
$rec = "$src/recordings"
& $python "$src/transcribe.py" "$rec/workshop_labelled_t2.mp4" --vad
& $python "$src/transcribe.py" "$rec/workshop_natural_t3.mp4" --vad
& $python "$src/extract_steps.py" "$rec/outputs/small.en_silero/workshop_labelled_t2_words.csv"
& $python "$src/benchmark.py" --model base.en --stress
& $python "$src/benchmark.py" --model base.en --stress --vad
& $python "$src/benchmark.py" --model small.en --stress --vad
& $python -m unittest discover -s tests
```

## Evaluation of the speech prototype

The three reports cover two source clips under five conditions each, giving
30 rows. The noise variants reuse the same speech. They are paired comparisons,
not independent samples. Noise uses a fixed seed of 42 and whole-clip RMS power.
Lower signal-to-noise ratios mean louder noise relative to speech.

**Word error rate (%)** counts substitutions, deletions and insertions divided
by the reference word count. Lower is better. The benchmark ignores case and
most punctuation. The separate change score compares against each model’s
own original transcript and cannot establish accuracy.

| Recording and condition | Base | Base + Silero | Small + Silero |
|---|---:|---:|---:|
| T2 original | 0.00 | 0.00 | 0.00 |
| T2 20 dB | 2.78 | 2.78 | 0.00 |
| T2 10 dB | 11.11 | 11.11 | 8.33 |
| T2 0 dB | 36.11 | 30.56 | 38.89 |
| T3 original | 15.79 | 15.79 | 3.95 |
| T3 20 dB | 14.47 | 14.47 | 3.95 |
| T3 10 dB | 21.05 | 21.05 | 22.37 |
| T3 0 dB | 92.11 | 80.26 | 31.58 |

T2 used the supplied 36-word reference. T3 used the planned 76-word script.
Check T3 against the actual speech before attributing all differences to the
model. Small produced “10mm” for “ten millimetre” and “you” for “we”.
The measurement is equivalent, but the scorer counts the formatting difference.
Report raw WER alongside a separately defined unit-normalised score in future.

| Original clip | Duration | Base | Base + Silero | Small + Silero |
|---|---:|---:|---:|---:|
| T2 | 19.31 s | 2.48 s | 3.16 s | 8.14 s |
| T3 | 28.65 s | 2.00 s | 2.03 s | 6.17 s |

Timing covers transcription including optional filtering, excluding model loading
and audio decoding. These are single runs. Small took roughly three times as long
as Base with Silero on T3. In return, script-relative errors fell from 12 to 3.
At 0 dB even Small missed substantial content. Human review remains important.

Silence has no reference words, so WER is undefined. Across the two synthetic
silence trials, Base produced two false words in total. Both filtered models
produced zero. The experiment did not include Small without VAD. A real pause
surrounded by speech and tools remains a separate test.

## Final evaluation plan

Before the end-to-end assessment, agree acceptance criteria with the team and
reserve unseen recordings. Record model versions, hardware and run settings.
The following checks distinguish speech quality from instruction quality.

| Question | Evidence to collect | Current status |
|---|---|---|
| Does speech generalise? | Independent verbatim references across speakers, accents, microphone distances and actual workshop noise. Report WER and critical errors in component names, quantities and negations. | Two scripted clips only |
| Does filtering discard speech? | Compare both models with and without VAD. Measure missed short phrases and false words per minute over silence and tool-only audio. | Digital silence tested |
| Can speech align with video? | Mark word and action times manually on a shared clock. Compare absolute timing errors and inspect offset and drift against Matthew’s detections. | Label overlap resolved, timing unverified |
| Can the system infer unspoken steps? | Record real actions with natural speech and silent intervals. Annotate actions separately from narration. Measure missed, extra and correctly ordered steps against reviewer annotations. | Awaiting paired evidence |
| Is the draft WPI useful? | Have reviewers trace each instruction to its source, identify unsupported actions and record correction time against manual drafting. | Awaiting integrated prototype |

**Current conclusion** — Small with Silero is a suitable candidate for the next
speech trial. The tests support moving to paired recordings. They cannot establish
whether a technician performed an action or whether generated instructions are correct.
