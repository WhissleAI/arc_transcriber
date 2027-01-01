# Add-on heads (1step Mini library)

Small heads that give 1step Mini one more job each. They do not change the model: take the ones you need.
All are test versions (Voice style and Everyday sounds 0.2, the others as marked below), non-commercial (CC BY-NC 4.0 and the Whissle terms). The files are on the gated model repo
[WhissleAI/1step-omni-tagger](https://huggingface.co/WhissleAI/1step-omni-tagger) under `heads/` (accept the terms once, then `hf auth login`).

| Head | What it names | Files | How to run |
|---|---|---|---|
| Voice style | whisper, singing, laughing | `at2-heads-voice` | C, Python, `arc-heads` |
| Everyday sounds | cough, sneeze, throat clearing, alarm, applause, cheering, horn, laughter, phone ringing, siren, typing, whistle | `at2-heads-voice` | C, Python, `arc-heads` |
| Stuttering | speech that sounds stuttered (3-second pieces) | `at2-heads-voice` | C, Python, `arc-heads` |
| Asks for private details | a turn or message asking for a password, code or private detail (words only) | `at2-head-private-request` | `run.py` in the download |
| Page details | what was filled in on a form, and which of it is private | `at2-head-page-details` | Python (`run.py` in the folder) |

## Voice style, Everyday sounds and Stuttering

They hear the sound by itself (their own first layers of Mini, `voice.onnx`), so they run beside any transcript model, or alone.
Voice style reads 4-second pieces, Everyday sounds 10-second pieces, Stuttering 3-second pieces. 16 kHz mono audio.

```sh
scripts/fetch_model.sh at2-heads-voice
make -C c ARC_ORT=/path/to/onnxruntime          # the heads need the ONNX Runtime build
c/build/nft2/arc-heads ~/.cache/arc/at2-heads-voice recording.wav         # marks
c/build/nft2/arc-heads ~/.cache/arc/at2-heads-voice recording.wav --all   # every chance
```

```python
import arc_at2                                   # make -C c shared ARC_ORT=/path/to/onnxruntime
with arc_at2.Heads("at2-heads-voice") as h:
    for m in h.listen("recording.wav"):
        print(m.start, m.end, m.head, m.tag, round(m.p, 2))
```

In C: `arc_heads_open`, `arc_heads_listen`, `arc_heads_close` ([arc.h](../c/include/arc.h), "Add-on heads"). For live sound, call
`arc_heads_listen` every few seconds on the last 10 seconds, as the [demo](https://1step.whissle.ai) does.

**How far to trust them.** Voice style and Everyday sounds are version 0.2. Measured on recordings the heads never heard, by running the
download's own program on each clip:

| Mark | Marks that are right | Found |
|---|---|---|
| Whisper | 100% | 98% |
| Singing | 92% | 100% |
| Laughing | 94% | 34% |

It found 88% of the laughs in recordings like those it learned from, and 9% of the laughs in another set. Everyday sounds are often missed:
each is found 12% to 66% of the time (alarms least), and 70% to 100% of its marks are right. Use a mark as a hint, never as an alarm, and not
for safety or emergency use. These were research recordings, not real calls. On ordinary reading, laughter is still marked on 0.8% of
10-second pieces and a sneeze on 0.4%. The measured numbers per mark are in the folder's `README.md`.

*31 December 2026: version 0.1 did worse than its first published figures said, because those were measured on inputs the download does not
produce. Version 0.2 was retrained on the inputs it does produce. Fetch it again with `scripts/fetch_model.sh at2-heads-voice`.*

Stuttering is not a diagnosis. On podcast shows left out of training, 80% to 92% of its marks were right and it found
36% to 51% of stuttered pieces; under 1% of ordinary reading was marked.

## Page details

```sh
scripts/fetch_model.sh at2-head-page-details
cd ~/.cache/arc/at2-head-page-details
pip install numpy onnxruntime opencv-python-headless pillow pypdfium2
python run.py form.pdf
```

It reads the page with PP-OCRv6 small and does not need Mini. It is for US forms and simple label-and-value documents;
a person must check every page. It has no C API: the page reader around it is Python.

## Asks for private details

`sh scripts/fetch_model.sh at2-head-private-request`, then `python run.py "what is your date of birth and social security number"` in the folder it prints
(needs numpy, onnxruntime, sentencepiece). Test version 0.1: on 642 test lines 91% of its marks were right and it found 55%. It scores below
Roblox PII classifier v2 (AP 0.81 against 0.92) and it misses some plain cases such as "can you read me the six digit code we just sent you".
