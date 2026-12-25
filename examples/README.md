# Examples

**1step Arc Mini, Full and Large:** [`c/examples/at2_live.c`](../c/examples/at2_live.c) (live audio in C) and the recipes in the
[developer guide](../docs/v2/README.md#pick-your-use-case). The clip and names list below work with every model.

**Previous generation** ([Arc v1](../docs/V1.md)): the Python scripts below.

| file | what |
|---|---|
| [`quickstart.py`](quickstart.py) | Arc Mini (or full) offline and live on the bundled clip: transcript, names, numbers, events |
| [`quickstart_space.py`](quickstart_space.py) | Arc Transcriber Space offline and streaming (`pip install "arc-transcriber[space] @ ..."`) |
| [`cloud_asr.py`](cloud_asr.py) | Arc with a cloud recogniser's words (`[integrations]` extra and a provider key) |
| `example_synth.wav` | synthetic basketball commentary with fictional names (16 kHz mono) |
| `example_names.txt`, `example_names.json` | its names list, in both formats |
| `example_synth.json` | the clip's script: lines, voices and timings it was synthesised from |

```bash
python examples/quickstart.py
arc-transcribe examples/example_synth.wav --domain nba --names examples/example_names.txt
```
