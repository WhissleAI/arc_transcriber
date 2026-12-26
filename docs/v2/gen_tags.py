"""Writes docs/v2/tags.md, the tag catalogue of the 1step Arc models, from a model bundle through the Python binding: every
head, its kind and labels (from the model itself) and a real example read-out (typed text, and the first 8 s of
examples/example_synth.wav when libarc has ONNX Runtime).

    make -C c shared ARC_ORT=/path/to/onnxruntime
    PYTHONPATH=bindings/python ARC_AT2_MODEL=/path/to/at2-full python docs/v2/gen_tags.py

ARC_AT2_MINI=/path/to/at2-mini also notes the heads whose labels differ in 1step Arc Mini.

Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE.
"""
import json
import os
import sys
from pathlib import Path

import arc_at2

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "tags.md"

# what each head of the v2 release is (the labels come from the model)
WHAT = {
    "ent": "entity mentions and terms: people, organizations, places, products, works, events, laws, domain terms",
    "num": "numbers by kind: count, ordinal, duration, percent, money, time of day, date, score, ...",
    "pii": "contact details and personal data: phone, email, URL, address, card / account numbers, ...",
    "tox": "toxic spans: insult / harassment, threat, sexual, profanity, toxic (any)",
    "claim_w": "the words of a factual claim",
    "pii_ask": "the utterance asks for personal data",
    "safety": "safety categories of the utterance (harassment, discrimination, sexual, illegal, ...)",
    "intent_lg": "intent, coarse taxonomy (inform, request, question, command, ...)",
    "intent_j2": "intent, conversational taxonomy (request action, request information, propose a plan, ...)",
    "intent2": "intent, the main 92-way assistant taxonomy (domain.intent); this is arc_utt.intent / Utterance.intent",
    "slurp": "intent in the SLURP benchmark's 92 labels",
    "act": "dialogue act (statement, question, command / request, opinion, ritual / procedural); arc_utt.act",
    "subject": "topic, 12 news-style subjects",
    "subject_llm": "topic, 17 labels from an LLM labelling pass (includes none / mixed)",
    "tt_informal": "the wording is informal",
    "tt_confhes": "confidence / hesitation in the wording (one score; the training labels' polarity is not recorded in tags.json)",
    "tt_sarcasm": "sarcasm",
    "claim": "the utterance makes a factual claim",
    "claim_cw": "the claim is check-worthy",
    "emo": "emotion as a distribution over neutral, happy, angry, sad, surprised",
    "dim": "dimensional emotion: arousal, dominance, valence (regression)",
    "tone": "delivery: speed, pitch, volume (regression, relative)",
    "ta_rate": "speaking-rate band",
    "ta_pitch": "pitch-range band (monotone, normal, expressive)",
    "ta_styles": "vocal styles: whisper, shout, laughing / crying / singing speech",
    "role": "speaker role (host, guest, caller, device user, play-by-play, ...)",
    "gender": "speaker gender as perceived from the voice (two label sets from two sources)",
    "syn": "synthetic (TTS) speech",
    "n_spk": "number of speakers in the utterance (1, 2, 3+)",
    "overlap": "overlapping speech in the utterance",
    "ovl_speech": "overlapping speech (a second source's labels)",
    "pausing": "pausing style (normal, frequent)",
    "vm": "voice measures (regression): words / s, voiced fraction, pauses, F0, loudness, jitter, shimmer, HNR",
    "events": "sound and channel events per 80 ms frame (music, silence, horn, whistle, crowd, telephone, ...)",
    "ast": "per-second sound classes, numbered 0-30 (tags.json carries no class names for this head)",
    "splice": "an audio splice point in the frame",
    "chg": "a speaker change in the frame",
    "usafe": "utterance safety: scam cues, personal-data requests and leaks, threats, self-harm, jailbreaks, ...",
    "uchild": "child-safety cues",
    "sim_dist": "how far the speaker is from the microphone (near, mid, far)",
    "sim_drr": "direct-to-reverberant ratio, in bands",
    "sim_drr_db": "direct-to-reverberant ratio in dB (regression)",
    "sim_t60": "reverberation time, in bands",
    "sim_room": "room size (small, office, meeting, hall)",
    "sim_far": "far-field speech",
    "sim_nint": "number of interfering sources (0, 1, 2, 3+)",
    "sim_ovl": "share of the utterance that overlaps with an interferer, in bands",
    "sim_reldist": "the interferer's distance relative to the speaker (nearer, similar, farther)",
    "sim_ovl_f": "overlap with an interferer in the frame",
    "sim_dom_f": "which source dominates the frame (target, interferer, both, none)",
    "speech_stutter": "stuttering events (a research signal, not a diagnosis)",
    "turn_taking": "backchannels and the onset of an interruption (a research signal)",
}

KIND = {
    "word": ("per word", "softmax over the labels per word; spans are runs of one non-<none> argmax label, span p = the "
             "mean probability of that label over the span"),
    "wbin": ("per word", "sigmoid per word; spans are runs >= 0.5"),
    "cls": ("utterance", "softmax over the labels; the label is the argmax, label_p its probability"),
    "soft": ("utterance", "a distribution (softmax) over the labels: read it as shares, not as a decision"),
    "soft_mb": ("utterance", "an independent sigmoid per label (several can be high)"),
    "mbin": ("utterance", "an independent sigmoid per label"),
    "bin": ("utterance", "one sigmoid: the probability the property holds"),
    "reg": ("utterance", "values in the label's units (de-normalised regression), not probabilities"),
    "frame": ("per 80 ms frame", "sigmoid per label per frame; events are runs of frames >= 0.5 (Result.events)"),
    "sec": ("per second", "sigmoid of the per-second mean logit, per label"),
    "fbin": ("per 80 ms frame", "one sigmoid per frame"),
}

AUDIO_ONLY = {"dim", "tone", "ta_rate", "ta_pitch", "ta_styles", "gender", "syn", "n_spk", "overlap", "ovl_speech",
              "pausing", "vm", "sim_dist", "sim_drr", "sim_drr_db", "sim_t60", "sim_room", "sim_far", "sim_nint", "sim_ovl",
              "sim_reldist", "speech_stutter"}
TEXTS = ["call Jabari Smith", "send forty five dollars to Maria Lopez at maria at example dot com",
         "remind me at five thirty pm to pay the rent", "what's the weather in Chicago tomorrow"]


def fmt_p(x):
    return f"{x:.2f}"


def example(name, kind, res_list):
    """a short read-out of head `name` over (source, Result) pairs"""
    lines = []
    for src, r in res_list:
        u = r.utterance
        h = u.heads.get(name)
        if h is None or h.p.size == 0:
            continue
        if kind in ("word", "wbin"):
            spans = [t for t in u.tags if (kind == "wbin" and t.tag == "claim") or (kind == "word" and t.tag in h.labels)]
            lab = "; ".join(f'"{t.text}" -> `{t.tag}`' for t in spans[:4]) or "no span"
            lines.append(f'{src}: {lab}')
        elif kind == "cls":
            lines.append(f"{src}: `{h.label}` ({fmt_p(h.label_p)})")
        elif kind in ("soft", "soft_mb", "mbin"):
            lines.append(f"{src}: " + ", ".join(f"`{l.label}` {fmt_p(l.p)}" for l in h.top(3)))
        elif kind == "bin":
            lines.append(f"{src}: p = {fmt_p(float(h.p[0, 0]))}")
        elif kind == "reg":
            vals = ", ".join(f"{h.labels[i]} {float(h.p[0, i]):.3g}" for i in range(min(6, len(h.labels))))
            lines.append(f"{src}: {vals}{' ...' if len(h.labels) > 6 else ''}")
        elif kind == "frame" and name == "events":
            ev = [e for e in r.events]
            lines.append(f"{src}: " + (", ".join(f"`{e.label}` {e.start:.2f}-{e.end:.2f} s ({fmt_p(e.p)})" for e in ev[:4]) or "no event >= 0.5"))
        elif kind in ("sec", "fbin", "frame"):
            row = h.p[0]
            idx = row.argsort()[::-1][:3]
            lines.append(f"{src}: first {'second' if kind == 'sec' else 'frame'}: " +
                         ", ".join(f"`{h.labels[i]}` {fmt_p(float(row[i]))}" for i in idx))
        if len(lines) >= 2:
            break
    return lines


def main():
    model = os.environ.get("ARC_AT2_MODEL") or (sys.argv[1] if len(sys.argv) > 1 else None)
    if not model:
        sys.exit("set ARC_AT2_MODEL (a v2 bundle folder or registry name)")
    m = arc_at2.Model(model)
    info = m.info
    cat = m.catalog()
    mini = {}   # head -> (its labels in 1step Arc Mini not in this bundle, this bundle's labels not in Mini)
    if os.environ.get("ARC_AT2_MINI"):
        with open(Path(os.environ["ARC_AT2_MINI"]) / "tags" / "tags.json", encoding="utf-8") as f:
            ml = {h["name"]: h["labels"] for h in json.load(f)["heads"]}
        for h in cat:
            more, less = [l for l in ml[h.name] if l not in h.labels], [l for l in h.labels if l not in ml[h.name]]
            if more or less:
                mini[h.name] = (more, less, len(ml[h.name]))
    res = [(f'text "{t}"', m.tag_text(t)) for t in TEXTS]
    audio = []
    if arc_at2.backend() != "none":
        x = arc_at2.read_wav(ROOT / "examples" / "example_synth.wav")[: 8 * 16000]
        audio = [("audio (example_synth.wav, first 8 s)", m.transcribe(x))]
    L = []
    w = L.append
    w("# Tag catalogue for 1step Arc models")
    w("")
    w(f"Generated by `docs/v2/gen_tags.py` from the `{info.name or 'v2'}` bundle ({info.n_heads} heads, libarc "
      f"{info.libarc_version}). The labels are the model's own (`tags/tags.json`). The examples are real read-outs of "
      "this bundle; they are not curated, and some are wrong.")
    w("")
    w("1step Arc Mini and Full have all of these heads. 1step Arc Large has the first 39, up to `uchild`. The `sim_*` heads "
      "were trained on simulated rooms. The safety, toxicity and child-safety heads are signals for a person to review, "
      "not moderation decisions.")
    w("")
    w("## Where each head shows up")
    w("")
    w("- **Every head**: `arc_utt_heads(r, i, &heads)` in C, or `Utterance.heads[name]` in Python (a `Head` with `labels`, `p` "
      "of shape (rows, labels), and `label` / `label_p` for `cls` heads).")
    w("- **Word heads `ent`, `num`, `pii`, `tox` and `claim_w`**: these also become `arc_utt.tags` / `Utterance.tags` "
      "(spans with their labels, in that head order; `claim_w` spans are labelled `claim`). Each word gets "
      "`arc_word.tag` / `Word.tag`, the first span over it.")
    w("- **`intent2` and `act`**: these become `arc_utt.intent` / `.act` (`Utterance.intent` / `.act`). An `act` of `<none>` is "
      "left empty.")
    w("- **`events`**: these become `arc_result.events` / `Result.events`. Only the audio path has them.")
    w("- **Names**: `ent` spans of a name type (person, organization, place, team, product, event, law, work and the "
      "space kinds; at most 8 words) are linked to the list from `set_names`. They come back as `arc_result.names` / "
      "`Result.names` with a `state` (`linked`, `not_in_list` or `abstain`) and a `p`.")
    w("- **Text path vs audio path**: typed text (`tag_text`) has no audio frames, so the per-frame and per-second heads (`" + "`, "
      "`".join(h.name for h in cat if h.kind in ("frame", "sec", "fbin")) + "`) are absent. The voice-judged heads (`" + "`, `".join(sorted(AUDIO_ONLY)) + "`) are present but carry no "
      "information on typed text.")
    w("- **Choosing heads**: `arc_at2_config.heads` / `Model(heads=[...])` limits the heads that are computed and "
      "reported. See [recipes](README.md#pick-your-use-case).")
    w("")
    w("## What a confidence means")
    w("")
    w("1step Arc Full and Large ship `calibration.json` with calibrated heads. The one of 1step Arc Mini only switches its "
      "sound events off by default; its other numbers are uncalibrated. Without calibration, the numbers are the "
      "model's raw output: softmax or sigmoid probabilities, or regression values for `reg` heads. A raw 0.8 does not mean "
      "right 80 % of the time. Typed text in particular is out of distribution: the model was trained on ASR transcripts, so "
      "casing, digits and punctuation in typed text shift the scores. With `calibration.json`, libarc "
      "temperature-scales the probabilities and applies per-label thresholds fitted on the dev split; heads it cannot "
      "validate are switched off, and abstaining from low-confidence utterance labels is opt-in "
      "(`arc_at2_config.abstain`). The live `partial_tags` also go through a display policy that keeps tags and chips "
      "steady while someone is speaking. See [the calibration doc](../../c/docs/at2_calibration.md). Without the file, "
      "pick thresholds on your own data, per head and per label, rather than trusting 0.5.")
    w("")
    w("| kind | rows | the numbers |")
    w("|---|---|---|")
    for k, (rows, what) in KIND.items():
        w(f"| `{k}` | {rows} | {what} |")
    w("")
    w("## Heads")
    w("")
    w("| head | kind | labels | what |")
    w("|---|---|---|---|")
    for h in cat:
        w(f"| [`{h.name}`](#{h.name}) | `{h.kind}` | {len(h.labels)}{f' (Mini: {mini[h.name][2]})' if h.name in mini else ''} | {WHAT.get(h.name, '')} |")
    w("")
    for h in cat:
        w(f"### {h.name}")
        w("")
        what = WHAT.get(h.name, "").removesuffix(", ...")
        w(f"{what[:1].upper()}{what[1:]}. Kind `{h.kind}` ({KIND.get(h.kind, ('', ''))[0]}): {KIND.get(h.kind, ('', ''))[1]}."
          + (" Voice-judged: meaningful on audio only." if h.name in AUDIO_ONLY else "")
          + (" Audio only (absent on typed text)." if h.kind in ("frame", "sec", "fbin") else ""))
        w("")
        ex = example(h.name, h.kind, audio if (h.name in AUDIO_ONLY or h.kind in ("frame", "sec", "fbin")) else (res + audio))
        if ex:
            w("Example read-out:")
            w("")
            for e in ex:
                w(f"- {e}")
            w("")
        labels = [l for l in h.labels]
        shown = ", ".join(f"`{l}`" for l in labels)
        if len(labels) > 40:
            w(f"<details><summary>{len(labels)} labels</summary>")
            w("")
            w(shown)
            w("")
            w("</details>")
        else:
            w(f"Labels: {shown}")
        if h.name in mini:
            more, less, _ = mini[h.name]
            w("")
            w("1step Arc Mini " + " and ".join((["also has " + ", ".join(f"`{l}`" for l in more)] if more else []) +
                                              (["lacks " + ", ".join(f"`{l}`" for l in less)] if less else [])) + ".")
        w("")
    OUT.write_text("\n".join(L) + "\n")
    print(f"wrote {OUT} ({len(cat)} heads)")


if __name__ == "__main__":
    main()
