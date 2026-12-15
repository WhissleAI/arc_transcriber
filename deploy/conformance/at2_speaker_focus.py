#!/usr/bin/env python3
"""speaker_focus checks against a running arc-serve on an Arc Transcriber v2 model (no dependencies).

    python3 deploy/conformance/at2_speaker_focus.py http://127.0.0.1:8090 [examples/example_synth.wav]

- default-off: a request without speaker_focus and one with speaker_focus=off give the same bytes (verbose_json, json;
  wall_ms aside), and so does a realtime session's finals;
- a synthetic two-talker clip (the example's first 7 s, then a stretch of its own later audio 24 dB under, then its
  next 7 s): with speaker_focus=main the quiet stretch's words are dropped (ignore) or kept and marked "background"
  (retain), and the main talker's words stay;
- validation: speaker_focus=enrolled and unknown values are 400s; realtime session.update switches focus mid-session.
"""
import json, os, struct, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import http_client as H  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + ("" if ok else f"  ({detail})"))
    if not ok:
        FAILS.append(name)


def read_wav(path):
    b = open(path, "rb").read()
    i, fmt, data = 12, None, None
    while i + 8 <= len(b):
        cid, n = b[i:i + 4], struct.unpack("<I", b[i + 4:i + 8])[0]
        if cid == b"fmt ":
            fmt = struct.unpack("<HHIIHH", b[i + 8:i + 24])
        elif cid == b"data":
            data = b[i + 8:i + 8 + n]
        i += 8 + n + (n & 1)
    assert fmt and fmt[0] == 1 and fmt[1] == 1 and fmt[2] == 16000 and fmt[5] == 16, "16 kHz mono PCM16 WAV"
    return list(struct.unpack(f"<{len(data) // 2}h", data))


def wav_bytes(s):
    d = struct.pack(f"<{len(s)}h", *s)
    return b"RIFF" + struct.pack("<I", 36 + len(d)) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, 16000, 32000, 2, 16) + b"data" + struct.pack("<I", len(d)) + d


def transcribe(url, wav, **fields):
    f = {"model": "at2", "hindi": "off", **{k: str(v) for k, v in fields.items()}}
    r = H.post_multipart(url, "/v1/audio/transcriptions", f, {"file": ("a.wav", wav, "audio/wav")})
    return r.status, r.json()


def strip(j):
    j = dict(j)
    j.pop("wall_ms", None)
    return json.dumps(j, sort_keys=True)


def realtime(url, wav_samples, query="", updates=()):
    ws = H.WS(url, "/v1/realtime?hindi=off" + query)
    created = ws.recv_json()
    pcm = struct.pack(f"<{len(wav_samples)}h", *wav_samples)
    step = 3200 * 2
    upd = dict(updates)   # byte offset -> session.update payload
    for i in range(0, len(pcm), step):
        for off in [o for o in upd if i <= o < i + step]:
            ws.send_json({"type": "session.update", "session": upd.pop(off)})
        ws.send(pcm[i:i + step], binary=True)
    ws.send_json({"type": "input_audio_buffer.finish"})
    msgs, t0 = [], time.time()
    while time.time() - t0 < 600:
        m = ws.recv_json()
        if m is None:
            break
        msgs.append(m)
        if m["type"] == "session.closed":
            break
    ws.close()
    return created, msgs


def main():
    url = sys.argv[1].rstrip("/")
    clip = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(__file__), "..", "..", "examples", "example_synth.wav")
    s = read_wav(clip)
    wav = open(clip, "rb").read()

    # default-off: identical bytes
    for fmt in ("verbose_json", "json"):
        a = transcribe(url, wav, response_format=fmt)[1]
        b = transcribe(url, wav, response_format=fmt, speaker_focus="off")[1]
        check(f"default == speaker_focus=off ({fmt})", strip(a) == strip(b))
        check(f"no speaker_focus fields when off ({fmt})", "speaker_focus" not in a and all("focus" not in w for w in a.get("words", [])))
    _, m0 = realtime(url, s)
    _, m1 = realtime(url, s, "&speaker_focus=off")
    f0 = [m["text"] for m in m0 if m["type"] == "transcript.final"]
    f1 = [m["text"] for m in m1 if m["type"] == "transcript.final"]
    check("realtime: default finals == speaker_focus=off finals", f0 == f1 and len(f0) > 0, f"{f0} vs {f1}")

    # two talkers: the main one loud, a stretch of other audio 24 dB under it in between
    g = 10 ** (-24 / 20)
    a, quiet, b = s[:7 * 16000], [int(v * g) for v in s[16 * 16000:20 * 16000]], s[7 * 16000:14 * 16000]
    mix = a + [0] * 8000 + quiet + [0] * 8000 + b
    q0, q1 = (len(a) + 8000) / 16000, (len(a) + 8000 + len(quiet)) / 16000
    mixw = wav_bytes(mix)
    base = transcribe(url, mixw, response_format="verbose_json")[1]
    inq = lambda w: q0 + 0.3 <= w["start"] <= q1 + 0.3   # noqa: E731  (RNNT times trail the audio)
    nq = sum(inq(w) for w in base["words"])
    check("two talkers: the quiet stretch is transcribed without focus", nq >= 3, f"{nq} words")
    ign = transcribe(url, mixw, response_format="verbose_json", speaker_focus="main")[1]
    check("ignore: speaker_focus echoed", ign.get("speaker_focus", {}).get("action") == "ignore", ign.get("speaker_focus"))
    nqi = sum(inq(w) for w in ign["words"])
    check("ignore: the quiet stretch's words are dropped", nqi == 0, f"{nqi} left: {[w['word'] for w in ign['words'] if inq(w)]}")
    norm = lambda w: "".join(ch for ch in w["word"].lower() if ch.isalnum())  # noqa: E731  (re-decodes may move punctuation)
    main_b = [norm(w) for w in base["words"] if not inq(w)]
    main_i = [norm(w) for w in ign["words"]]
    check("ignore: the main talker's words stay", main_i == main_b, f"{main_b} vs {main_i}")
    ret = transcribe(url, mixw, response_format="verbose_json", speaker_focus="main", speaker_focus_action="retain")[1]
    check("retain: text unchanged", ret["text"] == base["text"])
    bgw = [w for w in ret["words"] if w.get("focus") == "background"]
    check("retain: every word marked", all(w.get("focus") in ("main", "background") for w in ret["words"]) and
          all(w.get("focus") for sg in ret["segments"] for w in sg["words"]))
    check("retain: the quiet stretch's words are marked background", len(bgw) >= nq - 1 and all(inq(w) for w in bgw),
          f"{len(bgw)} background of {nq}: {[(w['word'], w['start']) for w in bgw]}")

    # validation
    for k, v in (("speaker_focus", "enrolled"), ("speaker_focus", "loud"), ("speaker_focus_action", "x"), ("speaker_focus_margin_db", "-3")):
        st, j = transcribe(url, wav, **{k: v, "speaker_focus": "main" if k != "speaker_focus" else v})
        check(f"400 on {k}={v}", st == 400 and "error" in j, f"{st} {j}")

    # realtime: switched on mid-session (before the quiet stretch), retain marks it
    cr, ms = realtime(url, mix, updates=[(int(5 * 16000) * 2, {"speaker_focus": "main", "speaker_focus_action": "retain"})])
    upd = [m for m in ms if m["type"] == "session.updated"]
    check("realtime: session.updated echoes speaker_focus", upd and upd[0].get("speaker_focus", {}).get("mode") == "main", upd)
    fw = [w for m in ms if m["type"] == "transcript.final" for w in m.get("words", [])]
    check("realtime retain: finals' words after the switch are marked", any(w.get("focus") == "background" for w in fw) and
          all(w.get("focus") == "background" for w in fw if w.get("focus") == "background" and inq(w)),
          [(w["word"], w["start"], w.get("focus")) for w in fw])
    cr, ms = realtime(url, mix, "&speaker_focus=main")
    check("realtime: session.created echoes speaker_focus", cr.get("speaker_focus", {}).get("action") == "ignore", cr)
    fw = [w for m in ms if m["type"] == "transcript.final" for w in m.get("words", [])]
    check("realtime ignore: the quiet stretch's words are mostly dropped", sum(inq(w) for w in fw) <= max(1, nq // 4),
          [(w["word"], w["start"]) for w in fw if inq(w)])

    print(f"\n{'PASS' if not FAILS else 'FAIL'}: {len(FAILS)} failed")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
