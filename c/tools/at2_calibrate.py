"""Post-hoc calibration of the Arc Transcriber v2 tag heads (calibration.json for libarc; c/docs/at2_calibration.md),
from tools/dump_at2_calib.py logit dumps. numpy only.

  python tools/at2_calibrate.py fit  --dump DEV_DIR --out calibration.json [--report dev_report.json]
  python tools/at2_calibrate.py eval --dump TEST_DIR --calib calibration.json --out test_report.json [--no_abstain]

fit (dev only): per head and per path (audio = model's own words + encoder frames, text = gold words only):
  * temperature T minimising NLL (softmax heads: CE vs gold class / soft target; sigmoid heads: BCE);
  * decision rule on the calibrated probabilities:
      word  : tag class c* = argmax_{c>=1} p_c only if p_c* >= threshold (max token F1, micro over non-none classes)
      wbin / bin / soft_mb : p >= threshold (max F1 of the positive class)
      cls / soft : show the argmax only if p_max >= threshold (abstain), threshold max macro-F1 (abstain = no prediction)
      mbin (safety) and tox : precision target (0.8); a label / head stays OFF unless dev reaches it with enough support
  * dev metrics before (raw argmax / 0.5) and after.
eval: the same metrics + ECE (15 bins) / reliability before and after, on a dump never used for fitting.
"""
import argparse, json, pickle, time

import numpy as np

WORD = ("word",)
SIG = ("wbin", "bin", "mbin", "soft_mb")
SMX = ("word", "cls", "soft")
TGRID = np.exp(np.linspace(np.log(0.05), np.log(20.0), 241))
THR = np.round(np.arange(0.02, 0.99, 0.01), 2)
TARGET_P = 0.8
MIN_POS_PRECISION = 20     # a precision-target label needs >= this many dev positives to be validated
MIN_F1 = 0.05             # a thresholded binary head / label whose best dev F1 is below this stays off
MIN_N_ABSTAIN = 200        # cls / soft heads with fewer labelled dev items get no abstain threshold
TOX_PROXY = ("SAFETY_TOXIC", "SAFETY_PROFANITY", "SAFETY_HARASSMENT")


def softmax(x, T=1.0):
    z = x / T
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def sigmoid(x, T=1.0):
    return 1.0 / (1.0 + np.exp(-np.clip(x / T, -60, 60)))


# ------------------------------------------------------------------ data
def load(dump, path):
    d = pickle.load(open(f"{dump}/{path}.pkl", "rb"))
    return d


def collect(d, head, kind):
    """-> dict with logits / gold / mask for the labelled rows of a head (word heads: labelled words)"""
    L, G, M = [], [], []
    for x in d["items"]:
        e = x["h"].get(head)
        if e is None or "g" not in e:
            continue
        if kind in ("word", "wbin"):
            mm = e["m"] > 0
            if not mm.any():
                continue
            L.append(e["lg"].astype(np.float32)[mm]); G.append(e["g"][mm])
        else:
            L.append(e["lg"][None].astype(np.float32)); G.append(np.asarray(e["g"], np.float32)[None]); M.append(np.asarray(e["m"], np.float32).reshape(1, -1))
    if not L:
        return None
    o = dict(lg=np.concatenate(L), g=np.concatenate(G))
    if M:
        o["m"] = np.concatenate(M)
    if kind in ("bin", "wbin"):
        o = {k: v.reshape(-1) for k, v in o.items()}
    elif kind == "soft_mb" and "m" in o:
        o["m"] = np.broadcast_to(o["m"][:, :1], o["lg"].shape).copy()
    return o


# ------------------------------------------------------------------ temperature
def nll(kind, lg, g, T, m=None):
    if kind in ("word", "cls"):
        p = softmax(lg, T)
        return -np.mean(np.log(np.clip(p[np.arange(len(g)), g.astype(int)], 1e-12, 1)))
    if kind == "soft":
        p = softmax(lg, T)
        return -np.mean((g * np.log(np.clip(p, 1e-12, 1))).sum(-1))
    p = np.clip(sigmoid(lg, T), 1e-7, 1 - 1e-7)
    y = (g >= 0.5).astype(np.float32) if kind != "soft_mb" else g
    ll = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    if m is not None:
        return float((ll * m).sum() / max(m.sum(), 1))
    return float(ll.mean())


def fit_T(kind, lg, g, m=None):
    v = [nll(kind, lg, g, T, m) for T in TGRID]
    i = int(np.argmin(v))
    lo, hi = TGRID[max(i - 1, 0)], TGRID[min(i + 1, len(TGRID) - 1)]
    for _ in range(40):   # golden section on the bracket
        a = hi - (hi - lo) * 0.618; b = lo + (hi - lo) * 0.618
        if nll(kind, lg, g, a, m) < nll(kind, lg, g, b, m):
            hi = b
        else:
            lo = a
    T = 0.5 * (lo + hi)
    return float(T), float(nll(kind, lg, g, 1.0, m)), float(nll(kind, lg, g, T, m))


# ------------------------------------------------------------------ metrics
def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def word_pred(p, thr):
    """p [N, n] calibrated; class 0 = none"""
    c = 1 + p[:, 1:].argmax(1)
    pc = p[np.arange(len(p)), c]
    return np.where(pc >= thr, c, 0)


def word_f1(pred, g):
    tp = int(((pred == g) & (g > 0)).sum()); fp = int(((pred > 0) & (pred != g)).sum()); fn = int(((g > 0) & (pred != g)).sum())
    return prf(tp, fp, fn)


def macro_f1(pred, g, classes):
    """pred -1 = abstain"""
    f = []
    for c in classes:
        tp = int(((pred == c) & (g == c)).sum()); fp = int(((pred == c) & (g != c)).sum()); fn = int(((g == c) & (pred != c)).sum())
        f.append(prf(tp, fp, fn)[2])
    return float(np.mean(f)) if f else 0.0


def bin_f1(p, y, thr):
    pr = p >= thr
    tp = int((pr & y).sum()); fp = int((pr & ~y).sum()); fn = int((~pr & y).sum())
    return prf(tp, fp, fn)


def ece(conf, correct, bins=15):
    conf = np.asarray(conf, np.float64); correct = np.asarray(correct, np.float64)
    if not len(conf):
        return None, []
    e = 0.0; rel = []
    edges = np.linspace(0, 1, bins + 1)
    for i in range(bins):
        sel = (conf > edges[i]) & (conf <= edges[i + 1]) if i else (conf >= 0) & (conf <= edges[1])
        n = int(sel.sum())
        if not n:
            continue
        a, c = float(correct[sel].mean()), float(conf[sel].mean())
        e += n / len(conf) * abs(a - c)
        rel.append([round(float(edges[i]), 3), round(float(edges[i + 1]), 3), n, round(c, 4), round(a, 4)])
    return round(e, 4), rel


def calib_quality(kind, lg, g, T, m=None):
    """ECE: softmax heads -> top-1 confidence vs correct; sigmoid heads -> p vs label over (labelled) cells"""
    if kind in SMX:
        p = softmax(lg, T)
        gg = g.argmax(-1) if kind == "soft" else g.astype(int)
        return ece(p.max(-1), p.argmax(-1) == gg)
    p = sigmoid(lg, T)
    y = g >= 0.5
    if m is not None:
        sel = m > 0
        p, y = p[sel], y[sel]
    return ece(p.ravel(), y.ravel())


# ------------------------------------------------------------------ per-head fit / eval
def head_eval(kind, data, T, rule, vocab=None):
    """metrics of a head under (T, rule); rule None = raw (T 1, argmax / 0.5)"""
    lg, g = data["lg"], data["g"]
    out = {}
    if kind == "word":
        p = softmax(lg, T)
        thr = rule["threshold"] if rule and not rule.get("off") else (1.01 if rule and rule.get("off") else None)
        pred = p.argmax(1) if thr is None else word_pred(p, thr)
        P, R, F = word_f1(pred, g.astype(int))
        out.update(precision=round(P, 4), recall=round(R, 4), f1=round(F, 4), n_words=int(len(g)), n_pos=int((g > 0).sum()),
                   n_tagged=int((pred > 0).sum()))
    elif kind in ("cls", "soft"):
        p = softmax(lg, T)
        gg = g.argmax(-1) if kind == "soft" else g.astype(int).ravel()
        pred = p.argmax(1)
        if rule and rule.get("threshold") is not None:
            pred = np.where(p.max(1) >= rule["threshold"], pred, -1)
        classes = sorted(set(gg.tolist()))
        out.update(macro_f1=round(macro_f1(pred, gg, classes), 4), acc_shown=round(float((pred == gg)[pred >= 0].mean()) if (pred >= 0).any() else 0, 4),
                   coverage=round(float((pred >= 0).mean()), 4), n=int(len(gg)))
    elif kind in ("bin", "wbin", "soft_mb"):
        p = sigmoid(lg, T)
        y = g >= 0.5
        if kind == "soft_mb":
            m = data["m"] > 0 if "m" in data else np.ones_like(y, bool)
            out["per_label"] = {}
            for c in range(p.shape[1]):
                sel = m[:, c] if m.ndim == 2 else m.ravel()
                thr = (rule["thresholds"][c] if rule else 0.5)
                P, R, F = bin_f1(p[sel, c], y[sel, c], thr)
                out["per_label"][str(c)] = dict(precision=round(P, 4), recall=round(R, 4), f1=round(F, 4), n_pos=int(y[sel, c].sum()), n=int(sel.sum()))
            out["mean_f1"] = round(float(np.mean([v["f1"] for v in out["per_label"].values()])), 4)
        else:
            p, y = p.ravel(), y.ravel()
            thr = rule["threshold"] if rule else 0.5
            P, R, F = bin_f1(p, y, thr)
            out.update(precision=round(P, 4), recall=round(R, 4), f1=round(F, 4), n=int(len(y)), n_pos=int(y.sum()))
    elif kind == "mbin":
        p = sigmoid(lg, T); y = g >= 0.5; m = data["m"] > 0
        out["per_label"] = {}
        for c in range(p.shape[1]):
            sel = m[:, c]
            if not sel.any():
                continue
            thr = rule["thresholds"][c] if rule else 0.5
            P, R, F = bin_f1(p[sel, c], y[sel, c], thr)
            nm = vocab[c] if vocab else str(c)
            out["per_label"][nm] = dict(precision=round(P, 4), recall=round(R, 4), f1=round(F, 4), n_pos=int(y[sel, c].sum()),
                                        n=int(sel.sum()), n_flagged=int((p[sel, c] >= thr).sum()))
    return out


def fit_head(kind, data, vocab=None):
    lg, g = data["lg"], data["g"]
    m = data.get("m")
    T, nll0, nll1 = fit_T(kind, lg, g, m if kind in ("mbin", "soft_mb") else None)
    rule = {"T": round(T, 4), "nll_raw": round(nll0, 4), "nll_cal": round(nll1, 4)}
    if kind == "word":
        p = softmax(lg, T)
        best = max(THR, key=lambda t: word_f1(word_pred(p, t), g.astype(int))[2])
        rule["threshold"] = float(best)
    elif kind in ("cls", "soft"):
        p = softmax(lg, T)
        gg = g.argmax(-1) if kind == "soft" else g.astype(int).ravel()
        classes = sorted(set(gg.tolist()))
        if len(gg) < MIN_N_ABSTAIN:
            rule["threshold"] = 0.0
            rule["note"] = f"{len(gg)} labelled dev items < {MIN_N_ABSTAIN}: no abstain threshold"
        else:
            def sc(t):
                pr = np.where(p.max(1) >= t, p.argmax(1), -1)
                return macro_f1(pr, gg, classes)
            cands = [0.0] + [float(t) for t in THR]
            rule["threshold"] = max(cands, key=lambda t: (round(sc(t), 4), -t))   # ties -> the lower threshold
    elif kind in ("bin", "wbin"):
        p = sigmoid(lg, T).ravel(); y = (g >= 0.5).ravel()
        if y.sum() < 5:
            rule["off"] = True; rule["threshold"] = 1.01; rule["note"] = f"{int(y.sum())} dev positives: off"
            rule["T"] = 1.0   # a temperature fitted on one class only is degenerate
        else:
            t = float(max(THR, key=lambda t: bin_f1(p, y, t)[2]))
            if bin_f1(p, y, t)[2] < MIN_F1:
                rule["off"] = True; rule["threshold"] = 1.01; rule["note"] = f"best dev F1 {bin_f1(p, y, t)[2]:.3f} < {MIN_F1}: off"
            else:
                rule["threshold"] = t
    elif kind == "soft_mb":
        p = sigmoid(lg, T); y = g >= 0.5
        mm = (m > 0) if m is not None else np.ones_like(y, bool)
        th = []
        for c in range(p.shape[1]):
            sel = mm[:, c] if mm.ndim == 2 else mm.ravel()
            if y[sel, c].sum() < 5:
                th.append(1.01)
            else:
                t = float(max(THR, key=lambda t: bin_f1(p[sel, c], y[sel, c], t)[2]))
                th.append(t if bin_f1(p[sel, c], y[sel, c], t)[2] >= MIN_F1 else 1.01)
        rule["thresholds"] = th
    elif kind == "mbin":   # safety: precision target per label
        p = sigmoid(lg, T); y = g >= 0.5; mm = m > 0
        th, notes = [], {}
        for c in range(p.shape[1]):
            sel = mm[:, c]
            npos = int(y[sel, c].sum())
            nm = vocab[c] if vocab else str(c)
            if npos < MIN_POS_PRECISION:
                th.append(1.01); notes[nm] = f"off: {npos} dev positives < {MIN_POS_PRECISION}, precision {TARGET_P} cannot be validated"
                continue
            ok = [t for t in THR if (p[sel, c] >= t).sum() >= 10 and bin_f1(p[sel, c], y[sel, c], t)[0] >= TARGET_P]
            if not ok:
                th.append(1.01); notes[nm] = f"off: no threshold reaches precision {TARGET_P} on dev"
            else:
                t = min(ok); th.append(float(t)); notes[nm] = f"on at {t}"
        rule["thresholds"] = th; rule["notes"] = notes
    return rule


def tox_proxy(d, T_tox=None):
    """tox has no dev labels: utterance-level proxy. Positive utterance = safety TOXIC / PROFANITY / HARASSMENT gold
    positive; negative = all three labelled negative. An utterance is flagged when any word gets a tox tag (calibrated
    p >= t). Precision target 0.8; also the share of words in negative utterances that would be tagged (benign FP rate)."""
    V = d["vocab"]["safety"]
    ix = [V.index(k) for k in TOX_PROXY]
    rows = []
    for x in d["items"]:
        s, t = x["h"].get("safety"), x["h"].get("tox")
        if s is None or "g" not in s or t is None:
            continue
        if not all(s["m"][j] > 0 for j in ix):
            continue
        pos = any(s["g"][j] >= 0.5 for j in ix)
        rows.append((pos, t["lg"].astype(np.float32)))
    if not rows:
        return {"off": True, "note": "no proxy rows"}
    # T for tox cannot be fitted without labels: keep 1
    res = []
    npos = sum(r[0] for r in rows)
    pmax = [(pos, softmax(lg)[:, 1:].max(1)) for pos, lg in rows]
    for t in list(THR) + [0.995, 0.999]:
        fl = np.array([float((pm >= t).any()) for _, pm in pmax]); y = np.array([pos for pos, _ in pmax])
        tp = int((fl * y).sum()); fp = int((fl * (1 - y)).sum()); fn = int(((1 - fl) * y).sum())
        P, R, F = prf(tp, fp, fn)
        benign = np.concatenate([pm for pos, pm in pmax if not pos])
        res.append(dict(t=float(t), precision=round(P, 4), recall=round(R, 4), flagged=tp + fp, benign_word_rate=round(float((benign >= t).mean()), 4)))
    ok = [r for r in res if r["precision"] >= TARGET_P and r["flagged"] >= 10]
    out = {"n_utts": len(rows), "n_pos_utts": int(npos), "sweep": [r for r in res if r["t"] in (0.5, 0.8, 0.9, 0.95, 0.99, 0.995, 0.999)]}
    raw_words = np.concatenate([softmax(lg).argmax(1) > 0 for _, lg in rows])
    out["raw_argmax_word_tag_rate"] = round(float(raw_words.mean()), 4)
    if npos < MIN_POS_PRECISION or not ok:
        out["off"] = True
        out["note"] = (f"off: no dev tox labels; proxy (safety TOXIC/PROFANITY/HARASSMENT) has {npos} positive utterances "
                       f"of {len(rows)}" + ("" if ok else f"; no threshold reaches utterance precision {TARGET_P}"))
    else:
        out["threshold"] = min(r["t"] for r in ok)
    return out


def fit(A):
    calib = {"format": "arc-at2-calibration", "version": 1,
             "created": time.strftime("%Y-%m-%d"),
             "fit_on": "dev split only (labels v4, <= 800 items per source, 14 sources, spoof excluded); test never used for fitting",
             "model": "Arc Transcriber v2 leg 4 (tags step 21000)",
             "rules": {"word": "tag class c* = argmax_{c>=1} p_c only if calibrated p_c* >= threshold",
                       "wbin|bin": "calibrated p >= threshold", "soft_mb|mbin": "calibrated p[c] >= thresholds[c] (> 1 = off)",
                       "cls|soft": "show argmax only if calibrated p_max >= threshold (else abstain)",
                       "T": "probabilities = softmax / sigmoid(logit / T)", "off": "the head never fires (no tags / labels shown)"},
             "paths": {}}
    report = {}
    for path in ("audio", "text"):
        d = load(A.dump, path)
        heads = d["heads"]
        ph, rep = {}, {}
        for h, kind in heads.items():
            if kind not in ("word", "wbin", "cls", "soft", "bin", "mbin", "soft_mb"):
                continue
            if h == "tox":
                tp = tox_proxy(d)
                ph[h] = {"T": 1.0, "threshold": tp.get("threshold", 1.01), "off": bool(tp.get("off")), "note": tp.get("note", "")}
                rep[h] = tp
                continue
            data = collect(d, h, kind)
            if data is None or len(data["g"]) < 50:
                ph[h] = {"T": 1.0, "uncalibrated": True, "note": "no dev labels on this path"}
                continue
            rule = fit_head(kind, data, d["vocab"].get(h) if kind == "mbin" else None)
            before = head_eval(kind, data, 1.0, None, d["vocab"].get(h))
            after = head_eval(kind, data, rule["T"], rule, d["vocab"].get(h))
            e0, _ = calib_quality(kind, data["lg"], data["g"], 1.0, data.get("m"))
            e1, _ = calib_quality(kind, data["lg"], data["g"], rule["T"], data.get("m"))
            rule["dev"] = {"before": before, "after": after, "ece_before": e0, "ece_after": e1}
            ph[h] = rule
        calib["paths"][path] = {"heads": ph}
        report[path] = rep
    json.dump(calib, open(A.out, "w"), indent=1)
    if A.report:
        json.dump(report, open(A.report, "w"), indent=1)
    print("wrote", A.out)


def evaluate(A):
    C = json.load(open(A.calib))
    out = {}
    for path in ("audio", "text"):
        d = load(A.dump, path)
        res = {}
        for h, kind in d["heads"].items():
            r = C["paths"][path]["heads"].get(h)
            if r is None or r.get("uncalibrated"):
                continue
            if h == "tox":
                res[h] = tox_proxy(d)
                continue
            data = collect(d, h, kind)
            if data is None:
                continue
            if A.no_abstain and kind in ("cls", "soft"):   # libarc default: finals keep the best label (no abstain)
                r = dict(r, threshold=None)
            e0, rel0 = calib_quality(kind, data["lg"], data["g"], 1.0, data.get("m"))
            e1, rel1 = calib_quality(kind, data["lg"], data["g"], r["T"], data.get("m"))
            res[h] = {"before": head_eval(kind, data, 1.0, None, d["vocab"].get(h)),
                      "after": head_eval(kind, data, r["T"], r, d["vocab"].get(h)),
                      "ece_before": e0, "ece_after": e1, "reliability_before": rel0, "reliability_after": rel1}
        out[path] = res
    json.dump(out, open(A.out, "w"), indent=1)
    print("wrote", A.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit", "eval"])
    ap.add_argument("--dump", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--calib"); ap.add_argument("--report")
    ap.add_argument("--no_abstain", action="store_true", help="eval: cls / soft heads without the abstain threshold (libarc's default)")
    A = ap.parse_args()
    fit(A) if A.cmd == "fit" else evaluate(A)
# Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE.
