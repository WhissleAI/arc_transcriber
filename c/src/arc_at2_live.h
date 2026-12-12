/* Arc Transcriber v2: calibration tables (calibration.json) and the live display policy for tags as they happen.
 *
 * Calibration: per path ("audio" / "text") and tag head, a temperature T and decision thresholds on the calibrated
 * probabilities (c/docs/at2_calibration.md). The live display policy turns successive tag-layer read-outs of an open
 * utterance into what a screen should show: a word's tag appears only above its calibrated threshold, a shown label is
 * replaced only by one that beats it by a margin for several updates (hysteresis), words far enough behind the live edge
 * lock, and utterance labels stay hidden until the utterance has enough words or a pause. Pure logic (no model), so it is
 * unit-tested without weights (tests/test_at2_live.c).
 * Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE. */
#ifndef ARC_AT2_LIVE_H
#define ARC_AT2_LIVE_H

#include "arc_base.h"
#include "arc_at2_tags.h"

/* ------------------------------------------------------------------ calibration */
typedef struct {
  float T;      /* temperature (1: none) */
  float* thr;   /* n decision thresholds on the calibrated scale (> 1: never fires), NULL: no rule (argmax / 0.5) */
  int off;      /* the head never fires (thr all 2) */
} arc_at2_cal_head;

/* The per-head table of one path ("audio" or "text") of a parsed calibration.json for these heads (absent heads: T 1,
 * no rule). Regression and per-second heads are never calibrated. arc_free each thr, then the array. */
arc_at2_cal_head* arc_at2_cal_heads(const arc_json* cal, const char* path, const arc_at2_head* heads, int nh);
void arc_at2_cal_heads_free(arc_at2_cal_head* c, int nh);
/* 1 if j is a calibration.json ("format": "arc-at2-calibration") */
int arc_at2_cal_is(const arc_json* j);

/* The word rule: p [n] calibrated (class 0 = none); thr NULL = argmax of p. Returns the class (0: none). */
int arc_at2_cal_word_class(const float* p, int n, const float* thr);

/* ------------------------------------------------------------------ live display policy */
typedef struct {
  float margin;        /* m: a different label replaces the shown one only if its p beats the shown label's p (now)
                        * by m; a shown tag goes back to none only once its p fell below threshold - m */
  int hold;            /* k: ... and only after it was the candidate for k consecutive updates (1: at once) */
  float commit_s;      /* L: a word ending L s or more behind the live edge locks (never changes before the final) */
  int utt_min_words;   /* N: utterance labels stay hidden until the utterance has N words ... */
  float utt_pause_s;   /* ... or the speaker paused this long after the last word */
  int first_show;      /* 1: a word's first candidate (above threshold) shows at once, the hold applies to later
                        * changes; 2: at once only when its p clears the threshold by margin (else the hold); 0: no */
} arc_at2_live_params;

/* the built-in defaults (tuned on dev audio; c/docs/at2_calibration.md), and the "stream" section of a calibration.json
 * over them (absent keys keep d) */
void arc_at2_live_defaults(arc_at2_live_params* p);
void arc_at2_live_from_json(const arc_json* cal, arc_at2_live_params* p);

/* a word's tag candidate: head (-1: none), class, its calibrated p */
typedef struct {
  int head, cls;
  float p;
} arc_at2_live_cand;

#define ARC_AT2_LIVE_SLOTS 8   /* utterance-label slots (intent, act, emotion, topic, ...) */

typedef struct arc_at2_live arc_at2_live;
arc_at2_live* arc_at2_live_new(const arc_at2_live_params* p);
void arc_at2_live_free(arc_at2_live* s);
void arc_at2_live_reset(arc_at2_live* s);   /* a new utterance */
const arc_at2_live_params* arc_at2_live_params_of(const arc_at2_live* s);

/* One update of the open utterance's n words: text and end time (s), each word's candidate, and per word and head
 * prow[w * nheads + h] = that head's calibrated probability row at the word (NULL: not a word head) with the head's
 * thresholds thr[h] (NULL: 0.5 rule / none), edge = the live edge (audio s). A word whose text changed since the last
 * update starts over. Out: the displayed head / class per word (-1 / 0: no tag) and stable (locked, or shown unchanged
 * with no challenger for 2+ updates). */
void arc_at2_live_words(arc_at2_live* s, int n, const char* const* text, const float* end, const arc_at2_live_cand* cand,
                        const float* const* prow, int nheads, const float* const* thr, float edge, int* out_head,
                        int* out_cls, unsigned char* out_stable);

/* One utterance label (slot < ARC_AT2_LIVE_SLOTS): its calibrated distribution p [n] (argmax = candidate), the head's
 * threshold (0: none; the label first shows only at or above it), the utterance's words so far, the last word's end and
 * the live edge. Returns the class to display, -1 = hidden. */
int arc_at2_live_utt(arc_at2_live* s, int slot, const float* p, int n, float thr, int n_words, float last_end, float edge);

#endif
