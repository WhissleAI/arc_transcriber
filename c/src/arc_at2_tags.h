/* Arc Transcriber v2 tag layer in C: the word channel, the 4-layer fusion trunk over [CLS] + encoder frames + words, and
 * every tag head (word spans, utterance labels, frame events), plus the decoding of their outputs into tags and spans.
 * Inputs are the ASR's final encoder frames H [T, 1024] (c/docs/at2_contract.md) and the transcript's words, or the
 * words alone (typed text: no audio, no ONNX Runtime needed). Weights: MODEL/tags/ (tools/export_at2_tags.py).
 * Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE. */
#ifndef ARC_AT2_TAGS_H
#define ARC_AT2_TAGS_H

#include "arc_base.h"
#include "arc_at2_spm.h"

typedef enum {
  ARC_AT2_WORD,    /* per-word class (index 0 = no span): spans */
  ARC_AT2_WBIN,    /* per-word binary: spans */
  ARC_AT2_CLS,     /* utterance softmax */
  ARC_AT2_SOFT,    /* utterance soft distribution (softmax) */
  ARC_AT2_SOFT_MB, /* utterance soft multi-label (sigmoid) */
  ARC_AT2_MBIN,    /* utterance multi-label (sigmoid) */
  ARC_AT2_BIN,     /* utterance binary (sigmoid) */
  ARC_AT2_REG,     /* utterance regression (de-normalised by the training z-stats) */
  ARC_AT2_FRAME,   /* per encoder frame multi-label (sigmoid): events */
  ARC_AT2_SEC,     /* per-second multi-label (sigmoid of the per-second mean logit) */
  ARC_AT2_FBIN     /* per encoder frame binary (sigmoid) */
} arc_at2_kind;

typedef struct {
  const char* name;         /* "ent", "intent_lg", "events", ... */
  arc_at2_kind kind;
  const char* kind_name;    /* "word", "cls", ... */
  int n;                    /* outputs */
  const char* const* labels;   /* n labels */
  const float* zmean;       /* REG: n means and sds, else NULL */
  const float* zsd;
} arc_at2_head;

typedef struct arc_at2_tags arc_at2_tags;

arc_at2_tags* arc_at2_tags_load(const char* dir);   /* MODEL/tags; NULL + arc_seterr */
void arc_at2_tags_free(arc_at2_tags* t);
int arc_at2_tags_n_heads(const arc_at2_tags* t);
const arc_at2_head* arc_at2_tags_head(const arc_at2_tags* t, int i);
int arc_at2_tags_head_index(const arc_at2_tags* t, const char* name);   /* -1 if absent */
/* which heads arc_at2_tags_run computes: on[n_heads] (copied), NULL = all. A skipped head is not projected and has no
 * logits (rows 0), so decode and every consumer see it as absent. */
void arc_at2_tags_enable(arc_at2_tags* t, const unsigned char* on);
int arc_at2_tags_enabled(const arc_at2_tags* t, int h);
const arc_at2_spm* arc_at2_tags_spm(const arc_at2_tags* t);
int arc_at2_tags_dim(const arc_at2_tags* t);     /* 512 */
int arc_at2_tags_d_enc(const arc_at2_tags* t);   /* 1024 */

/* pieces_for: each word tokenised alone, at most 512 pieces in all (later words dropped). *pieces, *piece_word malloc'd
 * (arc_free); returns the piece count L, *n_words = the words kept. */
int arc_at2_tags_pieces(const arc_at2_tags* t, const char* const* words, int nw, int** pieces, int** piece_word, int* n_words);

typedef struct {
  int T, W, D;          /* audio frames, words, width */
  int n_heads;
  float* trunk;         /* [1 + T + W, D] after the final norm: row 0 CLS, rows 1..T frames, then words */
  float** logits;       /* per head: CLS heads [n]; word heads [W, n]; frame heads [T, n]; NULL when the input has no rows */
  int* rows;            /* per head: 1, W or T (0: not computed) */
  float* wc;            /* debug (keep_debug): word channel output [W, D] and the trunk input [1 + T + W, D] */
  float* x0;
} arc_at2_tag_out;

/* The trunk and heads. H [T, d_enc] time-major (NULL / T 0: text only), frames >= T_valid are padding (masked, as the
 * model's enc_len); pieces / piece_word from arc_at2_tags_pieces (L 0: audio only). 0 / -1. */
int arc_at2_tags_run(arc_at2_tags* t, arc_pool* pool, const float* H, int T, int T_valid, const int* pieces,
                     const int* piece_word, int L, int keep_debug, arc_at2_tag_out* out);
/* The same with the encoder's early layers E [T, n_early * d_enc] (arc_at2_hyp.E: the layers of arc_at2_tags_early side
 * by side, frame for frame with H). A model with early-layer branches (1step Arc Full, tags.json "early") adds them to
 * the logits of its sound-event heads (causal over frames) and of its emotion / style / speaker-change heads (mean over
 * the valid frames / per frame). E NULL, or a model without branches: exactly arc_at2_tags_run. */
int arc_at2_tags_run_early(arc_at2_tags* t, arc_pool* pool, const float* H, const float* E, int T, int T_valid,
                           const int* pieces, const int* piece_word, int L, int keep_debug, arc_at2_tag_out* out);
/* the early encoder layers (0-based) the branches read, in E's order; returns their count, 0 for a model without */
int arc_at2_tags_early(const arc_at2_tags* t, const int** layers);
void arc_at2_tag_out_free(arc_at2_tag_out* o);

/* Post-hoc calibration (MODEL/calibration.json, written by the calibration fit on the dev split; see
 * c/docs/at2_calibration.md): per path ("audio" when encoder frames are given, "text" for words alone) and head, a
 * temperature T (probabilities = softmax / sigmoid of logit / T) and decision thresholds on the calibrated scale. Loaded
 * calibration is used by arc_at2_tags_decode unless switched off (then decode is the raw model, exactly as without it). */
int arc_at2_tags_load_calibration(arc_at2_tags* t, const char* path);   /* 0 loaded, 1 no such file, -1 bad (arc_seterr) */
int arc_at2_tags_has_calibration(const arc_at2_tags* t);
void arc_at2_tags_set_calibrated(arc_at2_tags* t, int on);              /* default on once loaded */
int arc_at2_tags_calibrated(const arc_at2_tags* t);                    /* loaded and on */
void arc_at2_tags_set_abstain(arc_at2_tags* t, int on);   /* CLS / SOFT shown = p >= threshold (default off: shown 1) */
const arc_json* arc_at2_tags_calibration_json(const arc_at2_tags* t);  /* the parsed file, or NULL */

/* Decoded tags. Spans: WORD heads = maximal runs of one non-zero argmax class (calibrated: of the thresholded class)
 * (label = that class, p = its mean softmax probability); WBIN = runs of sigmoid >= 0.5 (calibrated: >= threshold); FRAME = per class, runs of frames with sigmoid >= 0.5
 * (w0 / w1 are frames, label the class); FBIN = runs of frames >= 0.5. In head order, then class, then position. */
typedef struct {
  int head, label, w0, w1;
  float p;
} arc_at2_span;
typedef struct {
  int n_heads;
  float** p;        /* per head: CLS / SOFT softmax [n]; BIN / MBIN / SOFT_MB sigmoid [n]; REG values [n];
                     * WORD softmax [W, n]; WBIN / FRAME / FBIN sigmoid [rows, n]; SEC [S, n]; NULL: not computed */
  int* rows;        /* rows of p (S = ceil(T * 0.08) for SEC) */
  int* label;       /* CLS: argmax, else -1 */
  int calibrated;   /* 1: p, label rules and spans use the calibration */
  float** p_raw;    /* calibrated: per head the uncalibrated probabilities (as p would be without it), else NULL */
  float** thr;      /* calibrated: per head n decision thresholds on p's scale (> 1: never), NULL: no rule (argmax /
                     * 0.5). WORD: a word gets class c* = argmax_{c>=1} p only if p[c*] >= thr[c*] (thr[0] unused);
                     * WBIN / BIN / MBIN / SOFT_MB: p[c] >= thr[c]; CLS / SOFT: the argmax is shown only if its p >= thr */
  unsigned char* shown;   /* per head: CLS / SOFT with abstain on: 0 when the calibrated argmax is below its threshold
                           * or the head is off; else 1 */
  int n_spans;
  arc_at2_span* spans;
} arc_at2_decoded;
int arc_at2_tags_decode(const arc_at2_tags* t, const arc_at2_tag_out* o, arc_at2_decoded* d);
void arc_at2_decoded_free(arc_at2_decoded* d);

#endif
