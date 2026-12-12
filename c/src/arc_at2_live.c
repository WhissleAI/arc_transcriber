/* Arc Transcriber v2 calibration tables and live display policy (see arc_at2_live.h).
 * Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE. */
#include "arc_at2_live.h"

#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------ calibration */
int arc_at2_cal_is(const arc_json* j) { return j && !strcmp(arc_json_str(arc_json_get(j, "format"), ""), "arc-at2-calibration"); }

arc_at2_cal_head* arc_at2_cal_heads(const arc_json* cal, const char* path, const arc_at2_head* heads, int nh) {
  arc_at2_cal_head* out = arc_calloc(sizeof(arc_at2_cal_head) * (size_t)(nh + 1));
  const arc_json* hs = arc_json_get(arc_json_get(arc_json_get(cal, "paths"), path), "heads");
  for (int i = 0; i < nh; ++i) {
    arc_at2_cal_head* c = &out[i];
    const arc_at2_head* H = &heads[i];
    c->T = 1.0f;
    const arc_json* h = arc_json_get(hs, H->name);
    if (!h || H->kind == ARC_AT2_REG || H->kind == ARC_AT2_SEC) continue;
    double T = arc_json_num(arc_json_get(h, "T"), 1.0);
    c->T = T > 0.01 && T < 100 ? (float)T : 1.0f;
    c->off = arc_json_num(arc_json_get(h, "off"), 0) != 0;
    if (arc_json_num(arc_json_get(h, "uncalibrated"), 0) != 0 && !c->off) continue;
    const arc_json* th = arc_json_get(h, "thresholds");
    int arr = th && th->type == ARC_JARR;
    double t1 = arc_json_num(arc_json_get(h, "threshold"), -1.0);
    if (arr || t1 >= 0 || c->off) {
      c->thr = arc_malloc(sizeof(float) * (size_t)(H->n + 1));
      for (int k = 0; k < H->n; ++k) c->thr[k] = c->off ? 2.0f : arr ? (float)arc_json_num(arc_json_at(th, k), 2.0) : (float)t1;
    }
  }
  return out;
}

void arc_at2_cal_heads_free(arc_at2_cal_head* c, int nh) {
  for (int i = 0; c && i < nh; ++i) arc_free(c[i].thr);
  arc_free(c);
}

int arc_at2_cal_word_class(const float* p, int n, const float* thr) {
  if (n < 2) return 0;
  if (!thr) {
    int b = 0;
    for (int c = 1; c < n; ++c)
      if (p[c] > p[b]) b = c;
    return b;
  }
  int b = 1;
  for (int c = 2; c < n; ++c)
    if (p[c] > p[b]) b = c;
  return p[b] >= thr[b] ? b : 0;
}

/* ------------------------------------------------------------------ live display policy */
void arc_at2_live_defaults(arc_at2_live_params* p) {
  p->margin = 0.15f;   /* tuned on dev audio (c/docs/at2_calibration.md) */
  p->hold = 3;
  p->commit_s = 2.5f;
  p->utt_min_words = 2;
  p->utt_pause_s = 0.4f;
  p->first_show = 2;
}

void arc_at2_live_from_json(const arc_json* cal, arc_at2_live_params* p) {
  const arc_json* s = arc_json_get(cal, "stream");
  if (!s) return;
  p->margin = (float)arc_json_num(arc_json_get(s, "margin"), p->margin);
  p->hold = (int)arc_json_num(arc_json_get(s, "hold"), p->hold);
  p->commit_s = (float)arc_json_num(arc_json_get(s, "commit_s"), p->commit_s);
  p->utt_min_words = (int)arc_json_num(arc_json_get(s, "utt_min_words"), p->utt_min_words);
  p->utt_pause_s = (float)arc_json_num(arc_json_get(s, "utt_pause_s"), p->utt_pause_s);
  p->first_show = (int)arc_json_num(arc_json_get(s, "first_show"), p->first_show);
}

typedef struct {
  char* text;
  int sh_h, sh_c;   /* shown (head -1: none) */
  int pd_h, pd_c;   /* challenger and its consecutive count */
  int pc;
  int held;         /* updates the shown label has been shown */
  int seen;         /* updates the word took part in */
  int locked;
} wstate;

typedef struct {
  int open, sh, pd, pc;
} ustate;

struct arc_at2_live {
  arc_at2_live_params p;
  wstate* w;
  int n, cap;
  ustate u[ARC_AT2_LIVE_SLOTS];
};

arc_at2_live* arc_at2_live_new(const arc_at2_live_params* p) {
  arc_at2_live* s = arc_calloc(sizeof *s);
  if (p) s->p = *p;
  else arc_at2_live_defaults(&s->p);
  if (s->p.hold < 1) s->p.hold = 1;
  if (s->p.margin < 0) s->p.margin = 0;
  arc_at2_live_reset(s);
  return s;
}

void arc_at2_live_reset(arc_at2_live* s) {
  if (!s) return;
  for (int i = 0; i < s->n; ++i) arc_free(s->w[i].text);
  s->n = 0;
  for (int k = 0; k < ARC_AT2_LIVE_SLOTS; ++k) s->u[k] = (ustate){0, -1, -1, 0};
}

void arc_at2_live_free(arc_at2_live* s) {
  if (!s) return;
  arc_at2_live_reset(s);
  arc_free(s->w);
  arc_free(s);
}

const arc_at2_live_params* arc_at2_live_params_of(const arc_at2_live* s) { return s ? &s->p : NULL; }

static void wreset(wstate* w, const char* text) {
  arc_free(w->text);
  *w = (wstate){.text = arc_strdup(text ? text : ""), .sh_h = -1, .pd_h = -1};
}

void arc_at2_live_words(arc_at2_live* s, int n, const char* const* text, const float* end, const arc_at2_live_cand* cand,
                        const float* const* prow, int nheads, const float* const* thr, float edge, int* out_head,
                        int* out_cls, unsigned char* out_stable) {
  if (n > s->cap) {
    int nc = n + 16;
    wstate* nw = arc_calloc(sizeof(wstate) * (size_t)nc);
    if (s->n) memcpy(nw, s->w, sizeof(wstate) * (size_t)s->n);
    arc_free(s->w);
    s->w = nw;
    s->cap = nc;
  }
  for (int i = n; i < s->n; ++i) arc_free(s->w[i].text), s->w[i].text = NULL;   /* words the ASR no longer has */
  for (int i = s->n; i < n; ++i) s->w[i].text = NULL, wreset(&s->w[i], text[i]);
  s->n = n;
  const arc_at2_live_params* P = &s->p;
  for (int i = 0; i < n; ++i) {
    wstate* w = &s->w[i];
    if (strcmp(w->text, text[i] ? text[i] : "")) wreset(w, text[i]);
    if (!w->locked) {
      arc_at2_live_cand c = cand[i];
      if (c.head < 0) c.cls = 0;
      int same = c.head == w->sh_h && (c.head < 0 || c.cls == w->sh_c);
      if (same) {
        w->pd_h = -1, w->pc = 0;
        w->held++;
      } else {
        /* the shown label's probability now, and its threshold */
        float ps = 0.0f, ts = 0.5f;
        if (w->sh_h >= 0 && w->sh_h < nheads) {
          const float* r = prow[(size_t)i * nheads + w->sh_h];
          if (r) ps = r[w->sh_c];
          if (thr && thr[w->sh_h]) ts = thr[w->sh_h][w->sh_c];
        }
        /* this update's challenger counts only when it clears the bar now (none -> tag: it is above threshold, as a
         * candidate; tag -> none: the shown p fell below threshold - m; tag -> tag: beats the shown p by m) */
        int beats = w->sh_h < 0 ? 1 : c.head < 0 ? ps < ts - P->margin : c.p >= ps + P->margin;
        int same_pd = c.head == w->pd_h && (c.head < 0 || c.cls == w->pd_c);
        if (!beats) w->pd_h = -1, w->pc = 0;
        else if (same_pd) w->pc++;
        else w->pd_h = c.head, w->pd_c = c.cls, w->pc = 1;
        /* first_show: a new word's first tag shows at once (2: only when it clears its threshold by the margin) */
        int first = P->first_show && !w->seen && c.head >= 0;
        if (first && P->first_show == 2) {
          float tc = thr && c.head < nheads && thr[c.head] ? thr[c.head][c.cls] : 0.5f;
          first = c.p >= tc + P->margin;
        }
        if (w->pc >= P->hold || first) {
          w->sh_h = c.head, w->sh_c = c.cls;
          w->pd_h = -1, w->pc = 0, w->held = 1;
        } else {
          w->held++;
        }
      }
      w->seen++;
      if (end && end[i] <= edge - P->commit_s && w->seen >= P->hold) w->locked = 1;
    }
    if (out_head) out_head[i] = w->sh_h;
    if (out_cls) out_cls[i] = w->sh_h >= 0 ? w->sh_c : 0;
    if (out_stable) out_stable[i] = w->locked || (w->pd_h < 0 && w->pc == 0 && w->held >= 2);
  }
}

int arc_at2_live_utt(arc_at2_live* s, int slot, const float* p, int n, float thr, int n_words, float last_end, float edge) {
  if (!s || slot < 0 || slot >= ARC_AT2_LIVE_SLOTS || !p || n < 1) return -1;
  ustate* u = &s->u[slot];
  if (!u->open) u->open = n_words >= s->p.utt_min_words || (n_words > 0 && edge - last_end >= s->p.utt_pause_s);
  if (!u->open) return -1;
  int b = 0;
  for (int c = 1; c < n; ++c)
    if (p[c] > p[b]) b = c;
  if (u->sh < 0) {
    if (p[b] >= thr) u->sh = b, u->pd = -1, u->pc = 0;
    return u->sh;
  }
  if (b == u->sh) {
    u->pd = -1, u->pc = 0;
    return u->sh;
  }
  if (p[b] < p[u->sh] + s->p.margin) u->pd = -1, u->pc = 0;   /* leads, but not by the margin: no count */
  else if (b == u->pd) u->pc++;
  else u->pd = b, u->pc = 1;
  if (u->pc >= s->p.hold) u->sh = b, u->pd = -1, u->pc = 0;
  return u->sh;
}
