/* Speaker focus (arc.h, "Speaker focus"): a level gate on the dominant talker for Arc Transcriber v2 serving.
 * Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE. */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "arc.h"
#include "arc_base.h"

#define HOP 160            /* 10 ms frames at 16 kHz */
#define FPS 100
#define REF_PCT 0.98f      /* the reference is this percentile of the frame levels in its window */
#define REF_BLOCK 50       /* the reference is recomputed every 0.5 s */

void arc_focus_config_default(arc_focus_config* c) {
  if (!c) return;
  c->margin_db = 12.0f;
  c->floor_db = 30.0f;
  c->hold_s = 0.15f;
  c->look_s = 0.05f;
  c->window_s = 5.0f;
}

static float frame_db(const float* x, int n) {
  double s = 0;
  for (int i = 0; i < n; ++i) s += (double)x[i] * x[i];
  return (float)(10.0 * log10(s / (n > 0 ? n : 1) + 1e-10));
}

static int cmp_f(const void* a, const void* b) {
  float x = *(const float*)a, y = *(const float*)b;
  return x < y ? -1 : x > y;
}

/* the REF_PCT percentile of e[a, b) (scratch: b - a floats) */
static float pct(const float* e, long a, long b, float* scratch) {
  long n = b - a;
  if (n <= 0) return -100.0f;
  memcpy(scratch, e + a, sizeof(float) * (size_t)n);
  qsort(scratch, (size_t)n, sizeof(float), cmp_f);
  long k = (long)floorf(REF_PCT * (float)(n - 1) + 0.5f);
  return scratch[k];
}

static void cfg_or_default(const arc_focus_config* in, arc_focus_config* c) {
  arc_focus_config_default(c);
  if (!in) return;
  if (in->margin_db > 0) c->margin_db = in->margin_db;
  if (in->floor_db > 0) c->floor_db = in->floor_db;
  if (in->hold_s >= 0) c->hold_s = in->hold_s;
  if (in->look_s >= 0) c->look_s = in->look_s;
  if (in->window_s > 0) c->window_s = in->window_s;
}

/* frame gains (linear) from the main-talker mask: open frames 1; a closed frame -floor dB, the gain falling at most
 * floor / 5 dB per frame after an open one (a 50 ms release, no clicks) */
static float gain_step(float prev_db, int open, float floor_db) {
  if (open) return 0.0f;
  float g = prev_db - floor_db / 5.0f;
  return g < -floor_db ? -floor_db : g;
}

static void apply_gain(float* x, int n, float g0_db, float g1_db) {
  if (g0_db == 0.0f && g1_db == 0.0f) return;
  float a = powf(10.0f, g0_db / 20.0f), b = powf(10.0f, g1_db / 20.0f);
  for (int i = 0; i < n; ++i) x[i] *= a + (b - a) * (float)i / (float)n;
}

/* ---------------------------------------------------------------- state */
struct arc_focus {
  arc_focus_config c;
  float* e;                  /* frame levels so far */
  unsigned char* open;       /* per frame: the gate was open */
  long nf, cap;
  float rem[HOP];            /* the incomplete frame's samples */
  int nrem;
  float ref;                 /* the current reference (recomputed every REF_BLOCK frames) */
  long last_main;            /* the last main-talker frame, -1 none */
  float g;                   /* the last frame's gain (dB) */
  float* scratch;
};

arc_focus* arc_focus_new(const arc_focus_config* cfg) {
  arc_focus* f = calloc(1, sizeof *f);
  if (!f) return NULL;
  cfg_or_default(cfg, &f->c);
  f->ref = -100.0f;
  f->last_main = -1;
  f->scratch = malloc(sizeof(float) * (size_t)(f->c.window_s * FPS + REF_BLOCK + 1));
  if (!f->scratch) {
    free(f);
    return NULL;
  }
  return f;
}

void arc_focus_free(arc_focus* f) {
  if (!f) return;
  free(f->e);
  free(f->open);
  free(f->scratch);
  free(f);
}

static int grow(arc_focus* f) {
  if (f->nf < f->cap) return 0;
  long cap = f->cap ? 2 * f->cap : 1024;
  float* e = realloc(f->e, sizeof(float) * (size_t)cap);
  if (!e) return -1;
  f->e = e;
  unsigned char* o = realloc(f->open, (size_t)cap);
  if (!o) return -1;
  f->open = o;
  f->cap = cap;
  return 0;
}

/* ---------------------------------------------------------------- offline (a whole clip) */
int arc_focus_offline(arc_focus* F, float* pcm, size_t n, int apply) {
  if (!F || (!pcm && n) || F->nf || F->nrem) {
    arc_seterr("arc_focus_offline: bad arguments (a fresh arc_focus and the audio)");
    return -1;
  }
  arc_focus_config c = F->c;
  long nf = (long)((n + HOP - 1) / HOP);
  if (!nf) return 0;
  F->cap = 0;
  if ((F->e = malloc(sizeof(float) * (size_t)nf))) F->cap = nf;
  F->open = calloc((size_t)nf, 1);
  float* e = F->e;
  unsigned char* open = F->open;
  long W = (long)(c.window_s * FPS);
  float* scratch = malloc(sizeof(float) * (size_t)(2 * W + REF_BLOCK + 1));
  unsigned char* main_ = calloc((size_t)nf, 1);
  if (!e || !scratch || !main_ || !open) {
    free(scratch), free(main_);
    arc_seterr("arc_focus_offline: out of memory");
    return -1;
  }
  for (long f = 0; f < nf; ++f) {
    size_t a = (size_t)f * HOP, b = a + HOP < n ? a + HOP : n;
    e[f] = frame_db(pcm + a, (int)(b - a));
  }
  /* the reference: per 0.5 s block, the percentile over the block +- window_s */
  for (long b0 = 0; b0 < nf; b0 += REF_BLOCK) {
    long b1 = b0 + REF_BLOCK < nf ? b0 + REF_BLOCK : nf;
    long a = b0 - W < 0 ? 0 : b0 - W, z = b1 + W > nf ? nf : b1 + W;
    float ref = pct(e, a, z, scratch);
    for (long f = b0; f < b1; ++f) main_[f] = e[f] >= ref - c.margin_db;
  }
  long H = (long)(c.hold_s * FPS + 0.5f), L = (long)(c.look_s * FPS + 0.5f);
  for (long f = 0; f < nf; ++f)
    if (main_[f])
      for (long k = f - L < 0 ? 0 : f - L; k <= f + H && k < nf; ++k) open[k] = 1;
  float g = 0.0f;
  for (long f = 0; f < nf; ++f) {
    float g1 = gain_step(g, open[f], c.floor_db);
    size_t a = (size_t)f * HOP, b = a + HOP < n ? a + HOP : n;
    if (apply) apply_gain(pcm + a, (int)(b - a), g, g1);
    g = g1;
  }
  F->nf = nf;
  F->g = g;
  free(scratch), free(main_);
  return 0;
}

/* ---------------------------------------------------------------- live */
/* one complete frame x[HOP], gated in place when apply */
static int live_frame(arc_focus* f, float* x, int apply) {
  if (grow(f)) return -1;
  long i = f->nf;
  f->e[i] = frame_db(x, HOP);
  /* causal reference: the percentile over the past window_s, updated every block; until one block has passed, the
   * loudest frame so far (no look-ahead: a background talker before the main one is not gated) */
  long W = (long)(f->c.window_s * FPS);
  if (i % REF_BLOCK == REF_BLOCK - 1) f->ref = pct(f->e, i + 1 - W < 0 ? 0 : i + 1 - W, i + 1, f->scratch);
  else if (i < REF_BLOCK && f->e[i] > f->ref) f->ref = f->e[i];
  if (f->e[i] >= f->ref - f->c.margin_db) f->last_main = i;
  int open = f->last_main >= 0 && i - f->last_main <= (long)(f->c.hold_s * FPS + 0.5f);
  f->open[i] = (unsigned char)open;
  float g1 = gain_step(f->g, open, f->c.floor_db);
  if (apply) apply_gain(x, HOP, f->g, g1);
  f->g = g1;
  f->nf++;
  return 0;
}

long arc_focus_push(arc_focus* f, const float* pcm, size_t n, float* out, int apply) {
  if (!f || (!pcm && n)) {
    arc_seterr("arc_focus_push: bad arguments");
    return -1;
  }
  long w = 0;
  size_t i = 0;
  while (i < n) {
    int take = HOP - f->nrem;
    if ((size_t)take > n - i) take = (int)(n - i);
    memcpy(f->rem + f->nrem, pcm + i, sizeof(float) * (size_t)take);
    f->nrem += take;
    i += (size_t)take;
    if (f->nrem == HOP) {
      if (live_frame(f, f->rem, apply)) {
        arc_seterr("arc_focus_push: out of memory");
        return -1;
      }
      if (out) memcpy(out + w, f->rem, sizeof(float) * HOP);
      w += HOP;
      f->nrem = 0;
    }
  }
  return w;
}

long arc_focus_flush(arc_focus* f, float* out, int apply) {
  if (!f) return -1;
  long w = f->nrem;
  if (w && apply) {
    float g1 = gain_step(f->g, f->last_main >= 0 && f->nf - f->last_main <= (long)(f->c.hold_s * FPS + 0.5f), f->c.floor_db);
    apply_gain(f->rem, (int)w, f->g, g1);
  }
  if (out && w) memcpy(out, f->rem, sizeof(float) * (size_t)w);
  f->nrem = 0;
  return w;
}

float arc_focus_share(const arc_focus* f, float t0, float t1) {
  if (!f || !f->nf) return -1.0f;
  long a = (long)floorf(t0 * FPS), b = (long)ceilf(t1 * FPS);
  if (a < 0) a = 0;
  if (b > f->nf) b = f->nf;
  if (b <= a) {   /* past the audio so far (the stream's tail pad): its last 0.1 s */
    b = f->nf;
    a = b - 10 < 0 ? 0 : b - 10;
  }
  long k = 0;
  for (long i = a; i < b; ++i) k += f->open[i];
  return (float)k / (float)(b - a);
}

float arc_focus_word(const arc_focus* f, float start, float end) {
  return arc_focus_share(f, start - ARC_FOCUS_WORD_LAG - ARC_FOCUS_WORD_PAD, end + ARC_FOCUS_WORD_PAD);
}

long arc_focus_frames(const arc_focus* f) { return f ? f->nf : 0; }
