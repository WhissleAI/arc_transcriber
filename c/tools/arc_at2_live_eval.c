/* Live tag stability of Arc Transcriber v2 through the public stream API (arc_at2_stream_*), headless (nothing is played).
 * Each WAV is pushed in chunks (then 1 s of silence, as a speaker pausing). The TAGS read-outs are scored against the
 * utterance's FINAL with the same bookkeeping as deploy/demo/stream_wav.mjs (toxicity labels left out, as on the page):
 *   flicker      displayed word-tag changes per final word (changes at the final included; none -> tag counts)
 *   relabel      changes of a shown tag (to another tag or to none) per final word, before the final
 *   chips        utterance-chip (intent, act, emotion, topic) changes per utterance (distinct chip sets in a row - 1)
 *   latency      audio seconds from a word first appearing to its first displayed tag (final-tagged words)
 *   agreement    per (word, update): displayed tag == the final's (none included); tag precision vs final = shown tags
 *                equal to the final's; per chip: shown chips equal to the final's, and coverage (shown / updates)
 * The stream runs once per WAV in raw mode (raw_partial_tags) and every read-out is recorded; the display policy
 * (src/arc_at2_live.c, the code the library runs) is then replayed over the recording for each parameter set, so a grid
 * costs one streaming pass. --library instead streams with the policy inside libarc (one parameter set), as a check that
 * the replay matches.
 *   build/nft2/arc-at2-live-eval V2_DIR a.wav [b.wav ...] [--list wavs.txt] [--threads 1] [--lookahead 70,6]
 *       [--chunk-ms 100] [--uncalibrated] [--raw] [--library]
 *       [--margin m] [--hold k] [--commit L] [--min-words N] [--pause s] [--first 0|1]
 *       [--grid "m1,m2;k1,k2;L1,L2;N1,N2;first1,first2"]
 * Prints one JSON line per configuration (raw first).
 * Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE. */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "arc.h"
#include "arc_base.h"
#include "arc_at2_live.h"
#include "../tests/wav.h"

#define NSH 5      /* word heads whose spans are tags, in arc_word.tag priority order (src/arc_at2.c SPAN_HEADS) */
#define NCHIP 4    /* intent2, act, emo, subject (src/arc_at2.c LIVE_UTT) */
static const char* SPAN_NAMES[NSH] = {"ent", "num", "pii", "tox", "claim_w"};
static const char* CHIP_NAMES[NCHIP] = {"intent2", "act", "emo", "subject"};
static const char* CHIP_OUT[NCHIP] = {"intent", "act", "emotion", "topic"};

/* label tables, copied once (identical across results) */
static int sh_n[NSH], sh_wbin[NSH], ch_n[NCHIP], ch_cls[NCHIP];
static char** sh_lab[NSH];
static char** ch_lab[NCHIP];

/* ------------------------------------------------------------------ recording */
enum { EV_PARTIAL = 1, EV_TAGS = 2, EV_FINAL = 3 };
typedef struct {
  int type;
  float audio_s;
  int n;                 /* words */
  char** text;
  float* end;
  char** raw_lab;        /* TAGS / FINAL: the record's own word tags ("" none) */
  float* rows[NSH];      /* TAGS: [n, sh_n] calibrated probabilities per span head (NULL: absent) */
  float* thr[NSH];       /* TAGS: thresholds (NULL: none) */
  float* cp[NCHIP];      /* TAGS: chip head distributions */
  float cthr[NCHIP];
  char raw_chip[NCHIP][96];   /* the record's own chips ("" hidden) */
  float ms;
} event;

typedef struct {
  event* ev;
  int n, cap;
} rec_t;

static int toxic(const char* t) { return t && strstr(t, "toxic") != NULL; }

static void chips_of(const arc_result* r, char chip[NCHIP][96]) {
  const arc_utt* u = &r->utts[0];
  for (int k = 0; k < NCHIP; ++k) chip[k][0] = 0;
  if (u->intent.label) snprintf(chip[0], 96, "%s", u->intent.label);
  if (u->act.label) snprintf(chip[1], 96, "%s", u->act.label);
  const arc_head* h;
  int nh = arc_utt_heads(r, 0, &h);
  for (int k = 0; k < nh; ++k) {
    int slot = !strcmp(h[k].head, "emo") ? 2 : !strcmp(h[k].head, "subject") ? 3 : -1;
    if (slot < 0 || !arc_utt_head_shown(r, 0, k)) continue;
    const char* lab = h[k].label;
    if (!lab) {
      int b = 0;
      for (int c = 1; c < h[k].n; ++c)
        if (h[k].p[c] > h[k].p[b]) b = c;
      lab = h[k].labels[b];
    }
    snprintf(chip[slot], 96, "%s", lab);
  }
}

static char** copy_labels(const arc_head* h) {
  char** v = malloc(sizeof(char*) * (size_t)h->n);
  for (int c = 0; c < h->n; ++c) v[c] = strdup(h->labels[c]);
  return v;
}

static event* push_ev(rec_t* R, int type, const arc_at2_stream_out* o) {
  if (R->n == R->cap) R->cap = R->cap ? 2 * R->cap : 256, R->ev = realloc(R->ev, sizeof(event) * (size_t)R->cap);
  event* e = &R->ev[R->n++];
  memset(e, 0, sizeof *e);
  e->type = type;
  e->audio_s = o->audio_s;
  e->ms = o->ms;
  const arc_utt* u = o->r && o->r->n_utts ? &o->r->utts[0] : NULL;
  int n = u && type != EV_PARTIAL ? u->n_words : o->n_words;
  e->n = n;
  e->text = malloc(sizeof(char*) * (size_t)(n + 1));
  e->end = malloc(sizeof(float) * (size_t)(n + 1));
  for (int i = 0; i < n; ++i) {
    e->text[i] = strdup(u && type != EV_PARTIAL ? u->words[i].text : o->words[i].text);
    e->end[i] = u && type != EV_PARTIAL ? u->words[i].end : o->words[i].end;
  }
  if (type == EV_PARTIAL || !u) return e;
  e->raw_lab = malloc(sizeof(char*) * (size_t)(n + 1));
  for (int i = 0; i < n; ++i) e->raw_lab[i] = strdup(u->words[i].tag && !toxic(u->words[i].tag) ? u->words[i].tag : "");
  chips_of(o->r, e->raw_chip);
  if (type != EV_TAGS) return e;
  const arc_head* h;
  int nh = arc_utt_heads(o->r, 0, &h);
  for (int k = 0; k < nh; ++k) {
    for (int s = 0; s < NSH; ++s)
      if (!strcmp(h[k].head, SPAN_NAMES[s]) && h[k].rows >= n) {
        if (!sh_lab[s]) sh_lab[s] = copy_labels(&h[k]), sh_n[s] = h[k].n, sh_wbin[s] = !strcmp(h[k].kind, "wbin");
        e->rows[s] = malloc(sizeof(float) * (size_t)(n + 1) * h[k].n);
        memcpy(e->rows[s], h[k].p, sizeof(float) * (size_t)n * h[k].n);
        const float* t = arc_utt_head_thresholds(o->r, 0, k);
        if (t) {
          e->thr[s] = malloc(sizeof(float) * (size_t)h[k].n);
          memcpy(e->thr[s], t, sizeof(float) * (size_t)h[k].n);
        }
      }
    for (int c = 0; c < NCHIP; ++c)
      if (!strcmp(h[k].head, CHIP_NAMES[c])) {
        if (!ch_lab[c]) ch_lab[c] = copy_labels(&h[k]), ch_n[c] = h[k].n, ch_cls[c] = !strcmp(h[k].kind, "cls");
        e->cp[c] = malloc(sizeof(float) * (size_t)h[k].n);
        memcpy(e->cp[c], h[k].p, sizeof(float) * (size_t)h[k].n);
        const float* t = arc_utt_head_thresholds(o->r, 0, k);
        e->cthr[c] = t ? t[0] : 0.0f;
      }
  }
  return e;
}

static void on_rec(const arc_at2_stream_out* o, void* user) {
  rec_t* R = user;
  if (o->kind == ARC_AT2_OUT_PARTIAL) push_ev(R, EV_PARTIAL, o);
  else if (o->kind == ARC_AT2_OUT_TAGS && o->r && o->r->n_utts) push_ev(R, EV_TAGS, o);
  else if (o->kind == ARC_AT2_OUT_FINAL && o->r && o->r->n_utts) push_ev(R, EV_FINAL, o);
}

/* ------------------------------------------------------------------ scoring (stream_wav.mjs bookkeeping) */
#define MAXW 1024
typedef struct {
  char text[96], lab[96];
  int has_shown;
  float seen, first_tag;
} wrec;
typedef struct {
  int n;
  char (*text)[96];
  char (*lab)[96];
  char chip[NCHIP][96];
} frame;
typedef struct {
  wrec w[MAXW];
  int nw;
  frame* fr;
  int n_fr, cap_fr;
  char last_chips[512];
  int chips_utt, chip_seq;
  long words, flips, at_final, n_add, n_switch, n_remove, tagged, tagged_live, utts, chip_changes, updates;
  double lat_sum, upd_ms;
  double* lats;
  int n_lats, cap_lats;
  long cmp, eq, tag_shown, tag_ok, chip_cmp[NCHIP], chip_sh[NCHIP], chip_ok[NCHIP];
} score_t;

static void sc_partial(score_t* s, char** text, int n, float now) {
  for (int i = 0; i < n && i < MAXW; ++i)
    if (i >= s->nw || strcmp(s->w[i].text, text[i])) {
      snprintf(s->w[i].text, 96, "%s", text[i]);
      s->w[i].lab[0] = 0, s->w[i].has_shown = 0, s->w[i].seen = now, s->w[i].first_tag = -1;
    }
  if (n > s->nw) s->nw = n < MAXW ? n : MAXW;
}

static void sc_frame(score_t* s, int n, char** text, char** lab, char chip[NCHIP][96], int final, float now) {
  for (int i = 0; i < n && i < s->nw; ++i) {
    if (strcmp(s->w[i].text, text[i])) continue;
    if (s->w[i].has_shown && strcmp(s->w[i].lab, lab[i])) {
      s->flips++;
      if (final) s->at_final++;
      else if (!s->w[i].lab[0]) s->n_add++;
      else if (!lab[i][0]) s->n_remove++;
      else s->n_switch++;
    }
    snprintf(s->w[i].lab, 96, "%s", lab[i]);
    s->w[i].has_shown = 1;
    if (lab[i][0] && s->w[i].first_tag < 0 && !final) s->w[i].first_tag = now;
  }
  char key[512];
  snprintf(key, sizeof key, "%s|%s|%s|%s", chip[0], chip[1], chip[2], chip[3]);
  if (!s->chip_seq || strcmp(key, s->last_chips)) {
    if (s->chip_seq) s->chips_utt++;
    s->chip_seq++;
    snprintf(s->last_chips, sizeof s->last_chips, "%s", key);
  }
  if (final) return;
  if (s->n_fr == s->cap_fr) s->cap_fr = s->cap_fr ? 2 * s->cap_fr : 64, s->fr = realloc(s->fr, sizeof(frame) * (size_t)s->cap_fr);
  frame* f = &s->fr[s->n_fr++];
  f->n = n;
  f->text = malloc(96 * (size_t)(n + 1));
  f->lab = malloc(96 * (size_t)(n + 1));
  for (int i = 0; i < n; ++i) snprintf(f->text[i], 96, "%s", text[i]), snprintf(f->lab[i], 96, "%s", lab[i]);
  memcpy(f->chip, chip, sizeof f->chip);
}

static void sc_final(score_t* s, const event* e) {
  sc_partial(s, e->text, e->n, e->audio_s);
  char chip[NCHIP][96];
  memcpy(chip, e->raw_chip, sizeof chip);
  sc_frame(s, e->n, e->text, e->raw_lab, chip, 1, e->audio_s);
  s->utts++;
  s->chip_changes += s->chips_utt;
  s->words += e->n;
  for (int i = 0; i < e->n && i < s->nw; ++i) {
    if (!e->raw_lab[i][0]) continue;
    s->tagged++;
    if (s->w[i].first_tag >= 0 && !strcmp(s->w[i].text, e->text[i])) {
      double l = s->w[i].first_tag - s->w[i].seen;
      s->tagged_live++, s->lat_sum += l;
      if (s->n_lats == s->cap_lats) s->cap_lats = s->cap_lats ? 2 * s->cap_lats : 256, s->lats = realloc(s->lats, sizeof(double) * (size_t)s->cap_lats);
      s->lats[s->n_lats++] = l;
    }
  }
  for (int k = 0; k < s->n_fr; ++k) {
    frame* f = &s->fr[k];
    for (int i = 0; i < f->n && i < e->n; ++i) {
      if (strcmp(f->text[i], e->text[i])) continue;
      s->cmp++, s->eq += !strcmp(f->lab[i], e->raw_lab[i]);
      if (f->lab[i][0]) s->tag_shown++, s->tag_ok += !strcmp(f->lab[i], e->raw_lab[i]);
    }
    for (int c = 0; c < NCHIP; ++c) {
      s->chip_cmp[c]++;
      if (f->chip[c][0]) s->chip_sh[c]++, s->chip_ok[c] += !strcmp(f->chip[c], e->raw_chip[c]);
    }
    free(f->text), free(f->lab);
  }
  s->n_fr = 0, s->nw = 0, s->chips_utt = 0, s->chip_seq = 0, s->last_chips[0] = 0;
}

static int cmpd(const void* a, const void* b) {
  double x = *(const double*)a, y = *(const double*)b;
  return x < y ? -1 : x > y;
}

static void report(score_t* s, const char* name, const arc_at2_live_params* p) {
  qsort(s->lats, (size_t)s->n_lats, sizeof(double), cmpd);
  printf("{\"config\":\"%s\"", name);
  if (p) printf(",\"margin\":%.3f,\"hold\":%d,\"commit_s\":%.2f,\"utt_min_words\":%d,\"utt_pause_s\":%.2f,\"first_show\":%d", p->margin, p->hold,
                p->commit_s, p->utt_min_words, p->utt_pause_s, p->first_show);
  printf(",\"utterances\":%ld,\"words\":%ld,\"updates\":%ld,\"update_ms_mean\":%.1f,\"flicker_per_word\":%.4f,\"relabel_per_word\":%.4f,"
         "\"live_add\":%ld,\"live_switch\":%ld,\"live_remove\":%ld,\"changes_at_final\":%ld,\"chip_changes_per_utt\":%.3f,"
         "\"tagged_words\":%ld,\"tagged_words_shown_live\":%ld,\"word_to_tag_s_median\":%.3f,\"word_to_tag_s_mean\":%.3f,"
         "\"agree_word_vs_final\":%.4f,\"tag_precision_vs_final\":%.4f,\"chips\":{",
         s->utts, s->words, s->updates, s->updates ? s->upd_ms / s->updates : 0, s->words ? (double)s->flips / s->words : 0,
         s->words ? (double)(s->n_switch + s->n_remove) / s->words : 0, s->n_add, s->n_switch, s->n_remove, s->at_final,
         s->utts ? (double)s->chip_changes / s->utts : 0, s->tagged, s->tagged_live, s->n_lats ? s->lats[s->n_lats / 2] : -1,
         s->n_lats ? s->lat_sum / s->n_lats : -1, s->cmp ? (double)s->eq / s->cmp : 0, s->tag_shown ? (double)s->tag_ok / s->tag_shown : 0);
  for (int c = 0; c < NCHIP; ++c)
    printf("%s\"%s\":{\"agree_when_shown\":%.4f,\"coverage\":%.4f}", c ? "," : "", CHIP_OUT[c],
           s->chip_sh[c] ? (double)s->chip_ok[c] / s->chip_sh[c] : 0, s->chip_cmp[c] ? (double)s->chip_sh[c] / s->chip_cmp[c] : 0);
  printf("}}\n");
  fflush(stdout);
}

/* ------------------------------------------------------------------ replay */
/* the library's word candidate (src/arc_at2.c live_apply / arc_at2_tags_decode): the first span head with a tag */
static arc_at2_live_cand cand_of(const event* e, int w) {
  for (int s = 0; s < NSH; ++s) {
    if (!e->rows[s]) continue;
    const float* r = e->rows[s] + (size_t)w * sh_n[s];
    if (sh_wbin[s]) {
      float t = e->thr[s] ? e->thr[s][0] : 0.5f;
      if (r[0] >= t) return (arc_at2_live_cand){s, 1, r[0]};
    } else {
      int c = arc_at2_cal_word_class(r, sh_n[s], e->thr[s]);
      if (c > 0) return (arc_at2_live_cand){s, c, r[c]};
    }
  }
  return (arc_at2_live_cand){-1, 0, 0.0f};
}

static void replay(rec_t* recs, int nrec, const arc_at2_live_params* P, score_t* s) {
  arc_at2_live* L = arc_at2_live_new(P);
  for (int f = 0; f < nrec; ++f) {
    arc_at2_live_reset(L);
    for (int k = 0; k < recs[f].n; ++k) {
      event* e = &recs[f].ev[k];
      if (e->type == EV_PARTIAL) {
        sc_partial(s, e->text, e->n, e->audio_s);
        continue;
      }
      if (e->type == EV_FINAL) {
        sc_final(s, e);
        arc_at2_live_reset(L);
        continue;
      }
      s->updates++, s->upd_ms += e->ms;
      int n = e->n;
      char** lab = e->raw_lab;
      char** dl = NULL;
      char chip[NCHIP][96];
      memcpy(chip, e->raw_chip, sizeof chip);
      if (P) {
        arc_at2_live_cand* cand = malloc(sizeof *cand * (size_t)(n + 1));
        const float** prow = calloc((size_t)(n + 1) * NSH, sizeof(float*));
        float* wb = calloc((size_t)(n + 1) * 2 * NSH, sizeof(float));
        float wt[NSH][2];
        const float* thr[NSH] = {0};
        for (int sh = 0; sh < NSH; ++sh) {
          if (!e->rows[sh]) continue;
          if (sh_wbin[sh]) {
            wt[sh][0] = 2.0f, wt[sh][1] = e->thr[sh] ? e->thr[sh][0] : 0.5f;
            thr[sh] = wt[sh];
            for (int w = 0; w < n; ++w) {
              float* r = wb + ((size_t)w * NSH + sh) * 2;
              r[1] = e->rows[sh][w], r[0] = 1 - r[1];
              prow[(size_t)w * NSH + sh] = r;
            }
          } else {
            thr[sh] = e->thr[sh];
            for (int w = 0; w < n; ++w) prow[(size_t)w * NSH + sh] = e->rows[sh] + (size_t)w * sh_n[sh];
          }
        }
        for (int w = 0; w < n; ++w) cand[w] = cand_of(e, w);
        int* oh = malloc(sizeof(int) * (size_t)(n + 1));
        int* oc = malloc(sizeof(int) * (size_t)(n + 1));
        arc_at2_live_words(L, n, (const char* const*)e->text, e->end, cand, prow, NSH, thr, e->audio_s, oh, oc, NULL);
        dl = malloc(sizeof(char*) * (size_t)(n + 1));
        for (int w = 0; w < n; ++w) {
          const char* t = oh[w] < 0 ? "" : sh_wbin[oh[w]] ? "claim" : sh_lab[oh[w]][oc[w]];
          dl[w] = (char*)(toxic(t) ? "" : t);
        }
        lab = dl;
        float last = n ? e->end[n - 1] : 0;
        for (int c = 0; c < NCHIP; ++c) {
          chip[c][0] = 0;
          if (!e->cp[c]) continue;
          int k2 = arc_at2_live_utt(L, c, e->cp[c], ch_n[c], e->cthr[c], n, last, e->audio_s);
          if (k2 >= 0 && !(c == 1 && !strcmp(ch_lab[c][k2], "<none>"))) snprintf(chip[c], 96, "%s", ch_lab[c][k2]);
        }
        free(cand), free(prow), free(wb), free(oh), free(oc);
      }
      sc_frame(s, n, e->text, lab, chip, 0, e->audio_s);
      free(dl);
    }
  }
  arc_at2_live_free(L);
}

static int parse_list(const char* s, double* v, int cap) {
  int n = 0;
  char buf[256];
  snprintf(buf, sizeof buf, "%s", s);
  for (char* t = strtok(buf, ","); t && n < cap; t = strtok(NULL, ",")) v[n++] = atof(t);
  return n;
}

int main(int argc, char** argv) {
  if (argc < 3) {
    fprintf(stderr, "usage: %s V2_DIR a.wav [...] [--list f] [--grid \"m;k;L;N;first\"] [--margin m] [--hold k] ...\n", argv[0]);
    return 2;
  }
  const char* dir = argv[1];
  const char* la = "70,6";
  const char* grid = NULL;
  int chunk_ms = 100, threads = 1, uncal = 0, raw_only = 0, library = 0;
  arc_at2_live_params P;
  arc_at2_live_defaults(&P);
  int setp = 0;
  char** files = calloc((size_t)argc + 1, sizeof(char*));
  int nf = 0;
  char* listbuf = NULL;
  for (int i = 2; i < argc; ++i) {
    const char* a = argv[i];
    const char* v = i + 1 < argc ? argv[i + 1] : NULL;
    if (!strcmp(a, "--raw")) raw_only = 1;
    else if (!strcmp(a, "--uncalibrated")) uncal = 1;
    else if (!strcmp(a, "--library")) library = 1;
    else if (!strcmp(a, "--margin") && v) P.margin = (float)atof(v), setp |= 1, i++;
    else if (!strcmp(a, "--hold") && v) P.hold = atoi(v), setp |= 2, i++;
    else if (!strcmp(a, "--commit") && v) P.commit_s = (float)atof(v), setp |= 4, i++;
    else if (!strcmp(a, "--min-words") && v) P.utt_min_words = atoi(v), setp |= 8, i++;
    else if (!strcmp(a, "--pause") && v) P.utt_pause_s = (float)atof(v), setp |= 16, i++;
    else if (!strcmp(a, "--first") && v) P.first_show = atoi(v), setp |= 32, i++;
    else if (!strcmp(a, "--grid") && v) grid = v, i++;
    else if (!strcmp(a, "--lookahead") && v) la = v, i++;
    else if (!strcmp(a, "--chunk-ms") && v) chunk_ms = atoi(v), i++;
    else if (!strcmp(a, "--threads") && v) threads = atoi(v), i++;
    else if (!strcmp(a, "--list") && v) {
      size_t n = 0;
      if (arc_read_file(v, &listbuf, &n)) return fprintf(stderr, "cannot read %s\n", v), 1;
      int cnt = 1;
      for (size_t k = 0; k < n; ++k) cnt += listbuf[k] == '\n';
      files = realloc(files, sizeof(char*) * (size_t)(argc + cnt + 1));
      for (char* t = strtok(listbuf, "\n"); t; t = strtok(NULL, "\n"))
        if (*t) files[nf++] = t;
      i++;
    } else files[nf++] = argv[i];
  }
  char err[512];
  arc_at2* m = arc_at2_create(dir, threads, err, sizeof err);
  if (!m) return fprintf(stderr, "create: %s\n", err), 1;
  if (uncal) arc_at2_set_calibration(m, 0);
  if (!setp && !grid) {   /* the model folder's own display defaults (calibration.json "stream") */
    arc_at2_stream_config c0;
    memset(&c0, 0, sizeof c0);
    (void)c0;
  }
  arc_at2_stream_config c;
  memset(&c, 0, sizeof c);
  c.lookahead = la;
  c.raw_partial_tags = !library;
  c.no_events = 1;
  c.on_output = on_rec;
  if (library) {
    c.hold_margin = P.margin > 0 ? P.margin : -1, c.hold_updates = P.hold, c.commit_s = P.commit_s;
    c.utt_min_words = P.utt_min_words > 0 ? P.utt_min_words : -1, c.utt_pause_s = P.utt_pause_s > 0 ? P.utt_pause_s : -1;
    c.first_show = P.first_show ? P.first_show : -1;
  }
  rec_t* recs = calloc((size_t)nf + 1, sizeof(rec_t));
  int nrec = 0;
  for (int f = 0; f < nf; ++f) {
    int sr = 0;
    size_t n = 0;
    float* pcm = wav_read(files[f], &n, &sr);
    if (!pcm || sr != 16000) {
      fprintf(stderr, "skip %s (16 kHz WAV expected)\n", files[f]);
      free(pcm);
      continue;
    }
    c.user = &recs[nrec++];
    arc_at2_stream* st = arc_at2_stream_open(m, &c);
    if (!st) return fprintf(stderr, "stream: %s\n", arc_last_error()), 1;
    size_t step = (size_t)(16 * chunk_ms);
    for (size_t o = 0; o < n; o += step) arc_at2_stream_push(st, pcm + o, o + step <= n ? step : n - o);
    float* sil = calloc(16000, sizeof(float));
    arc_at2_stream_push(st, sil, 16000);
    free(sil);
    arc_at2_stream_finish(st);
    arc_at2_stream_close(st);
    free(pcm);
  }
  /* raw (the recording as the model read it; with --library: the library's own display) */
  score_t* s = calloc(1, sizeof *s);
  replay(recs, nrec, NULL, s);
  report(s, library ? "library" : uncal ? "raw_uncalibrated" : "raw", library ? &P : NULL);
  free(s);
  if (!raw_only && !library) {
    double gm[16], gk[16], gl[16], gn[16], gf[4];
    int nm = 1, nk = 1, nl = 1, nn = 1, nfi = 1;
    gm[0] = P.margin, gk[0] = P.hold, gl[0] = P.commit_s, gn[0] = P.utt_min_words, gf[0] = P.first_show;
    if (grid) {
      char buf[512];
      snprintf(buf, sizeof buf, "%s", grid);
      char* part[5] = {0};
      int np = 0;
      for (char* t = buf; np < 5; ++np) {
        part[np] = t;
        char* q = strchr(t, ';');
        if (!q) {
          np++;
          break;
        }
        *q = 0;
        t = q + 1;
      }
      if (np > 0 && *part[0]) nm = parse_list(part[0], gm, 16);
      if (np > 1 && *part[1]) nk = parse_list(part[1], gk, 16);
      if (np > 2 && *part[2]) nl = parse_list(part[2], gl, 16);
      if (np > 3 && *part[3]) nn = parse_list(part[3], gn, 16);
      if (np > 4 && *part[4]) nfi = parse_list(part[4], gf, 4);
    }
    for (int a = 0; a < nm; ++a)
      for (int b = 0; b < nk; ++b)
        for (int l = 0; l < nl; ++l)
          for (int q = 0; q < nn; ++q)
            for (int fi = 0; fi < nfi; ++fi) {
              arc_at2_live_params Q = P;
              Q.margin = (float)gm[a], Q.hold = (int)gk[b], Q.commit_s = (float)gl[l], Q.utt_min_words = (int)gn[q];
              Q.first_show = (int)gf[fi];
              score_t* t = calloc(1, sizeof *t);
              replay(recs, nrec, &Q, t);
              report(t, "display", &Q);
              free(t->lats), free(t->fr), free(t);
            }
  }
  arc_at2_destroy(m);
  return 0;
}
