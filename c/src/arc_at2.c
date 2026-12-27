/* Arc Transcriber v2 in libarc's public API (arc_at2_* in arc.h): the ASR part (arc_at2_asr.h, when built in) gives
 * the words and encoder frames, the tag layer (arc_at2_tags.h) every head, the linker (arc_at2_link.h) the names;
 * results are ordinary arc_result values (tags on words and spans as in v1) plus arc_utt_heads.
 * Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE. */
#define _POSIX_C_SOURCE 200809L   /* lstat with -std=c11 on glibc */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef _WIN32
#include <sys/stat.h>
#endif

#include "arc_at2_hnum.h"
#include "arc_at2_link.h"
#include "arc_at2_listen.h"
#include "arc_at2_search.h"
#include "arc_at2_live.h"
#include "arc_at2_tags.h"
#include "arc_ctype.h"
#include "arc_engine.h"
#include "arc_text.h"
#if defined(__has_include)
#if __has_include("arc_at2_asr.h")
#include "arc_at2_asr.h"
#define AT2_HAVE_ASR 1
#endif
#endif

/* calibration.json "word_times". A streaming recogniser writes a word some time after it is said: start_late_s is that delay.
 * Its end is only the last written piece, so an end is at least start + len_s + len_letter_s per letter. cover_*: the
 * margins of arc_at2_word_cover. All measured on speech with known word times, per lookahead (it changes the delay). */
typedef struct {
  char lookahead[16];   /* "" = whatever the lookahead (1step Arc Mini, which has none) */
  int fix, cover;       /* has a start correction / has cover margins */
  float start_late_s, end_late_s, len_s, len_letter_s;
  float before_s, after_s, pause_s;
} word_times;
enum { WT_MAX = 8 };

struct arc_at2 {
  char* dir;              /* NULL: loaded from blobs only (no folder) */
  arc_pool* pool;
  int threads;
  arc_at2_tags* tags;     /* NULL when the config leaves ARC_AT2_TAGS out */
  arc_at2_linker* linker; /* NULL when the config leaves ARC_AT2_LINKER out, or the package has none */
  char* linker_why;       /* why there is none, for arc_at2_set_names */
  arc_at2_list* list;
  void* asr;   /* arc_at2_asr*, opened at arc_at2_open (ARC_AT2_ASR) or on first use (default components) */
  int asr_tried;
  arc_at2_hindi* hindi;   /* arc_at2_set_hindi / ARC_AT2_HINDI: translate each final (off by default) */
  int hindi_num;          /* its config's num_placeholders */
  int hindi_int8;         /* the Hindi step graph loaded is the 8-bit one (-1: no Hindi) */
  int keep_trunk;         /* arc_at2_keep_trunk: the trunk rows in each result */
  char lookahead[16];     /* arc_at2_set_lookahead; empty = the ASR config's default */
  /* arc_at2_open */
  int components;         /* ARC_AT2_* actually requested (0 = the default: tags + linker, ASR on first use) */
  int precision, load, hindi_beam;
  unsigned char* out_on;  /* per tag head: reported (the config's heads), NULL = all */
  unsigned char* sound_on;  /* per tag head: read by a second pass without the words (arc_at2_set_sound_only), NULL = none */
  int n_streams;          /* open streams (at most one) */
  char* model_name;       /* MANIFEST.json name / model_version / min_libarc ("" when absent) */
  char* model_version;
  char* min_libarc;
  arc_at2_live_params live;   /* live display defaults: built in, then calibration.json "stream" */
  word_times wt[WT_MAX];      /* calibration.json "word_times"; n_wt 0 without it (times as the recogniser wrote them) */
  int n_wt;
  /* 1step Arc Mini: asr/ is a Moonshine transcript model (asr/config.json format "arc-at2-asr-moonshine"), run by libarc's
   * own C (arc_create_ex ARC_TRANSCRIPT_ONLY); the tag layer reads its encoder states pooled to 80 ms (arc_encode_frames80).
   * No ONNX Runtime needed. */
  int asr_moon;
  arc_engine* moon;
  int moon_tried;
  int search;                        /* arc_at2_set_names_search: 0 as the package says, 1 on, 2 off */
  arc_at2_rule rule;                 /* the linker file's, or the built-in one */
  float listen_start, listen_cont;   /* arc_at2_set_listen: 0 = off */
  char** listen;                     /* the list's names and aliases, as given and in lower case */
  int* listen_e;                     /* the entry each belongs to */
  int n_listen;
  arc_listen_link* heard;            /* the listening finds of the utterance being read out */
  int n_heard;
};

/* ------------------------------------------------------------------ errors (arc_last_error / arc_last_error_code) */
#define FAIL_NULL(code, ...) do { arc_seterr_code(code, __VA_ARGS__); return NULL; } while (0)
#define FAIL_INT(code, ...) do { arc_seterr_code(code, __VA_ARGS__); return -1; } while (0)
/* keep the message an inner call left, give it a category (ARC_E_OTHER when the inner call set none) */
static void tag_err(int code) {
  if (!arc_geterr_code()) arc_seterr_code_only(code);
  if (!arc_geterr()[0]) arc_seterr("%s", arc_error_name(code));
}

/* ------------------------------------------------------------------ word times */
static float wt_num(const arc_json* s, const char* key, float hi) {
  float v = (float)arc_json_num(arc_json_get(s, key), 0.0);
  return v > 0 && v <= hi ? v : 0.0f;   /* absent, negative, NaN or absurd: 0 */
}

static void load_word_times(arc_at2* m, const char* dir) {
  const arc_json* cal = m->tags ? arc_at2_tags_calibration_json(m->tags) : NULL;
  arc_json* own = NULL;
  if (!m->tags && dir) {   /* the recogniser alone: read the file here */
    char p[4096];
    char* js = NULL;
    size_t jn = 0;
    snprintf(p, sizeof p, "%s/calibration.json", dir);
    FILE* f = arc_vfs_find(p) ? NULL : fopen(p, "rb");
    if (f) fclose(f);
    if ((f || arc_vfs_find(p)) && !arc_read_file(p, &js, &jn)) cal = own = arc_json_parse(js, jn);
    arc_free(js);
    arc_clearerr();
  }
  const arc_json *all = cal ? arc_json_get(cal, "word_times") : NULL, *by = arc_json_get(all, "lookahead");
  int n = !all ? 0 : by ? (by->type == ARC_JOBJ ? by->n : 0) : 1;
  for (int i = 0; i < n && m->n_wt < WT_MAX; ++i) {
    const arc_json* w = by ? &by->items[i] : all;
    word_times* o = &m->wt[m->n_wt++];
    *o = (word_times){.start_late_s = wt_num(w, "start_late_s", 2), .end_late_s = wt_num(w, "end_late_s", 2),
                         .len_s = wt_num(w, "len_s", 1), .len_letter_s = wt_num(w, "len_letter_s", 0.5f),
                         .before_s = wt_num(w, "cover_before_s", 5), .after_s = wt_num(w, "cover_after_s", 5),
                         .pause_s = wt_num(w, "cover_pause_s", 5)};
    if (by) snprintf(o->lookahead, sizeof o->lookahead, "%s", by->keys[i]);
    o->fix = o->start_late_s > 0;
    o->cover = o->before_s > 0 && o->after_s > 0;
  }
  arc_json_free(own);
}

/* the values for the lookahead in use; NULL: not measured, times stay as they are */
static const word_times* wt_now(const arc_at2* m) {
  const char* la = "";
#ifdef AT2_HAVE_ASR
  if (m->asr) la = arc_at2_asr_lookahead((const arc_at2_asr*)m->asr);
#endif
  if (!la[0]) la = m->lookahead;
  for (int i = 0; i < m->n_wt; ++i)
    if (!m->wt[i].lookahead[0] || !strcmp(m->wt[i].lookahead, la)) return &m->wt[i];
  return NULL;
}

static int letters(const char* t) {
  int n = 0;
  for (; *t && n < 12; ++t) {
    unsigned char c = (unsigned char)*t;
    n += (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c >= 0xC0;
  }
  return n;
}

/* The times to report for the recogniser's words: starts moved back by the known delay, ends at least as long as the
 * word needs. Starts never go below `lo` (the start of the sound, or the end of the utterance before) or out of order;
 * an end never passes the next word's start or `hi` (the audio so far). The model itself never reads word times. */
static void fix_word_times(const arc_at2* m, arc_ext_word* w, int n, float lo, float hi) {
  const word_times* t = wt_now(m);
  if (!t || !t->fix) return;
  for (int i = 0; i < n; ++i) {
    w[i].start -= t->start_late_s;
    if (w[i].start < lo) w[i].start = lo;
    if (i && w[i].start < w[i - 1].start) w[i].start = w[i - 1].start;
  }
  for (int i = 0; i < n; ++i) {
    float need = w[i].start + t->len_s + t->len_letter_s * letters(w[i].text), e = w[i].end - t->end_late_s;
    if (e < need) e = need;
    float top = i + 1 < n ? w[i + 1].start : hi;
    if (e > top) e = top;
    w[i].end = e < w[i].start ? w[i].start : e;
  }
}

int arc_at2_word_times(const arc_at2* m) {
  const word_times* t = m ? wt_now(m) : NULL;
  if (t || !m || m->asr || m->lookahead[0]) return t && t->fix;
  for (int i = 0; i < m->n_wt; ++i)   /* the recogniser is not open yet, so its default lookahead is not known */
    if (m->wt[i].fix) return 1;
  return 0;
}

const char* arc_at2_clip_end(const arc_at2* m) {
  return m && (!m->components || (m->components & ARC_AT2_ASR)) ? "none" : NULL;
}

int arc_at2_word_cover(const arc_at2* m, const arc_ext_word* w, int n, int first, int last, float audio_s, float* from, float* to) {
  arc_clearerr();
  if (!m || !w || !from || !to || first < 0 || last < first || last >= n)
    FAIL_INT(ARC_E_ARG, "arc_at2_word_cover: NULL argument or words %d..%d of %d", first, last, n);
  const word_times* t = wt_now(m);
  if (!t || !t->cover)
    FAIL_INT(ARC_E_UNSUPPORTED, "arc_at2_word_cover: this model package has no measured margins for its lookahead (calibration.json word_times)");
  if (!(w[first].start >= 0) || !(w[last].end >= w[last].start)) FAIL_INT(ARC_E_ARG, "arc_at2_word_cover: the words have no times");
  float s = w[first].start, e = w[last].end;
  /* into the pause before and after (at most pause_s), and always the margin */
  float a = first > 0 ? w[first - 1].end : 0.0f, b = last + 1 < n ? w[last + 1].start : audio_s > 0 ? audio_s : e + t->pause_s;
  if (a < s - t->pause_s) a = s - t->pause_s;
  if (b > e + t->pause_s) b = e + t->pause_s;
  if (a > s - t->before_s) a = s - t->before_s;
  if (b < e + t->after_s) b = e + t->after_s;
  if (audio_s > 0 && b > audio_s) b = audio_s;
  *from = a < 0 ? 0 : a;
  *to = b > *from ? b : *from;
  return 0;
}

const char* arc_error_name(int code) {
  switch (code) {
    case ARC_OK: return "ok";
    case ARC_E_ARG: return "invalid argument";
    case ARC_E_MODEL: return "model file missing or malformed";
    case ARC_E_VERSION: return "model / library version mismatch";
    case ARC_E_UNSUPPORTED: return "not built in or not loaded";
    case ARC_E_STATE: return "wrong state for this call";
    case ARC_E_NOMEM: return "out of memory";
    case ARC_E_RUNTIME: return "inference failed";
    default: return "error";
  }
}

int arc_at2_set_lookahead(arc_at2* m, const char* lookahead) {
  arc_clearerr();
  if (!m) FAIL_INT(ARC_E_ARG, "arc_at2_set_lookahead: NULL model");
  if (lookahead && strlen(lookahead) >= sizeof m->lookahead) FAIL_INT(ARC_E_ARG, "arc_at2_set_lookahead: \"%.40s\" is not a lookahead (\"70,1\" or \"70,6\")", lookahead);
  if (m->n_streams) FAIL_INT(ARC_E_STATE, "arc_at2_set_lookahead: a stream is open on this model (close it first)");
  snprintf(m->lookahead, sizeof m->lookahead, "%s", lookahead ? lookahead : "");
#ifdef AT2_HAVE_ASR
  arc_at2_asr_destroy((arc_at2_asr*)m->asr);
#endif
  m->asr = NULL;
  m->asr_tried = 0;
  return 0;
}

static int file_exists(const char* p) {
  if (arc_vfs_find(p)) return 1;
  FILE* f = fopen(p, "rb");
  if (f) fclose(f);
  return f != NULL;
}

/* the Hindi step graph for a precision: the requested one where both files exist, else the one that does */
static int hindi_pick_int8(const char* dir, int precision) {
  char p[1200];
  snprintf(p, sizeof p, "%s/hindi/hindi_step.onnx", dir);
  int f32 = file_exists(p);
  snprintf(p, sizeof p, "%s/hindi/hindi_step.int8.onnx", dir);
  int i8 = file_exists(p);
  if (f32 && i8) return precision == ARC_AT2_PRECISION_INT8;
  return i8;
}

/* asr/config.json says the ASR is a Moonshine transcript model (1step Arc Mini) */
static int asr_is_moon(const char* dir) {
  if (!dir) return 0;
  char p[1200];
  snprintf(p, sizeof p, "%s/asr/config.json", dir);
  char* t = NULL;
  size_t n = 0;
  if (arc_read_file(p, &t, &n)) return 0;
  arc_json* j = arc_json_parse(t, n);
  int k = j && !strcmp(arc_json_str(arc_json_get(j, "format"), ""), "arc-at2-asr-moonshine");
  arc_json_free(j);
  arc_free(t);
  return k;
}

static void listen_apply(arc_at2* m) {
  int on = m->listen_cont > 0 && m->n_listen > 0;
  arc_set_bias(m->moon, on ? (const char* const*)m->listen : NULL, on ? m->n_listen : 0);
  if (m->listen_cont > 0) arc_set_bias_strength(m->moon, m->listen_start, m->listen_cont);
  arc_set_bias_whole(m->moon, on);
}

static void listen_free(arc_at2* m) {
  for (int i = 0; i < m->n_listen; ++i) arc_free(m->listen[i]);
  arc_free(m->listen);
  arc_free(m->listen_e);
  m->listen = NULL;
  m->listen_e = NULL;
  m->n_listen = 0;
}

static void listen_add(arc_at2* m, const char* x, int entry) {
  if (!x || !x[0]) return;
  m->listen_e[m->n_listen] = m->listen_e[m->n_listen + 1] = entry;
  m->listen[m->n_listen++] = arc_strdup(x);
  char* y = arc_strdup(x);
  for (char* c = y; *c; ++c) *c = (char)arc_tolower((unsigned char)*c);
  m->listen[m->n_listen++] = y;   /* build_bias drops doubles */
}

static void listen_list(arc_at2* m, const arc_name_entry* names, int n) {
  listen_free(m);
  int k = 0;
  for (int i = 0; i < n; ++i) k += 1 + (names[i].n_aliases > 0 ? names[i].n_aliases : 0);
  if (k) m->listen = arc_calloc(sizeof(char*) * (size_t)(2 * k)), m->listen_e = arc_calloc(sizeof(int) * (size_t)(2 * k));
  for (int i = 0; i < n; ++i) {
    listen_add(m, names[i].name, i);
    for (int j = 0; j < names[i].n_aliases; ++j) listen_add(m, names[i].aliases[j], i);
  }
  if (m->moon && m->listen_cont > 0) listen_apply(m);
}

int arc_at2_set_names_search(arc_at2* m, int on) {
  arc_clearerr();
  if (!m) FAIL_INT(ARC_E_ARG, "arc_at2_set_names_search: NULL model");
  m->search = on ? 1 : 2;
  return 0;
}

int arc_at2_set_listen(arc_at2* m, float start, float cont) {
  arc_clearerr();
  if (!m || !(start >= 0) || !(cont >= 0)) FAIL_INT(ARC_E_ARG, "arc_at2_set_listen: NULL model or a strength < 0");
  m->listen_start = start;
  m->listen_cont = cont;
  if (m->moon) listen_apply(m);
  return 0;
}

static arc_engine* at2_moon(arc_at2* m) {
  if (m->moon) return m->moon;
  if (m->moon_tried) {
    arc_seterr_code(ARC_E_MODEL, "the Moonshine ASR failed to load earlier (see the first error)");
    return NULL;
  }
  m->moon_tried = 1;
  char p[1200], err[512] = "";
  snprintf(p, sizeof p, "%s/asr", m->dir);
  m->moon = arc_create_ex(p, m->threads, ARC_TRANSCRIPT_ONLY, err, sizeof err);
  if (!m->moon) arc_seterr_code(ARC_E_MODEL, "ASR (%s): %s", p, err[0] ? err : arc_geterr());
  if (m->moon) listen_apply(m);
  return m->moon;
}

/* the Moonshine ASR on pcm: words (times from the clip start), and the tag layer's 80 ms frames (*H, *T) */
static arc_result* moon_words(arc_at2* m, const float* pcm, size_t n, int beams, int one_utt, int listen, float** H, int* T) {
  arc_engine* e = at2_moon(m);
  if (!e) return NULL;
  arc_options to;
  memset(&to, 0, sizeof to);
  to.domain = "unknown";
  to.words = 1;
  to.beams = beams;
  to.one_utterance = one_utt;
  to.bias_names = listen;
  arc_result* t = arc_transcribe(e, pcm, n, &to);
  if (!t) {
    arc_seterr_code(ARC_E_RUNTIME, "Moonshine ASR: %s", arc_last_error());
    return NULL;
  }
  if (H) {
    int D = 0;
    *H = arc_encode_frames80(e, pcm, n, T, &D);
    if (!*H) {
      arc_result_free(t);
      arc_seterr_code(ARC_E_RUNTIME, "Moonshine encoder: %s", arc_last_error());
      return NULL;
    }
  }
  return t;
}

static arc_ext_word* moon_ext(const arc_result* t, float off, int* nw) {
  int k = 0;
  for (int u = 0; u < t->n_utts; ++u) k += t->utts[u].n_words;
  arc_ext_word* ew = arc_malloc(sizeof(arc_ext_word) * (size_t)(k + 1));
  k = 0;
  for (int u = 0; u < t->n_utts; ++u)
    for (int w = 0; w < t->utts[u].n_words; ++w) {
      const arc_word* x = &t->utts[u].words[w];
      ew[k++] = (arc_ext_word){x->text, x->start + off, x->end + off};
    }
  *nw = k;
  return ew;
}

#define LISTEN_SIM .65   /* chosen on half of the speakers of the confirmation set */
#define LISTEN_LEAD .05f   /* a second entry this close: unsure */
/* listening: read the finished pcm a second time with the list, and keep the listed names it holds as links to the plain
 * words ew (m->heard, for the read-out that follows). The transcript itself stays as it is. */
static void moon_listen(arc_at2* m, const float* pcm, size_t n, const arc_ext_word* ew, int nw, int beams, int one_utt) {
  if (!(m->listen_cont > 0) || !m->n_listen || !nw) return;
  arc_result* u = moon_words(m, pcm, n, beams, one_utt, 1, NULL, NULL);
  if (!u) {
    arc_clearerr();
    return;
  }
  int nh = 0;
  arc_ext_word* eh = moon_ext(u, 0, &nh);
  m->n_heard = arc_at2_listen_links(ew, nw, eh, nh, m->listen, m->listen_e, m->n_listen, LISTEN_SIM, &m->heard);
  arc_free(eh);
  arc_result_free(u);
}
static void heard_clear(arc_at2* m) {
  arc_free(m->heard);
  m->heard = NULL;
  m->n_heard = 0;
}

int arc_at2_set_hindi(arc_at2* m, int on, const arc_at2_hindi_config* c, char* err, size_t err_len) {
  arc_clearerr();
  if (err && err_len) err[0] = 0;
  if (!m) FAIL_INT(ARC_E_ARG, "arc_at2_set_hindi: NULL model");
  if (m->n_streams) FAIL_INT(ARC_E_STATE, "arc_at2_set_hindi: a stream is open on this model (close it first)");
  arc_at2_hindi_free(m->hindi);
  m->hindi = NULL;
  m->hindi_int8 = -1;
  if (!on) return 0;
  int rc = -1;
  if (!m->tags) arc_seterr_code(ARC_E_STATE, "Hindi needs the tag layer (ARC_AT2_TAGS in arc_at2_config.components)");
  else if (!m->dir) arc_seterr_code(ARC_E_UNSUPPORTED, "Hindi needs a model folder (its ONNX graphs cannot be loaded from blobs)");
  else {
    arc_at2_hindi_config d;
    if (!c) {
      arc_at2_hindi_config_default(&d);
      d.threads = m->threads;
      d.int8 = hindi_pick_int8(m->dir, m->precision);
      if (m->hindi_beam > 0) d.beam = m->hindi_beam;
      c = &d;
    }
    char p[1200], e2[1024] = "";
    snprintf(p, sizeof p, "%s/hindi", m->dir);
    m->hindi = arc_at2_hindi_create(p, c, e2, sizeof e2);
    m->hindi_num = c->num_placeholders;
    if (m->hindi) {
      m->hindi_int8 = hindi_pick_int8(m->dir, c->int8 ? ARC_AT2_PRECISION_INT8 : ARC_AT2_PRECISION_FP32);
      rc = 0;
    } else
      arc_seterr_code(strstr(e2, "without ONNX Runtime") ? ARC_E_UNSUPPORTED : ARC_E_MODEL, "%s", e2[0] ? e2 : "Hindi head: load failed");
  }
  if (rc && err && err_len) snprintf(err, err_len, "%s", arc_last_error());
  return rc;
}

void arc_at2_keep_trunk(arc_at2* m, int on) {
  if (m) m->keep_trunk = on;
}

int arc_at2_set_calibration(arc_at2* m, int on) {
  if (!m) return -1;
  arc_at2_tags_set_calibrated(m->tags, on);
  return arc_at2_tags_calibrated(m->tags);
}
int arc_at2_calibration(const arc_at2* m) { return m ? arc_at2_tags_calibrated(m->tags) : 0; }

int arc_model_kind(const char* dir) {
  char p[1200];
  snprintf(p, sizeof p, "%s/tags/tags.json", dir);
  if (file_exists(p)) return ARC_MODEL_AT2;
  snprintf(p, sizeof p, "%s/asr/config.json", dir);
  if (file_exists(p)) {   /* an ASR-only v2 folder */
    char* t = NULL;
    size_t n = 0;
    int k = ARC_MODEL_UNKNOWN;
    if (!arc_read_file(p, &t, &n)) {
      arc_json* j = arc_json_parse(t, n);
      if (j && !strncmp(arc_json_str(arc_json_get(j, "format"), ""), "arc-at2-asr", 11)) k = ARC_MODEL_AT2;
      arc_json_free(j);
      arc_free(t);
    }
    if (k) return k;
  }
  snprintf(p, sizeof p, "%s/config.json", dir);
  char* t = NULL;
  size_t n = 0;
  if (arc_read_file(p, &t, &n)) return ARC_MODEL_UNKNOWN;
  arc_json* j = arc_json_parse(t, n);
  arc_free(t);
  int k = ARC_MODEL_V1;
  if (!j) k = ARC_MODEL_UNKNOWN;
  else if (!strcmp(arc_json_str(arc_json_get(arc_json_get(j, "backbone"), "type"), ""), "nft2")) k = ARC_MODEL_NFT2;
  arc_json_free(j);
  return k;
}

/* ------------------------------------------------------------------ versions */
/* "1.6.0" -> 1006000 (major * 1e6 + minor * 1e3 + patch, each part capped at 999); -1 if not a version */
static long version_num(const char* v) {
  if (!v || !*v) return -1;
  long part[3] = {0, 0, 0};
  int k = 0;
  const char* p = v;
  if (*p == 'v') p++;
  if (*p < '0' || *p > '9') return -1;
  while (*p && k < 3) {
    if (*p >= '0' && *p <= '9') {
      long x = 0;
      while (*p >= '0' && *p <= '9') x = x * 10 + (*p++ - '0');
      part[k] = x > 999 ? 999 : x;
    } else if (*p == '.') {
      k++;
      p++;
    } else
      break;   /* "-rc1", "+build": ignored */
  }
  return part[0] * 1000000L + part[1] * 1000L + part[2];
}

int arc_version_compare(const char* a, const char* b) {
  long x = version_num(a), y = version_num(b);
  return x < y ? -1 : x > y ? 1 : 0;
}

/* MANIFEST.json (optional): model_version, min_libarc. 0 / -1 (ARC_E_VERSION / ARC_E_MODEL). */
static int read_manifest(arc_at2* m, const char* dir) {
  m->model_name = arc_strdup("");
  m->model_version = arc_strdup("");
  m->min_libarc = arc_strdup("");
  char p[1200];
  snprintf(p, sizeof p, "%s/MANIFEST.json", dir ? dir : "");
  if (!file_exists(p)) return 0;   /* bundles without a manifest load as before */
  char* t = NULL;
  size_t n = 0;
  if (arc_read_file(p, &t, &n)) FAIL_INT(ARC_E_MODEL, "%s: unreadable", p);
  arc_json* j = arc_json_parse(t, n);
  arc_free(t);
  if (!j) FAIL_INT(ARC_E_MODEL, "%s: not valid JSON", p);
  const char* nm = arc_json_str(arc_json_get(j, "name"), "");
  const char* mv = arc_json_str(arc_json_get(j, "model_version"), "");
  const char* ml = arc_json_str(arc_json_get(j, "min_libarc"), "");
  arc_free(m->model_name), arc_free(m->model_version), arc_free(m->min_libarc);
  m->model_name = arc_strdup(nm);
  m->model_version = arc_strdup(mv);
  m->min_libarc = arc_strdup(ml);
  arc_json_free(j);
  if (m->min_libarc[0]) {
    if (version_num(m->min_libarc) < 0) FAIL_INT(ARC_E_MODEL, "%s: min_libarc \"%.40s\" is not a version (MAJOR.MINOR.PATCH)", p, m->min_libarc);
    if (arc_version_compare(ARC_VERSION, m->min_libarc) < 0)
      FAIL_INT(ARC_E_VERSION,
               "model %s%s%s needs libarc >= %s, but this libarc is %s: update libarc (rebuild from a newer arc_transcriber, "
               "or a newer prebuilt release), or use a model bundle made for libarc %s",
               m->model_name[0] ? m->model_name : (dir ? dir : "(blobs)"), m->model_version[0] ? " " : "", m->model_version,
               m->min_libarc, ARC_VERSION, ARC_VERSION);
  }
  return 0;
}

/* ------------------------------------------------------------------ load config */
void arc_at2_config_default(arc_at2_config* c) {
  if (!c) return;
  memset(c, 0, sizeof *c);
  c->components = ARC_AT2_COMPONENTS_DEFAULT;
  c->precision = ARC_AT2_PRECISION_AUTO;
  c->threads = 4;
  c->hindi_beam = 0;
  c->hindi_num_placeholders = -1;
  c->load = ARC_AT2_LOAD_MMAP;
}

#ifdef AT2_HAVE_ASR
static arc_at2_asr* at2_asr(arc_at2* m);
#endif

/* the names linker's file: linker_q4 (a small name table; libraries before 1.8.4 cannot read it and, by its own name, do not
 * try) before linker; NULL: neither is there */
static const char* linker_file(const char* dir, const arc_at2_config* c) {
  static const char* N[] = {"linker_q4.safetensors", "linker.safetensors"};
  char p[1200];
  for (int k = 0; k < 2; ++k) {
    if (dir) {
      snprintf(p, sizeof p, "%s/tags/%s", dir, N[k]);
      if (file_exists(p)) return N[k];
    }
    snprintf(p, sizeof p, "tags/%s", N[k]);
    for (int i = 0; i < c->n_blobs; ++i)
      if (c->blobs[i].path && !strcmp(c->blobs[i].path, p)) return N[k];
  }
  return NULL;
}

static arc_at2* open_impl(const char* dir, const arc_at2_config* c) {
  int comp = c->components;
  if (comp & ~(ARC_AT2_ASR | ARC_AT2_TAGS | ARC_AT2_LINKER | ARC_AT2_HINDI))
    FAIL_NULL(ARC_E_ARG, "arc_at2_config.components: unknown bits 0x%x (ARC_AT2_ASR | ARC_AT2_TAGS | ARC_AT2_LINKER | ARC_AT2_HINDI)", comp);
  int eff = comp ? comp : ARC_AT2_TAGS | ARC_AT2_LINKER;
  if ((eff & ARC_AT2_LINKER) && !(eff & ARC_AT2_TAGS))
    FAIL_NULL(ARC_E_ARG, "arc_at2_config.components: ARC_AT2_LINKER needs ARC_AT2_TAGS (names are linked from the tag layer's entity spans)");
  if ((eff & ARC_AT2_HINDI) && !(eff & ARC_AT2_TAGS))
    FAIL_NULL(ARC_E_ARG, "arc_at2_config.components: ARC_AT2_HINDI needs ARC_AT2_TAGS (the Hindi head reads the tag trunk)");
  if (c->n_heads > 0 && !(eff & ARC_AT2_TAGS)) FAIL_NULL(ARC_E_ARG, "arc_at2_config.heads: the tag heads need ARC_AT2_TAGS");
  if (c->n_heads > 0 && !c->heads) FAIL_NULL(ARC_E_ARG, "arc_at2_config.heads: NULL with n_heads %d", c->n_heads);
  if (c->precision < ARC_AT2_PRECISION_AUTO || c->precision > ARC_AT2_PRECISION_FP32)
    FAIL_NULL(ARC_E_ARG, "arc_at2_config.precision: %d (ARC_AT2_PRECISION_AUTO / _INT8 / _FP32)", c->precision);
  if (c->load != ARC_AT2_LOAD_MMAP && c->load != ARC_AT2_LOAD_READ)
    FAIL_NULL(ARC_E_ARG, "arc_at2_config.load: %d (ARC_AT2_LOAD_MMAP / _READ)", c->load);
  if (c->threads < 0) FAIL_NULL(ARC_E_ARG, "arc_at2_config.threads: %d (0 = 4)", c->threads);
  if (c->n_blobs < 0 || (c->n_blobs > 0 && !c->blobs)) FAIL_NULL(ARC_E_ARG, "arc_at2_config.blobs: NULL with n_blobs %d", c->n_blobs);
  if (c->lookahead && strlen(c->lookahead) >= 16) FAIL_NULL(ARC_E_ARG, "arc_at2_config.lookahead: \"%.40s\" (\"70,1\" or \"70,6\")", c->lookahead);
  if (!dir && !c->n_blobs) FAIL_NULL(ARC_E_ARG, "arc_at2_open: no model folder and no blobs");
  if (!dir && (eff & (ARC_AT2_ASR | ARC_AT2_HINDI)))
    FAIL_NULL(ARC_E_UNSUPPORTED, "arc_at2_open: ASR and Hindi need a model folder (their ONNX graphs cannot be loaded from blobs); "
                                 "from blobs, load ARC_AT2_TAGS | ARC_AT2_LINKER");
  arc_at2* m = arc_calloc(sizeof *m);
  if (!m) {
    tag_err(ARC_E_NOMEM);
    return NULL;
  }
  m->threads = c->threads > 0 ? c->threads : 4;
  m->dir = dir ? arc_strdup(dir) : NULL;
  m->components = comp;
  m->precision = c->precision;
  m->load = c->load;
  m->hindi_beam = c->hindi_beam;
  m->hindi_int8 = -1;
  char p[1200];
  if (c->lookahead) snprintf(m->lookahead, sizeof m->lookahead, "%s", c->lookahead);
  if (read_manifest(m, dir)) goto fail;
  m->asr_moon = asr_is_moon(dir);
  if (!comp) {   /* the default components: a model that ships no names linker (1step Arc Mini) loads without it */
    int has = linker_file(dir, c) != NULL;
    if (!has) {
      eff &= ~ARC_AT2_LINKER;
      int there = 0;
#ifndef _WIN32
      struct stat st;   /* a link to nowhere, or no permission */
      for (int k = 0; dir && k < 2; ++k) {
        snprintf(p, sizeof p, "%s/tags/%s", dir, k ? "linker.safetensors" : "linker_q4.safetensors");
        there |= !lstat(p, &st);
      }
#endif
      m->linker_why = arc_strdup(there ? "the names linker file (tags/linker*.safetensors) is there but cannot be opened: check its permissions or its link"
                                       : "this package has no names linker (tags/linker_q4.safetensors): it is an optional download");
    }
  }
  m->pool = arc_pool_create(m->threads);
  if (eff & ARC_AT2_TAGS) {
    snprintf(p, sizeof p, "%s/tags", dir ? dir : "");
    if (!(m->tags = arc_at2_tags_load(p))) {
      tag_err(ARC_E_MODEL);
      goto fail;
    }
  }
  if (eff & ARC_AT2_LINKER) {
    snprintf(p, sizeof p, "%s/tags", dir ? dir : "");
    if ((m->linker = arc_at2_linker_load(p, linker_file(dir, c)))) {
      m->rule = arc_at2_rule_read(arc_at2_linker_meta(m->linker, "names_rule"), arc_at2_linker_meta(m->linker, "names_search"));
    } else if (comp) {   /* asked for by name */
      tag_err(ARC_E_MODEL);
      goto fail;
    } else {             /* an extra: the model works without it, as if the file were absent */
      char why[1400];
      snprintf(why, sizeof why, "the names linker could not be read: %s; download the file again", arc_geterr());
      m->linker_why = arc_strdup(why);
      eff &= ~ARC_AT2_LINKER;
      arc_clearerr();
    }
  }
  /* heads: what is reported (the config's list) and what is computed (that plus what the linker / Hindi read) */
  if (m->tags && c->n_heads > 0) {
    int nh = arc_at2_tags_n_heads(m->tags);
    m->out_on = arc_calloc((size_t)nh + 1);
    unsigned char* run = arc_calloc((size_t)nh + 1);
    for (int i = 0; i < c->n_heads; ++i) {
      int h = c->heads[i] ? arc_at2_tags_head_index(m->tags, c->heads[i]) : -1;
      if (h < 0) {
        char known[700] = "";
        for (int k = 0; k < nh && strlen(known) < sizeof known - 40; ++k)
          snprintf(known + strlen(known), sizeof known - strlen(known), "%s%s", k ? " " : "", arc_at2_tags_head(m->tags, k)->name);
        arc_free(run);
        arc_seterr_code(ARC_E_ARG, "arc_at2_config.heads: no head \"%.60s\" in this model (heads: %s)", c->heads[i] ? c->heads[i] : "(null)", known);
        goto fail;
      }
      m->out_on[h] = run[h] = 1;
    }
    int he = arc_at2_tags_head_index(m->tags, "ent"), hn = arc_at2_tags_head_index(m->tags, "num");
    if (m->linker && he >= 0) run[he] = 1;
    if ((eff & ARC_AT2_HINDI) && c->hindi_num_placeholders != 0 && hn >= 0) run[hn] = 1;
    arc_at2_tags_enable(m->tags, run);
    arc_free(run);
  }
  if ((comp & ARC_AT2_ASR) && m->asr_moon) {
    if (!at2_moon(m)) goto fail;
  }
#ifdef AT2_HAVE_ASR
  else if (comp & ARC_AT2_ASR) {
    if (!at2_asr(m)) {
      tag_err(ARC_E_MODEL);
      goto fail;
    }
  }
#else
  else if (comp & ARC_AT2_ASR) {
    arc_seterr_code(ARC_E_UNSUPPORTED, "ARC_AT2_ASR: this libarc was built without ONNX Runtime (build with make ARC_ORT=/path/to/onnxruntime, "
                                       "or use a prebuilt release), so it can only tag text");
    goto fail;
  }
#endif
  if (eff & ARC_AT2_HINDI) {
    arc_at2_hindi_config hc;
    arc_at2_hindi_config_default(&hc);
    hc.threads = m->threads;
    hc.int8 = hindi_pick_int8(dir, m->precision);
    if (c->hindi_beam > 0) hc.beam = c->hindi_beam;
    if (c->hindi_num_placeholders >= 0) hc.num_placeholders = c->hindi_num_placeholders;
    if (arc_at2_set_hindi(m, 1, &hc, NULL, 0)) goto fail;
  }
  /* calibration.json: the model folder (or a blob), else tags/; used unless c->calibration < 0 */
  if (m->tags && c->calibration >= 0) {
    int rc = 1;
    snprintf(p, sizeof p, "%s/calibration.json", dir ? dir : "");
    if ((rc = arc_at2_tags_load_calibration(m->tags, p)) == 1) {
      snprintf(p, sizeof p, "%s/tags/calibration.json", dir ? dir : "");
      rc = arc_at2_tags_load_calibration(m->tags, p);
    }
    if (rc < 0) {
      tag_err(ARC_E_MODEL);
      goto fail;
    }
    if (rc == 1 && c->calibration > 0) {
      arc_seterr_code(ARC_E_MODEL, "arc_at2_config.calibration = 1: no calibration.json in the model folder");
      goto fail;
    }
    arc_at2_tags_set_abstain(m->tags, c->abstain > 0);
  }
  if (c->calibration >= 0) load_word_times(m, dir);
  arc_at2_live_defaults(&m->live);
  if (m->tags) arc_at2_live_from_json(arc_at2_tags_calibration_json(m->tags), &m->live);
  return m;
fail:
  {
    char keep[1024];
    int code = arc_geterr_code();
    snprintf(keep, sizeof keep, "%s", arc_last_error());
    arc_at2_destroy(m);
    arc_seterr_code(code ? code : ARC_E_OTHER, "%s", keep);
  }
  return NULL;
}

arc_at2* arc_at2_open(const char* dir, const arc_at2_config* c, char* err, size_t err_len) {
  arc_clearerr();
  if (err && err_len) err[0] = 0;
  arc_at2_config d;
  if (!c) {
    arc_at2_config_default(&d);
    c = &d;
  }
  /* blobs and the load mode apply to the files libarc reads itself, during this call on this thread */
  arc_vfs_set(dir ? dir : "", (const arc_vfs_entry*)c->blobs, c->n_blobs, c->load == ARC_AT2_LOAD_READ);
  arc_at2* m = open_impl(dir, c);
  arc_vfs_clear();
  if (!m && err && err_len) snprintf(err, err_len, "%s", arc_last_error());
  return m;
}

arc_at2* arc_at2_create(const char* dir, int threads, char* err, size_t err_len) {
  arc_at2_config c;
  arc_at2_config_default(&c);
  c.threads = threads > 0 ? threads : 4;
  return arc_at2_open(dir, &c, err, err_len);
}

void arc_at2_destroy(arc_at2* m) {
  if (!m) return;
#ifdef AT2_HAVE_ASR
  arc_at2_asr_destroy((arc_at2_asr*)m->asr);
#endif
  arc_destroy(m->moon);
  listen_free(m);
  arc_at2_hindi_free(m->hindi);
  arc_at2_list_free(m->list);
  arc_at2_linker_free(m->linker);
  arc_free(m->linker_why);
  arc_at2_tags_free(m->tags);
  arc_pool_destroy(m->pool);
  arc_free(m->out_on);
  arc_free(m->sound_on);
  arc_free(m->model_name);
  arc_free(m->model_version);
  arc_free(m->min_libarc);
  arc_free(m->dir);
  arc_free(m);
}

int arc_at2_model_info(const arc_at2* m, arc_at2_info* out) {
  arc_clearerr();
  if (!m || !out) FAIL_INT(ARC_E_ARG, "arc_at2_model_info: NULL argument");
  memset(out, 0, sizeof *out);
  out->dir = m->dir;
  out->name = m->model_name;
  out->model_version = m->model_version[0] ? m->model_version : "unknown";
  out->min_libarc = m->min_libarc;
  out->libarc_version = ARC_VERSION;
  int comp = 0;
  if (m->asr || m->moon) comp |= ARC_AT2_ASR;
  if (m->tags) comp |= ARC_AT2_TAGS;
  if (m->linker) comp |= ARC_AT2_LINKER;
  if (m->hindi) comp |= ARC_AT2_HINDI;
  out->components = comp;
  out->asr_on_first_use = !m->components && (m->asr_moon ? !m->moon && !m->moon_tried : !m->asr && !m->asr_tried);
  out->lookahead = m->lookahead[0] ? m->lookahead : "default";
  out->hindi_int8 = m->hindi ? m->hindi_int8 : -1;
  out->load = m->load;
  out->threads = m->threads;
  int nh = m->tags ? arc_at2_tags_n_heads(m->tags) : 0, on = 0;
  for (int h = 0; h < nh; ++h) on += !m->out_on || m->out_on[h];
  out->n_heads = nh;
  out->n_heads_on = on;
  out->backend = arc_nft2_backend();
  return 0;
}

int arc_at2_n_heads(const arc_at2* m) { return m && m->tags ? arc_at2_tags_n_heads(m->tags) : 0; }

int arc_at2_head_desc(const arc_at2* m, int i, arc_at2_head_info* out) {
  arc_clearerr();
  if (!m || !out) FAIL_INT(ARC_E_ARG, "arc_at2_head_desc: NULL argument");
  if (!m->tags) FAIL_INT(ARC_E_STATE, "arc_at2_head_desc: the tag layer is not loaded");
  const arc_at2_head* hd = arc_at2_tags_head(m->tags, i);
  if (!hd) FAIL_INT(ARC_E_ARG, "arc_at2_head_desc: head %d of %d", i, arc_at2_tags_n_heads(m->tags));
  out->name = hd->name;
  out->kind = hd->kind_name;
  out->n = hd->n;
  out->labels = hd->labels;
  out->enabled = !m->out_on || m->out_on[i];
  out->computed = arc_at2_tags_enabled(m->tags, i);
  return 0;
}

int arc_at2_set_names(arc_at2* m, const arc_name_entry* names, int n) {
  arc_clearerr();
  if (!m) FAIL_INT(ARC_E_ARG, "arc_at2_set_names: NULL model");
  if (n < 0 || (n > 0 && !names)) FAIL_INT(ARC_E_ARG, "arc_at2_set_names: names NULL or n %d < 0", n);
  for (int i = 0; i < n; ++i)
    if (!names[i].name || !names[i].name[0]) FAIL_INT(ARC_E_ARG, "arc_at2_set_names: entry %d has no name", i);
  if (n > 0 && !m->linker && m->asr_moon && m->listen_cont > 0) {   /* listening only */
    listen_list(m, names, n);
    return 0;
  }
  if (n > 0 && !m->linker && m->linker_why) FAIL_INT(ARC_E_STATE, "arc_at2_set_names: %s", m->linker_why);
  if (n > 0 && !m->linker) FAIL_INT(ARC_E_STATE, "arc_at2_set_names: the names linker is not loaded (ARC_AT2_LINKER in arc_at2_config.components)");
  arc_at2_list* x = n > 0 ? arc_at2_list_new(m->linker, m->pool, names, n) : NULL;
  if (n > 0 && !x) {
    tag_err(ARC_E_MODEL);
    return -1;   /* the old list stays */
  }
  arc_at2_list_free(m->list);
  m->list = x;
  if (m->asr_moon) listen_list(m, names, n);
  return 0;
}

/* label pattern rules: entity span label -> a list kind, or NULL (not a linkable name) */
static int ends_with(const char* s, const char* e) {
  size_t a = strlen(s), b = strlen(e);
  return a >= b && !strcmp(s + a - b, e);
}
static const char* type_kind(const char* t) {
  static const char* R[][2] = {
      {"person|doctor_name|ENTITY_PERSON", "person"},
      {"team", "team"},
      {"organization|clinic_name|hotel_name|ENTITY_ORG|company", "organization"},
      {"place|location|country|city|$.state|continent|game_map|ENTITY_LOC|ENTITY_GPE", "place"},
      {"work_product|$.book", "work"},
      {"product|brand|device_name|vehicle_make|operating_system|project_name", "product"},
      {"event", "event"},
      {"law|legal_ref", "law"},
      {"ENTITY_LUNAR", "lunar_feature"},
      {"ENTITY_SPACECRAFT", "spacecraft"},
      {"ENTITY_CELESTIAL", "celestial"},
      {"ENTITY_MISSION", "mission"}};
  for (size_t r = 0; r < sizeof R / sizeof *R; ++r) {
    char buf[160];
    snprintf(buf, sizeof buf, "%s", R[r][0]);
    for (char* a = strtok(buf, "|"); a; a = strtok(NULL, "|"))
      if (a[0] == '$' ? ends_with(t, a + 1) : strstr(t, a) != NULL) return R[r][1];
  }
  return NULL;
}

/* word heads whose spans become arc_utt.tags, in arc_word.tag priority order */
static const char* SPAN_HEADS[] = {"ent", "num", "pii", "tox", "claim_w"};

typedef struct {
  const char* text;
  float start, end;   /* < 0: no times */
} wtime;

/* One Hindi decode of words with their numbers (sp, at most ARC_AT2_NUM_MARKERS) as markers: the trunk again on the marked
 * words (nothing marked: the rows there are), a decode that must emit every marker once. In the text, marker k is the two
 * bytes 1, 'A' + k. to NULL: from the words alone. */
static char* hindi_once(arc_at2* m, const float* H, int T, const char* const* words, int nw, const arc_at2_numspan* sp, int nsp,
                        const arc_at2_tag_out* to, const int* pc, const int* pw, int L, int beam) {
  static const char* const HOLD[ARC_AT2_NUM_MARKERS] = {"\1A", "\1B", "\1C", "\1D"};
  const arc_at2_tag_out* t2 = to;
  arc_at2_tag_out to2;
  int *pc2 = NULL, *pw2 = NULL, n2 = 0, nk = 0;
  if (!to || nsp) {
    char** w2 = arc_at2_number_mark(words, nw, sp, nsp, &n2);
    L = arc_at2_tags_pieces(m->tags, (const char* const*)w2, n2, &pc2, &pw2, &nk);
    arc_at2_words_free(w2, n2);
    if (arc_at2_tags_run(m->tags, m->pool, H, T, T, pc2, pw2, L, 0, &to2)) {
      arc_free(pc2);
      arc_free(pw2);
      return NULL;
    }
    t2 = &to2;
    pc = pc2;
    pw = pw2;
  }
  int need[16] = {0}, cap = 400;
  for (int k = 0; k < nsp; ++k) need[k] = 1;
  arc_at2_hindi_input in = {.cls = t2->trunk, .words = t2->W ? t2->trunk + (size_t)(1 + t2->T) * t2->D : NULL,
                            .n_words = t2->W, .pieces = pc, .piece_word = pw, .n_pieces = L,
                            .audio = t2->T ? t2->trunk + t2->D : NULL, .n_audio = t2->T, .need = need};
  int* ids = arc_malloc(sizeof(int) * (size_t)cap);
  int n = ids ? arc_at2_hindi_translate_ids(m->hindi, &in, beam, ids, cap) : -1;
  char* s = n >= 0 ? arc_at2_hindi_restore(m->hindi, ids, n < cap ? n : cap, HOLD, nsp) : NULL;
  arc_free(ids);
  if (t2 == &to2) arc_at2_tag_out_free(&to2);
  arc_free(pc2);
  arc_free(pw2);
  return s;
}

/* where to end a part that starts at word a and may hold the spans before k1 only: after a sentence, else after a comma,
 * else before "and" / "but" / "then" / "or"; -1: nowhere */
static int hindi_cut(const char* const* w, int a, const arc_at2_numspan* sp, int k0, int k1) {
  int best = -1, rank = 0;
  for (int c = a + 1; c <= sp[k1].i0; ++c) {
    int inside = 0;
    for (int k = k0; k < k1; ++k) inside |= c > sp[k].i0 && c < sp[k].i1;
    if (inside) continue;
    const char *x = w[c - 1], *y = w[c];
    char e = x[0] ? x[strlen(x) - 1] : 0;
    int r = e && strchr(".?!", e) ? 3 : e && strchr(",;:", e) ? 2 : !strcmp(y, "and") || !strcmp(y, "but") || !strcmp(y, "then") || !strcmp(y, "or") ? 1 : 0;
    if (r && r >= rank) best = c, rank = r;
  }
  return best;
}

/* The Hindi of one final. num_placeholders: every number of the English is a marker while it is translated and comes back
 * digit for digit; more numbers than markers: in parts; a Hindi whose numbers are not those of the English is made once more
 * with the small numbers marked too, and else held back (hb->hindi_why). Without any number: the rows as they are. */
static char* hindi_final(arc_at2* m, const float* H, int T, const char** words, int nw, const arc_at2_tag_out* to,
                         const arc_at2_decoded* d, const int* pc, const int* pw, int L, int beam, arc_arena* A, arc_utt_heads_b* hb) {
  arc_at2_tags* tg = m->tags;
  if (!m->hindi_num) {
    arc_at2_hindi_input in = {.cls = to->trunk, .words = to->W ? to->trunk + (size_t)(1 + to->T) * to->D : NULL,
                              .n_words = to->W, .pieces = pc, .piece_word = pw, .n_pieces = L,
                              .audio = to->T ? to->trunk + to->D : NULL, .n_audio = to->T};
    return arc_at2_hindi_translate(m->hindi, &in, beam);
  }
  if (!arc_at2_number_words(words, nw)) return hindi_once(m, H, T, words, nw, NULL, 0, to, pc, pw, L, beam);
  /* the num head's label per word ("" = none): which numbers are clock times */
  int hn = arc_at2_tags_head_index(tg, "num");
  const char** gate = arc_calloc(sizeof(char*) * (size_t)(to->W + 1));
  for (int w = 0; w < to->W; ++w) {
    gate[w] = "";
    if (hn >= 0 && d->p[hn]) {
      const arc_at2_head* hd = arc_at2_tags_head(tg, hn);
      const float* row = d->p[hn] + (size_t)w * hd->n;
      int c = 0;
      for (int k = 1; k < hd->n; ++k)
        if (row[k] > row[c]) c = k;
      if (c > 0) gate[w] = hd->labels[c];
    }
  }
  char* out = NULL;
  for (int all = 0, err = 0; all < 2 && !out && !err; ++all) {
    arc_at2_numspan* sp = arc_calloc(sizeof *sp * (size_t)(nw + 1));
    int ns = arc_at2_number_spans(words, nw, gate, to->W, all, sp, nw), ok = ns >= 0, na = 0, open = -1;
    if (ns < 0) ns = 0;
    int* at = arc_arena_alloc(A, sizeof(int) * (size_t)(2 * ns + 2));
    size_t cap = 1, l = 0;
    out = arc_calloc(1);
    for (int a = 0, k = 0; ok && a < nw;) {
      int k1 = ns - k > ARC_AT2_NUM_MARKERS ? k + ARC_AT2_NUM_MARKERS : ns, b = nw;
      if (k1 < ns && (b = hindi_cut(words, a, sp, k, k1)) < 0) {
        ok = 0;
        hb->hindi_why = "too_many_numbers";
        break;
      }
      while (k1 > k && sp[k1 - 1].i0 >= b) k1--;
      int whole = a == 0 && b == nw;
      arc_at2_numspan q[ARC_AT2_NUM_MARKERS];
      size_t more = 2;
      for (int i = k; i < k1; ++i) q[i - k] = sp[i], q[i - k].i0 -= a, q[i - k].i1 -= a, more += strlen(sp[i].text);
      char* s = hindi_once(m, whole ? H : NULL, whole ? T : 0, words + a, b - a, q, k1 - k, whole ? to : NULL, pc, pw, L, beam);
      if (!s) {
        ok = 0, err = 1;
        break;
      }
      if (!arc_at2_number_check(s, words + a, b - a, q, k1 - k)) {
        ok = 0;
        hb->hindi_why = "numbers_differ";
        arc_free(s);
        break;
      }
      char* grown = arc_malloc(cap += strlen(s) + more);
      memcpy(grown, out, l + 1);
      arc_free(out);
      out = grown;
      if (l) out[l++] = ' ';
      for (const char* p = s; *p; ++p) {
        if (*p != 1) {
          out[l++] = *p;
          continue;
        }
        int i = k + *++p - 'A';
        size_t t = strlen(sp[i].text);
        if (i == ns - 1) open = (int)l;
        at[na++] = (int)l;
        memcpy(out + l, sp[i].text, t);
        at[na++] = (int)(l += t);
      }
      out[l] = 0;
      arc_free(s);
      a = b;
      k = k1;
    }
    if (ok) {
      hb->hindi_why = NULL;
      hb->hindi_num = at;
      hb->n_hindi_num = na / 2;
      if (arc_at2_number_open(words, nw)) {   /* the last number, when only "and" or "point" follow it; else unknown: from the start */
        int e = ns ? sp[ns - 1].i1 : 0;
        hb->hindi_open = ns && open >= 0 && !arc_at2_number_words(words + e, nw - e) && arc_at2_number_open(words, e) ? open + 1 : 1;
      }
    } else {
      arc_free(out);
      out = NULL;
    }
    for (int i = 0; i < ns; ++i) arc_free(sp[i].text);
    arc_free(sp);
  }
  arc_free(gate);
  return out;
}

/* the live display policy over one read-out of an open utterance (arc_at2_stream TAGS / LIVE records) */
typedef struct {
  arc_at2_live* L;
  float edge;               /* live edge (audio s) */
  unsigned char* stable;    /* out: per word (malloc'd), n */
  int n;
  const arc_at2_word* raw;  /* the recogniser's own times: the policy counts from when a word was written */
} live_ctx;

/* utterance-label slots of the display: the chips a live view shows */
static const char* LIVE_UTT[] = {"intent2", "act", "emo", "subject"};

/* Rewrites d's word-head spans and the chip heads' labels / shown flags to what the display policy shows */
static void live_apply(live_ctx* lc, const arc_at2_tags* tg, arc_at2_decoded* d, const wtime* ws, int nw) {
  int nh = arc_at2_tags_n_heads(tg), nsh = (int)(sizeof SPAN_HEADS / sizeof *SPAN_HEADS);
  int W = nw;
  arc_at2_live_cand* cand = arc_calloc(sizeof *cand * (size_t)(W + 1));
  const float** prow = arc_calloc(sizeof(float*) * (size_t)(W + 1) * (size_t)(nh ? nh : 1));
  const float** thr = arc_calloc(sizeof(float*) * (size_t)(nh + 1));
  float* wb = arc_calloc(sizeof(float) * (size_t)(2 * (W + 1) * nsh + 2 * nsh));   /* WBIN rows as [1 - p, p] */
  float* wt = wb + (size_t)2 * (W + 1) * nsh;
  const char** text = arc_malloc(sizeof(char*) * (size_t)(W + 1));
  float* end = arc_malloc(sizeof(float) * (size_t)(W + 1));
  int* oh = arc_malloc(sizeof(int) * (size_t)(W + 1));
  int* oc = arc_malloc(sizeof(int) * (size_t)(W + 1));
  arc_free(lc->stable);
  lc->stable = arc_calloc((size_t)W + 1);
  lc->n = W;
  for (int w = 0; w < W; ++w) text[w] = ws[w].text, end[w] = lc->raw ? lc->raw[w].end : ws[w].end, cand[w] = (arc_at2_live_cand){-1, 0, 0.0f};
  for (int k = 0; k < nsh; ++k) {
    int h = arc_at2_tags_head_index(tg, SPAN_HEADS[k]);
    if (h < 0 || !d->p[h]) continue;
    const arc_at2_head* hd = arc_at2_tags_head(tg, h);
    int R = d->rows[h] < W ? d->rows[h] : W;
    if (hd->kind == ARC_AT2_WORD) {
      thr[h] = d->thr ? d->thr[h] : NULL;
      for (int w = 0; w < R; ++w) prow[(size_t)w * nh + h] = d->p[h] + (size_t)w * hd->n;
    } else if (hd->kind == ARC_AT2_WBIN) {
      float* t2 = wt + 2 * k;
      t2[0] = 2.0f;
      t2[1] = d->thr && d->thr[h] ? d->thr[h][0] : 0.5f;
      thr[h] = t2;
      for (int w = 0; w < R; ++w) {
        float* r = wb + ((size_t)k * (W + 1) + w) * 2;
        r[1] = d->p[h][w];
        r[0] = 1.0f - r[1];
        prow[(size_t)w * nh + h] = r;
      }
    }
  }
  /* each word's candidate: the first span over it in SPAN_HEADS order (the decode's own rule and thresholds) */
  for (int k = 0; k < nsh; ++k) {
    int h = arc_at2_tags_head_index(tg, SPAN_HEADS[k]);
    if (h < 0) continue;
    for (int i = 0; i < d->n_spans; ++i) {
      const arc_at2_span* sp = &d->spans[i];
      if (sp->head != h) continue;
      for (int w = sp->w0; w < sp->w1 && w < W; ++w)
        if (cand[w].head < 0 && prow[(size_t)w * nh + h]) cand[w] = (arc_at2_live_cand){h, sp->label, prow[(size_t)w * nh + h][sp->label]};
    }
  }
  arc_at2_live_words(lc->L, W, text, end, cand, prow, nh, thr, lc->edge, oh, oc, lc->stable);
  /* new span list: the non-word spans as they were, then runs of one displayed (head, class) */
  int ns = 0;
  arc_at2_span* sp = arc_malloc(sizeof(arc_at2_span) * (size_t)(d->n_spans + W + 1));
  for (int i = 0; i < d->n_spans; ++i) {
    const arc_at2_head* hd = arc_at2_tags_head(tg, d->spans[i].head);
    if (hd->kind != ARC_AT2_WORD && hd->kind != ARC_AT2_WBIN) sp[ns++] = d->spans[i];
  }
  for (int w = 0; w < W;) {
    if (oh[w] < 0) {
      w++;
      continue;
    }
    int j = w;
    double ps = 0;
    while (j < W && oh[j] == oh[w] && oc[j] == oc[w]) {
      const float* r = prow[(size_t)j * nh + oh[w]];
      ps += r ? r[oc[w]] : 0;
      j++;
    }
    sp[ns++] = (arc_at2_span){oh[w], oc[w], w, j, (float)(ps / (j - w))};
    w = j;
  }
  arc_free(d->spans);
  d->spans = sp;
  d->n_spans = ns;
  /* utterance labels */
  float last = !nw ? 0.0f : lc->raw ? lc->raw[nw - 1].end : ws[nw - 1].end;
  for (int k = 0; k < (int)(sizeof LIVE_UTT / sizeof *LIVE_UTT); ++k) {
    int h = arc_at2_tags_head_index(tg, LIVE_UTT[k]);
    if (h < 0 || !d->p[h]) continue;
    const arc_at2_head* hd = arc_at2_tags_head(tg, h);
    if (hd->kind != ARC_AT2_CLS && hd->kind != ARC_AT2_SOFT) continue;
    float t = d->thr && d->thr[h] ? d->thr[h][0] : 0.0f;
    int c = arc_at2_live_utt(lc->L, k, d->p[h], hd->n, t, nw, last, lc->edge);
    if (c < 0) d->shown[h] = 0;
    else d->shown[h] = 1, d->label[h] = c;
  }
  arc_free(cand);
  arc_free(prow);
  arc_free(thr);
  arc_free(wb);
  arc_free(text);
  arc_free(end);
  arc_free(oh);
  arc_free(oc);
}

/* hindi_beam: -1 no Hindi, 0 the engine's config (when arc_at2_set_hindi is on), > 0 that beam width */
/* ASR only (no tag layer loaded): the words and their times */
static arc_result* words_only(const wtime* ws, int nw, const char* text, float t0, float t1, double tw0) {
  arc_result_build* R = arc_result_new(1);
  arc_utt_build* u = &R->u[0];
  u->start = t0;
  u->end = t1;
  u->text = arc_strdup(text);
  u->n_words = nw;
  u->words = arc_malloc(sizeof(char*) * (size_t)(nw + 1));
  for (int i = 0; i < nw; ++i) u->words[i] = arc_strdup(ws[i].text);
  u->n_aw = nw;
  u->aw = arc_calloc(sizeof(arc_wordb) * (size_t)(nw + 1));
  for (int i = 0; i < nw; ++i)
    u->aw[i] = (arc_wordb){.w = arc_strdup(ws[i].text), .start = ws[i].start, .end = ws[i].end, .tag = -1};
  u->spans = arc_calloc(sizeof(arc_span));
  return arc_result_finish(R, t1 - t0, (float)(arc_time_ms() - tw0));
}

static int head_out(const arc_at2* m, int h) { return h >= 0 && (!m->out_on || m->out_on[h]); }

/* The heads of arc_at2_set_sound_only: the tag layer once more on the same frames without the words; its logits replace those of `to`. */
static int sound_pass(arc_at2* m, const float* H, const float* E, int T, arc_at2_tag_out* to) {
  arc_at2_tags* tg = m->tags;
  int nh = arc_at2_tags_n_heads(tg), any = 0;
  unsigned char* was = arc_malloc((size_t)nh * 2 + 1);
  if (!was) return -1;
  unsigned char* on = was + nh;
  for (int h = 0; h < nh; ++h) {
    was[h] = (unsigned char)arc_at2_tags_enabled(tg, h);
    on[h] = was[h] && m->sound_on[h] && to->logits[h];
    any |= on[h];
  }
  int rc = 0;
  if (any) {
    arc_at2_tag_out snd;
    arc_at2_tags_enable(tg, on);
    rc = arc_at2_tags_run_early(tg, m->pool, H, E, T, T, NULL, NULL, 0, 0, &snd);
    arc_at2_tags_enable(tg, was);
    if (!rc) {
      for (int h = 0; h < nh; ++h)
        if (on[h] && snd.logits[h] && snd.rows[h] == to->rows[h]) {
          float* x = to->logits[h];
          to->logits[h] = snd.logits[h];
          snd.logits[h] = x;
        }
      arc_at2_tag_out_free(&snd);
    }
  }
  arc_free(was);
  return rc;
}

int arc_at2_set_sound_only(arc_at2* m, const char* const* heads, int n) {
  arc_clearerr();
  if (!m || n < 0 || (n && !heads)) FAIL_INT(ARC_E_ARG, "arc_at2_set_sound_only: model or heads NULL");
  if (!m->tags) FAIL_INT(ARC_E_STATE, "arc_at2_set_sound_only: the tag layer is not loaded");
  if (m->n_streams) FAIL_INT(ARC_E_STATE, "arc_at2_set_sound_only: a stream is open on this model");
  unsigned char* on = NULL;
  if (n) {
    on = arc_calloc((size_t)arc_at2_tags_n_heads(m->tags) + 1);
    if (!on) FAIL_INT(ARC_E_NOMEM, "arc_at2_set_sound_only: out of memory");
  }
  for (int i = 0; i < n; ++i) {
    int h = heads[i] ? arc_at2_tags_head_index(m->tags, heads[i]) : -1;
    const arc_at2_head* hd = h >= 0 ? arc_at2_tags_head(m->tags, h) : NULL;
    if (!hd || hd->kind == ARC_AT2_WORD || hd->kind == ARC_AT2_WBIN) {
      arc_free(on);
      FAIL_INT(ARC_E_ARG, "arc_at2_set_sound_only: %s is not an utterance or frame head of this model", heads[i] ? heads[i] : "NULL");
    }
    on[h] = 1;
  }
  arc_free(m->sound_on);
  m->sound_on = on;
  return 0;
}

/* names with arc_at2_set_names_search: every run of words that sounds like a list entry, tagged or not, by the strict rule;
 * then the tagged names that got no entry, as not_in_list. heard is always the words as transcribed. */
static void names_search(arc_at2* m, arc_result_build* R, const arc_at2_decoded* d, int he, const char* const* words, const wtime* ws, const float* st, int W) {
  arc_arena* A = R->arena;
  const arc_at2_head* hd = arc_at2_tags_head(m->tags, he);
  arc_at2_offer* of;
  int no = arc_at2_list_offers(m->list, words, W, &of), S = 0, cap = no + d->n_spans + 1;
  arc_at2_find* sp = arc_calloc(sizeof *sp * (size_t)cap);
  const arc_at2_span** tag = arc_calloc(sizeof(void*) * (size_t)cap);
  for (int i = 0; i < no; ++i) sp[S++] = (arc_at2_find){of[i].a, of[i].b, 0, of[i].sim, ARC_AT2_ABSTAIN, -1, 0, 0};
  for (int i = 0; i < d->n_spans; ++i) {
    const arc_at2_span* s = &d->spans[i];
    if (s->head != he || s->w1 - s->w0 > 8 || !type_kind(hd->labels[s->label])) continue;
    int j = 0;
    while (j < no && (sp[j].a != s->w0 || sp[j].b != s->w1)) ++j;
    if (j == no) j = S++, sp[j] = (arc_at2_find){s->w0, s->w1, 0, -1, ARC_AT2_ABSTAIN, -1, 0, 0};
    sp[j].tagged = 1;
    tag[j] = s;
  }
  arc_free(of);
  if (S) {
    int(*w2)[2] = arc_malloc(sizeof(int[2]) * (size_t)S);
    const char** heard = arc_malloc(sizeof(char*) * (size_t)S);
    for (int i = 0; i < S; ++i) {
      w2[i][0] = sp[i].a, w2[i][1] = sp[i].b;
      size_t len = 1;
      for (int w = sp[i].a; w < sp[i].b; ++w) len += strlen(words[w]) + 1;
      char* h = arc_arena_alloc(A, len);
      h[0] = 0;
      for (int w = sp[i].a; w < sp[i].b; ++w) {
        if (w > sp[i].a) strcat(h, " ");
        strcat(h, words[w]);
      }
      heard[i] = h;
    }
    arc_at2_link_res* res = arc_calloc(sizeof *res * (size_t)S);
    arc_at2_find* f = arc_malloc(sizeof *f * (size_t)(2 * S));
    arc_at2_link_spans(m->linker, m->pool, m->list, st, W, (const int(*)[2])w2, S, heard, res);
    if (arc_at2_list_size(m->list) > m->rule.whole_n)
      for (int i = 0; i < S; ++i)
        if (res[i].n_cand) sp[i].whole = arc_at2_list_whole(m->list, res[i].cand[0], heard[i]);
    int n = arc_at2_search_decide(&m->rule, sp, res, S, arc_at2_list_size(m->list), f), kept = n;
    for (int i = 0; i < S; ++i) {   /* tagged names without an entry stay visible */
      int over = !sp[i].tagged;
      for (int j = 0; j < kept; ++j) over |= f[j].a < sp[i].b && f[j].b > sp[i].a;
      if (over) continue;
      f[n] = sp[i];
      f[n].state = ARC_AT2_NOT_IN_LIST;
      f[n].entry = -1;
      f[n++].p = res[i].p_not_in_list;
    }
    for (int i = 1; i < n; ++i)   /* word order */
      for (int j = i; j > 0 && f[j].a < f[j - 1].a; --j) {
        arc_at2_find t = f[j];
        f[j] = f[j - 1];
        f[j - 1] = t;
      }
    arc_name* nm = arc_arena_alloc(A, sizeof(arc_name) * (size_t)(n + 1));
    memset(nm, 0, sizeof(arc_name) * (size_t)(n + 1));
    for (int i = 0; i < n; ++i) {
      arc_name* x = &nm[i];
      int k = 0;
      while (sp[k].a != f[i].a || sp[k].b != f[i].b) ++k;
      const char* best = res[k].n_cand ? arc_arena_strdup(A, arc_at2_list_name(m->list, res[k].cand[0])) : NULL;
      x->start = ws[f[i].a].start;
      x->end = ws[f[i].b - 1].end;
      x->tag = tag[k] ? arc_arena_strdup(A, hd->labels[tag[k]->label]) : "LIST_TERM";
      x->heard = heard[k];
      x->kb_index = f[i].state == ARC_AT2_LINKED ? f[i].entry : -1;
      x->entity = x->kb_index >= 0 ? best : NULL;
      x->state = arc_at2_state_name(f[i].state);
      x->p = f[i].p;
      x->model_entity = best;
      x->model_p = res[k].n_cand ? res[k].cand_p[0] : -1.0f;
      x->src = sp[k].sim >= 0 ? "list" : "model";
      x->snap_score = -1.0f;
      x->span_p = tag[k] ? tag[k]->p : -1.0f;
      x->show = 1;
      x->n_words = f[i].b - f[i].a;
      arc_word* aw = arc_arena_alloc(A, sizeof(arc_word) * (size_t)(x->n_words + 1));
      memset(aw, 0, sizeof(arc_word) * (size_t)(x->n_words + 1));
      for (int w = 0; w < x->n_words; ++w) {
        aw[w].text = arc_arena_strdup(A, words[f[i].a + w]);
        aw[w].start = ws[f[i].a + w].start;
        aw[w].end = ws[f[i].a + w].end;
        aw[w].tag = x->tag;
        aw[w].tag_begin = w == 0;
        aw[w].conf = -1.0f;
      }
      x->words = aw;
      x->candidate = f[i].state == ARC_AT2_ABSTAIN ? best : NULL;   /* unsure: what it may be */
      x->candidate_kb_index = f[i].state == ARC_AT2_ABSTAIN ? f[i].entry : -1;
      x->candidate_p = f[i].state == ARC_AT2_ABSTAIN ? f[i].p : -1.0f;
    }
    R->names = nm;
    R->n_names = n;
    arc_free(res);
    arc_free(f);
    arc_free(w2);
    arc_free(heard);
  }
  arc_free(sp);
  arc_free(tag);
}

/* the listening finds beside the names already there: a linked name stays, an unlinked one on the same words gives way */
static void names_heard(arc_at2* m, arc_result_build* R, const char* const* words, const wtime* ws, int nw) {
  arc_arena* A = R->arena;
  arc_name* nm = arc_arena_alloc(A, sizeof(arc_name) * (size_t)(R->n_names + m->n_heard + 1));
  int n = 0;
  unsigned char* used = arc_calloc((size_t)m->n_heard + 1);
  float eps = 1e-4f;
  for (int i = 0; i < m->n_heard; ++i) {
    const arc_listen_link* h = &m->heard[i];
    if (h->b > nw) used[i] = 1;
    for (int j = 0; j < R->n_names && !used[i]; ++j) {
      const arc_name* x = &R->names[j];
      used[i] = x->kb_index >= 0 && x->start < ws[h->b - 1].end - eps && x->end > ws[h->a].start + eps;
    }
  }
  for (int j = 0; j < R->n_names; ++j) {
    const arc_name* x = &R->names[j];
    int gone = 0;
    for (int i = 0; i < m->n_heard; ++i)
      if (!used[i]) gone |= x->start < ws[m->heard[i].b - 1].end - eps && x->end > ws[m->heard[i].a].start + eps;
    if (!gone) nm[n++] = *x;
  }
  for (int i = 0; i < m->n_heard; ++i) {
    if (used[i]) continue;
    const arc_listen_link* h = &m->heard[i];
    int e = m->listen_e[h->name], first = 0, sure = h->sim - h->second > LISTEN_LEAD;
    while (m->listen_e[first] != e) ++first;   /* the entry's name as given comes first */
    arc_name* x = &nm[n++];
    memset(x, 0, sizeof *x);
    size_t len = 1;
    for (int w = h->a; w < h->b; ++w) len += strlen(words[w]) + 1;
    char* t = arc_arena_alloc(A, len);
    t[0] = 0;
    arc_word* aw = arc_arena_alloc(A, sizeof(arc_word) * (size_t)(h->b - h->a + 1));
    memset(aw, 0, sizeof(arc_word) * (size_t)(h->b - h->a + 1));
    for (int w = h->a; w < h->b; ++w) {
      if (w > h->a) strcat(t, " ");
      strcat(t, words[w]);
      aw[w - h->a] = (arc_word){.text = arc_arena_strdup(A, words[w]), .start = ws[w].start, .end = ws[w].end, .tag = "LIST_TERM", .tag_begin = w == h->a, .conf = -1.0f};
    }
    x->start = ws[h->a].start;
    x->end = ws[h->b - 1].end;
    x->tag = "LIST_TERM";
    x->heard = t;
    x->model_entity = arc_arena_strdup(A, m->listen[first]);
    x->entity = sure ? x->model_entity : NULL;
    x->kb_index = sure ? e : -1;
    x->state = arc_at2_state_name(sure ? ARC_AT2_LINKED : ARC_AT2_ABSTAIN);
    x->p = h->sim;
    x->model_p = -1.0f;
    x->src = "listen";
    x->snap_score = x->span_p = -1.0f;
    x->show = 1;
    x->n_words = h->b - h->a;
    x->words = aw;
    x->candidate = sure ? NULL : x->model_entity;
    x->candidate_kb_index = sure ? -1 : e;
    x->candidate_p = sure ? -1.0f : h->sim;
  }
  for (int i = 1; i < n; ++i)
    for (int j = i; j > 0 && nm[j].start < nm[j - 1].start; --j) {
      arc_name t = nm[j];
      nm[j] = nm[j - 1];
      nm[j - 1] = t;
    }
  arc_free(used);
  R->names = nm;
  R->n_names = n;
}

/* E: the encoder's early layers for models that read them (arc_at2_tags_run_early), or NULL */
static arc_result* run_ex(arc_at2* m, const float* H, const float* E, int T, const wtime* ws, int nw, const char* text, float t0, float t1,
                          const arc_options* o, int hindi_beam, live_ctx* lc) {
  double tw0 = arc_time_ms();
  if (!m->tags) return words_only(ws, nw, text, t0, t1, tw0);
  int want_names = o ? o->names || !o->trunk : 1;   /* NULL options: names when a list is set */
  int want_events = o ? o->events : 1;
  arc_at2_tags* tg = m->tags;
  const char** words = arc_malloc(sizeof(char*) * (size_t)(nw + 1));
  for (int i = 0; i < nw; ++i) words[i] = ws[i].text;
  int *pc = NULL, *pw = NULL, nwk = 0;
  int L = arc_at2_tags_pieces(tg, words, nw, &pc, &pw, &nwk);
  arc_at2_tag_out to;
  if (arc_at2_tags_run_early(tg, m->pool, H, E, T, T, pc, pw, L, 0, &to)) {
    arc_free(words), arc_free(pc), arc_free(pw);
    tag_err(ARC_E_RUNTIME);
    return NULL;
  }
  if (m->sound_on && H && T > 0 && L > 0 && sound_pass(m, H, E, T, &to)) {
    arc_at2_tag_out_free(&to);
    arc_free(words), arc_free(pc), arc_free(pw);
    tag_err(ARC_E_RUNTIME);
    return NULL;
  }
  arc_at2_decoded d;
  arc_at2_tags_decode(tg, &to, &d);
  if (lc && lc->L) live_apply(lc, tg, &d, ws, nw);
  arc_result_build* R = arc_result_new(1);
  arc_arena* A = R->arena;
  arc_utt_build* u = &R->u[0];
  u->start = t0;
  u->end = t1;
  u->text = arc_strdup(text);
  u->n_words = nw;
  u->words = arc_malloc(sizeof(char*) * (size_t)(nw + 1));
  for (int i = 0; i < nw; ++i) u->words[i] = arc_strdup(ws[i].text);
  u->n_aw = nw;
  u->aw = arc_calloc(sizeof(arc_wordb) * (size_t)(nw + 1));
  for (int i = 0; i < nw; ++i)
    u->aw[i] = (arc_wordb){.w = arc_strdup(ws[i].text), .start = ws[i].start, .end = ws[i].end, .tag = -1};
  /* spans of the word heads -> tags (v2 label strings) and the words' tag (first head in SPAN_HEADS order wins) */
  int ns = 0;
  for (int i = 0; i < d.n_spans; ++i) {
    const arc_at2_head* hd = arc_at2_tags_head(tg, d.spans[i].head);
    if (hd->kind == ARC_AT2_WORD || hd->kind == ARC_AT2_WBIN) ns++;
  }
  u->spans = arc_calloc(sizeof(arc_span) * (size_t)(ns + 1));
  float* word_p = arc_arena_alloc(A, sizeof(float) * (size_t)(nw + 1));
  for (int w = 0; w < nw; ++w) word_p[w] = -1.0f;
  for (size_t k = 0; k < sizeof SPAN_HEADS / sizeof *SPAN_HEADS; ++k) {
    int h = arc_at2_tags_head_index(tg, SPAN_HEADS[k]);
    if (h < 0 || !head_out(m, h)) continue;
    const arc_at2_head* hd = arc_at2_tags_head(tg, h);
    for (int i = 0; i < d.n_spans; ++i) {
      const arc_at2_span* s = &d.spans[i];
      if (s->head != h) continue;
      const char* nm = hd->kind == ARC_AT2_WBIN ? "claim" : hd->labels[s->label];
      u->spans[u->n_spans++] = (arc_span){.tag = -1, .a = s->w0, .b = s->w1, .name = nm};
      for (int w = s->w0; w < s->w1 && w < nw; ++w)
        if (!u->aw[w].tag_name) {
          u->aw[w].tag_name = nm;
          u->aw[w].tag_begin = w == s->w0;
          if (d.p[h] && w < d.rows[h]) word_p[w] = hd->kind == ARC_AT2_WBIN ? d.p[h][w] : d.p[h][(size_t)w * hd->n + s->label];
        }
    }
  }
  /* utterance labels: intent (intent2), act (none = no label) */
  int hi = arc_at2_tags_head_index(tg, "intent2"), ha = arc_at2_tags_head_index(tg, "act");
  if (head_out(m, hi) && d.label[hi] >= 0 && d.shown[hi]) {
    u->intent = arc_at2_tags_head(tg, hi)->labels[d.label[hi]];
    u->intent_p = d.p[hi][d.label[hi]];
  }
  if (head_out(m, ha) && d.label[ha] >= 0 && d.shown[ha] && strcmp(arc_at2_tags_head(tg, ha)->labels[d.label[ha]], "<none>")) {
    u->act = arc_at2_tags_head(tg, ha)->labels[d.label[ha]];
    u->act_p = d.p[ha][d.label[ha]];
  }
  /* every head, for arc_utt_heads */
  int nh = arc_at2_tags_n_heads(tg);
  arc_head* heads = arc_arena_alloc(A, sizeof(arc_head) * (size_t)(nh + 1));
  const float** hraw = d.calibrated ? arc_arena_alloc(A, sizeof(float*) * (size_t)(nh + 1)) : NULL;
  const float** hthr = d.calibrated ? arc_arena_alloc(A, sizeof(float*) * (size_t)(nh + 1)) : NULL;
  unsigned char* hshown = arc_arena_alloc(A, (size_t)nh + 1);
  int k = 0;
  for (int h = 0; h < nh; ++h) {
    if (!d.p[h] || !head_out(m, h)) continue;
    const arc_at2_head* hd = arc_at2_tags_head(tg, h);
    arc_head* x = &heads[k++];
    x->head = arc_arena_strdup(A, hd->name);
    x->kind = arc_arena_strdup(A, hd->kind_name);
    x->n = hd->n;
    const char** lb = arc_arena_alloc(A, sizeof(char*) * (size_t)(hd->n + 1));
    for (int c = 0; c < hd->n; ++c) lb[c] = arc_arena_strdup(A, hd->labels[c]);
    x->labels = lb;
    x->rows = d.rows[h];
    float* p = arc_arena_alloc(A, sizeof(float) * (size_t)d.rows[h] * hd->n);
    memcpy(p, d.p[h], sizeof(float) * (size_t)d.rows[h] * hd->n);
    x->p = p;
    x->label = d.label[h] >= 0 ? lb[d.label[h]] : NULL;
    x->label_p = d.label[h] >= 0 ? d.p[h][d.label[h]] : -1.0f;
    hshown[k - 1] = d.shown[h];
    if (hraw && d.p_raw[h]) {
      float* q = arc_arena_alloc(A, sizeof(float) * (size_t)d.rows[h] * hd->n);
      memcpy(q, d.p_raw[h], sizeof(float) * (size_t)d.rows[h] * hd->n);
      hraw[k - 1] = q;
    }
    if (hthr && d.thr[h]) {
      float* q = arc_arena_alloc(A, sizeof(float) * (size_t)hd->n);
      memcpy(q, d.thr[h], sizeof(float) * (size_t)hd->n);
      hthr[k - 1] = q;
    }
  }
  R->heads = arc_arena_alloc(A, sizeof(*R->heads) * 2);
  memset(R->heads, 0, sizeof(*R->heads) * 2);
  R->heads[0].n = k;
  R->heads[0].h = heads;
  R->heads[0].raw = hraw;
  R->heads[0].thr = hthr;
  R->heads[0].shown = hshown;
  R->heads[0].word_p = word_p;
  R->heads[0].n_word_p = nw;
  if (m->keep_trunk && to.trunk) {
    size_t nr = (size_t)(1 + to.T + to.W) * to.D;
    float* tr = arc_arena_alloc(A, sizeof(float) * nr);
    memcpy(tr, to.trunk, sizeof(float) * nr);
    R->heads[0].trunk = tr;
    R->heads[0].T = to.T;
    R->heads[0].W = to.W;
    R->heads[0].D = to.D;
  }
  /* Hindi (arc_at2_set_hindi): the trunk's CLS / audio / word rows and the per-word pieces */
  if (m->hindi && hindi_beam >= 0 && to.trunk && (to.W > 0 || to.T > 0))
    u->hindi = hindi_final(m, H, T, words, nw, &to, &d, pc, pw, L, hindi_beam, A, &R->heads[0]);
  /* frame events (not "<none>") */
  if (want_events)
    for (int i = 0; i < d.n_spans; ++i) {
      const arc_at2_span* s = &d.spans[i];
      const arc_at2_head* hd = arc_at2_tags_head(tg, s->head);
      if (hd->kind != ARC_AT2_FRAME || !head_out(m, s->head) || !strcmp(hd->labels[s->label], "<none>")) continue;
      arc_result_add_event(R, arc_arena_strdup(A, hd->labels[s->label]), t0 + s->w0 * 0.08f, t0 + s->w1 * 0.08f, s->p);
    }
  /* names: linkable entity spans (<= 8 words) against the list */
  int he = arc_at2_tags_head_index(tg, "ent");
  if (want_names && m->list && he >= 0 && to.W && (m->search ? m->search == 1 : m->rule.on)) {
    names_search(m, R, &d, he, words, ws, to.trunk + (size_t)(1 + to.T) * to.D, to.W);
  } else if (want_names && m->list && he >= 0 && to.W) {
    int S = 0;
    int(*sp)[2] = arc_malloc(sizeof(int[2]) * (size_t)(d.n_spans + 1));
    const char** heard = arc_malloc(sizeof(char*) * (size_t)(d.n_spans + 1));
    const arc_at2_span** src = arc_malloc(sizeof(void*) * (size_t)(d.n_spans + 1));
    for (int i = 0; i < d.n_spans; ++i) {
      const arc_at2_span* s = &d.spans[i];
      if (s->head != he || s->w1 - s->w0 > 8 || !type_kind(arc_at2_tags_head(tg, he)->labels[s->label])) continue;
      sp[S][0] = s->w0;
      sp[S][1] = s->w1;
      {
        size_t len = 1;
        for (int w = s->w0; w < s->w1; ++w) len += strlen(words[w]) + 1;
        char* h = arc_arena_alloc(A, len);
        char* q = h;
        for (int w = s->w0; w < s->w1; ++w) {
          if (w > s->w0) *q++ = ' ';
          size_t wl = strlen(words[w]);
          memcpy(q, words[w], wl);
          q += wl;
        }
        *q = 0;
        heard[S] = h;
      }
      src[S++] = s;
    }
    if (S) {
      arc_at2_link_res* res = arc_calloc(sizeof *res * (size_t)S);
      arc_at2_name_rec* rec = arc_calloc(sizeof *rec * (size_t)S);
      float tl, tn;
      arc_at2_linker_thresholds(m->linker, &tl, &tn);
      arc_at2_link_spans(m->linker, m->pool, m->list, to.trunk + (size_t)(1 + to.T) * to.D, to.W, (const int(*)[2])sp, S, heard, res);
      arc_at2_names_records(m->list, heard, res, S, tl, tn, 1, rec);
      arc_name* nm = arc_arena_alloc(A, sizeof(arc_name) * (size_t)S);
      for (int i = 0; i < S; ++i) {
        arc_name* x = &nm[i];
        const arc_at2_span* s = src[i];
        x->start = ws[s->w0].start;
        x->end = ws[s->w1 - 1].end;
        x->tag = arc_arena_strdup(A, arc_at2_tags_head(tg, he)->labels[s->label]);
        x->heard = heard[i];
        x->kb_index = rec[i].state == ARC_AT2_LINKED ? rec[i].entry : -1;
        x->entity = x->kb_index >= 0 ? arc_arena_strdup(A, arc_at2_list_name(m->list, x->kb_index)) : NULL;
        x->state = arc_at2_state_name(rec[i].state);
        x->p = rec[i].p;
        x->model_entity = res[i].n_cand ? arc_arena_strdup(A, arc_at2_list_name(m->list, res[i].cand[0])) : NULL;
        x->model_p = res[i].n_cand ? res[i].cand_p[0] : -1.0f;
        x->src = "model";
        x->via = strcmp(rec[i].via, "model") ? rec[i].via : NULL;
        x->snap_score = rec[i].snap_link_score;
        x->span_p = s->p;
        x->show = 1;
        x->n_words = s->w1 - s->w0;
        arc_word* aw = arc_arena_alloc(A, sizeof(arc_word) * (size_t)(x->n_words + 1));
        for (int w = 0; w < x->n_words; ++w) {
          aw[w].text = arc_arena_strdup(A, words[s->w0 + w]);
          aw[w].start = ws[s->w0 + w].start;
          aw[w].end = ws[s->w0 + w].end;
          aw[w].tag = x->tag;
          aw[w].tag_begin = w == 0;
          aw[w].conf = -1.0f;
        }
        x->words = aw;
        x->candidate_kb_index = -1;
        x->candidate_p = -1.0f;
      }
      R->names = nm;
      R->n_names = S;
      arc_free(res);
      arc_free(rec);
    }
    arc_free(sp);
    arc_free(heard);
    arc_free(src);
  }
  if (want_names && m->n_heard) names_heard(m, R, words, ws, nw);
  arc_at2_decoded_free(&d);
  arc_at2_tag_out_free(&to);
  arc_free(words);
  arc_free(pc);
  arc_free(pw);
  return arc_result_finish(R, t1 - t0, (float)(arc_time_ms() - tw0));
}

static arc_result* run(arc_at2* m, const float* H, const float* E, int T, const wtime* ws, int nw, const char* text, float t0, float t1,
                       const arc_options* o) {
  return run_ex(m, H, E, T, ws, nw, text, t0, t1, o, 0, NULL);
}

static arc_result* tag_words(arc_at2* m, const float* H, const float* E, int T, const arc_ext_word* w, int n, const arc_options* o) {
  arc_clearerr();
  if (!m) FAIL_NULL(ARC_E_ARG, "arc_at2_tag_words: NULL model");
  if (n < 0 || (n > 0 && !w) || (H && T < 0)) FAIL_NULL(ARC_E_ARG, "arc_at2_tag_words: words NULL / n %d / T %d", n, T);
  if (!m->tags) FAIL_NULL(ARC_E_STATE, "arc_at2_tag_words: the tag layer is not loaded (ARC_AT2_TAGS in arc_at2_config.components)");
  if (m->n_streams) FAIL_NULL(ARC_E_STATE, "arc_at2_tag_words: a stream is open on this model (one call at a time per arc_at2)");
  wtime* ws = arc_malloc(sizeof(wtime) * (size_t)(n + 1));
  size_t len = 1;
  for (int i = 0; i < n; ++i) ws[i] = (wtime){w[i].text ? w[i].text : "", w[i].start, w[i].end}, len += strlen(ws[i].text) + 1;
  char* text = arc_malloc(len);
  text[0] = 0;
  for (int i = 0; i < n; ++i) {
    if (i) strcat(text, " ");
    strcat(text, ws[i].text);
  }
  float t1 = n ? w[n - 1].end : T * 0.08f;
  if (H && T * 0.08f > t1) t1 = T * 0.08f;
  arc_result* r = run(m, H, H ? E : NULL, H ? T : 0, ws, n, text, 0.0f, t1 > 0 ? t1 : 0, o);
  arc_free(ws);
  arc_free(text);
  return r;
}

arc_result* arc_at2_tag_words(arc_at2* m, const float* H, int T, const arc_ext_word* w, int n, const arc_options* o) {
  return tag_words(m, H, NULL, T, w, n, o);
}

arc_result* arc_at2_tag_text(arc_at2* m, const char* text, const arc_options* o) {
  arc_clearerr();
  if (!m) FAIL_NULL(ARC_E_ARG, "arc_at2_tag_text: NULL model");
  if (!m->tags) FAIL_NULL(ARC_E_STATE, "arc_at2_tag_text: the tag layer is not loaded (ARC_AT2_TAGS in arc_at2_config.components)");
  char** w = NULL;
  int n = arc_split_words(text ? text : "", &w);
  arc_ext_word* ew = arc_malloc(sizeof(arc_ext_word) * (size_t)(n + 1));
  for (int i = 0; i < n; ++i) ew[i] = (arc_ext_word){w[i], -1.0f, -1.0f};
  arc_result* r = arc_at2_tag_words(m, NULL, 0, ew, n, o);
  arc_free(ew);
  arc_free_words(w, n);
  return r;
}

arc_result* arc_at2_transcribe(arc_at2* m, const float* pcm, size_t n, const arc_options* o) {
  arc_clearerr();
  if (!m) FAIL_NULL(ARC_E_ARG, "arc_at2_transcribe: NULL model");
  if (!pcm && n) FAIL_NULL(ARC_E_ARG, "arc_at2_transcribe: pcm NULL with n %zu", n);
  if (m->n_streams) FAIL_NULL(ARC_E_STATE, "arc_at2_transcribe: a stream is open on this model (one call at a time per arc_at2)");
  if (m->components && !(m->components & ARC_AT2_ASR))
    FAIL_NULL(ARC_E_STATE, "arc_at2_transcribe: the ASR is not loaded (ARC_AT2_ASR in arc_at2_config.components)");
  if (m->asr_moon) {   /* 1step Arc Mini: Moonshine transcript (Arc's segmentation, beams from o), tags on the whole clip */
    float* H = NULL;
    int T = 0, nw = 0;
    arc_result* t = moon_words(m, pcm, n, o ? o->beams : 0, o ? o->one_utterance : 0, 0, m->tags ? &H : NULL, &T);
    if (!t) return NULL;
    arc_ext_word* ew = moon_ext(t, 0.0f, &nw);
    if (!o || o->names || !o->trunk) moon_listen(m, pcm, n, ew, nw, o ? o->beams : 0, o ? o->one_utterance : 0);
    arc_result* r;
    if (m->tags) r = arc_at2_tag_words(m, H, T, ew, nw, o);
    else {
      wtime* ws = arc_malloc(sizeof(wtime) * (size_t)(nw + 1));
      size_t l = 1;
      for (int i = 0; i < nw; ++i) ws[i] = (wtime){ew[i].text, ew[i].start, ew[i].end}, l += strlen(ew[i].text) + 1;
      char* text = arc_malloc(l);
      text[0] = 0;
      for (int i = 0; i < nw; ++i) {
        if (i) strcat(text, " ");
        strcat(text, ew[i].text);
      }
      r = words_only(ws, nw, text, 0.0f, (float)n / 16000.0f, arc_time_ms());
      arc_free(text);
      arc_free(ws);
    }
    heard_clear(m);
    if (r) ((arc_result*)r)->audio_s = (float)n / 16000.0f;
    arc_free(ew);
    arc_free_floats(H);
    arc_result_free(t);
    return r;
  }
#ifdef AT2_HAVE_ASR
  if (!at2_asr(m)) {
    tag_err(ARC_E_MODEL);
    return NULL;
  }
  arc_at2_hyp* h = arc_at2_asr_run((arc_at2_asr*)m->asr, pcm, n);
  if (!h) {
    tag_err(ARC_E_RUNTIME);
    return NULL;
  }
  arc_ext_word* ew = arc_malloc(sizeof(arc_ext_word) * (size_t)(h->n_words + 1));
  for (int i = 0; i < h->n_words; ++i) ew[i] = (arc_ext_word){h->words[i].text, h->words[i].start, h->words[i].end};
  fix_word_times(m, ew, h->n_words, 0.0f, (float)n / 16000.0f);
  /* the tag layer sees the frames covering the clip (the offline length), not the tail padding */
  arc_result* r;
  if (m->tags) r = tag_words(m, h->H, h->E, h->T_audio < h->T ? h->T_audio : h->T, ew, h->n_words, o);
  else {
    wtime* ws = arc_malloc(sizeof(wtime) * (size_t)(h->n_words + 1));
    for (int i = 0; i < h->n_words; ++i) ws[i] = (wtime){ew[i].text, ew[i].start, ew[i].end};
    r = words_only(ws, h->n_words, h->text ? h->text : "", 0.0f, (float)n / 16000.0f, arc_time_ms());
    arc_free(ws);
  }
  if (r) ((arc_result*)r)->audio_s = (float)n / 16000.0f;
  arc_free(ew);
  arc_at2_hyp_free(h);
  return r;
#else
  (void)pcm;
  (void)n;
  (void)o;
  FAIL_NULL(ARC_E_UNSUPPORTED, "arc_at2_transcribe: this libarc was built without ONNX Runtime, so it has no v2 ASR (build with "
                               "make ARC_ORT=/path/to/onnxruntime, or use a prebuilt release); arc_at2_tag_text works without it");
#endif
}

int arc_utt_heads(const arc_result* r, int i, const arc_head** heads) {
  const arc_utt_heads_b* hb = arc_result_heads(r);
  if (heads) *heads = NULL;
  if (!r || !hb || i < 0 || i >= r->n_utts) return 0;
  if (heads) *heads = hb[i].h;
  return hb[i].n;
}

static const arc_utt_heads_b* heads_of(const arc_result* r, int i, int k) {
  const arc_utt_heads_b* hb = arc_result_heads(r);
  if (!r || !hb || i < 0 || i >= r->n_utts || k < 0 || k >= hb[i].n) return NULL;
  return &hb[i];
}
const float* arc_utt_head_raw(const arc_result* r, int i, int k) {
  const arc_utt_heads_b* b = heads_of(r, i, k);
  if (!b) return NULL;
  return b->raw && b->raw[k] ? b->raw[k] : b->h[k].p;
}
const float* arc_utt_head_thresholds(const arc_result* r, int i, int k) {
  const arc_utt_heads_b* b = heads_of(r, i, k);
  return b && b->thr ? b->thr[k] : NULL;
}
int arc_utt_head_shown(const arc_result* r, int i, int k) {
  const arc_utt_heads_b* b = heads_of(r, i, k);
  return b ? (b->shown ? b->shown[k] : 1) : 0;
}
float arc_utt_word_tag_p(const arc_result* r, int i, int w) {
  const arc_utt_heads_b* hb = arc_result_heads(r);
  if (!r || !hb || i < 0 || i >= r->n_utts || !hb[i].word_p || w < 0 || w >= hb[i].n_word_p) return -1.0f;
  return hb[i].word_p[w];
}

/* ------------------------------------------------------------------ live streaming (arc_at2_stream_*) */
#ifdef AT2_HAVE_ASR
static arc_at2_asr* at2_asr(arc_at2* m) {
  if (!m->asr && !m->dir) {
    arc_seterr_code(ARC_E_UNSUPPORTED, "the v2 ASR needs a model folder (loaded from blobs: text tagging only)");
    return NULL;
  }
  if (!m->asr && !strcmp(arc_nft2_backend(), "none")) {
    arc_seterr_code(ARC_E_UNSUPPORTED, "the v2 ASR needs ONNX Runtime and this libarc was built without it (build with "
                                       "make ARC_ORT=/path/to/onnxruntime, or use a prebuilt release); arc_at2_tag_text works without it");
    return NULL;
  }
  if (!m->asr && !m->asr_tried) {
    char p[1200], err[512] = "";
    snprintf(p, sizeof p, "%s/asr", m->dir);
    m->asr_tried = 1;
    m->asr = arc_at2_asr_create(p, m->lookahead[0] ? m->lookahead : NULL, m->threads, err, sizeof err);
    if (!m->asr) arc_seterr_code(ARC_E_MODEL, "ASR (%s): %s", p, err);
    else if (m->tags) {   /* the tag layer's early-layer branches read exactly the layers asr/ exports */
      const int *lt = NULL, *la = NULL;
      int nt = arc_at2_tags_early(m->tags, &lt), na = arc_at2_asr_early((arc_at2_asr*)m->asr, &la);
      if (nt && (nt != na || memcmp(lt, la, sizeof(int) * (size_t)nt))) {
        arc_at2_asr_destroy((arc_at2_asr*)m->asr);
        m->asr = NULL;
        arc_seterr_code(ARC_E_MODEL, "%s: tags/ reads early encoder layers asr/ does not export (asr/config.json "
                                     "early_layers): asr/ and tags/ come from different model bundles", m->dir);
      }
    }
  } else if (!m->asr)
    arc_seterr_code(ARC_E_MODEL, "the v2 ASR failed to load earlier (see the first error; arc_at2_set_lookahead retries)");
  return (arc_at2_asr*)m->asr;
}
#endif

#define AT2S_LEAD 4    /* encoder frames (80 ms) the tag layer gets before the first word */
#define AT2S_TRAIL 6   /* and after the last */

struct arc_at2_stream {
  arc_at2* m;
  arc_at2_stream_config c;
#ifdef AT2_HAVE_ASR
  arc_at2_asr_stream* as;
#endif
  int utt;              /* utterance number */
  int tok0;             /* first token of the open utterance */
  int seen;             /* tokens already reported */
  double next_live;     /* audio seconds of the next LIVE record */
  char** prev;          /* LA-2: the previous re-translation's words, and the committed prefix */
  int n_prev;
  int n_comm;
  char** comm;
  double compute_ms;
  int finished;
  /* TAGS records: cadence and per-word stability (label and word text of the last update, consecutive count) */
  float tags_every_s;
  double next_tags;
  int tags_frames;        /* encoder frames at the last TAGS update */
  char** wl;
  char** wt;
  int* wc;
  unsigned char* stab;
  int n_wl;
  /* the live display policy (NULL: raw_partial_tags) */
  arc_at2_live* live;
  live_ctx lc;
  float last_end;       /* the last reported end of the utterance before (corrected word times stay in order) */
  /* 1step Arc Mini (Moonshine ASR): utterances from Arc's energy segmenter (as arc_transcribe), each decoded and tagged
   * when it closes (FINAL); PARTIAL = a greedy decode of the open utterance every live_every_s */
  int moon;
  float* buf;           /* samples [base, base + nbuf) of the stream */
  size_t nbuf, cap;
  long base, fed;
  arc_seg* seg;
  int nfr;              /* 100 ms frames fed to the segmenter */
  double next_partial;
  double next_hindi;    /* hindi = LIVE: stream time of the next live translation */
  char* hi_text;        /* the words the last live translation read */
};

static void free_strs(char** v, int n) {
  for (int i = 0; i < n; ++i) arc_free(v[i]);
  arc_free(v);
}

static void stab_reset(arc_at2_stream* s) {
  free_strs(s->wl, s->n_wl);
  free_strs(s->wt, s->n_wl);
  arc_free(s->wc);
  arc_free(s->stab);
  s->wl = s->wt = NULL;
  s->wc = NULL;
  s->stab = NULL;
  s->n_wl = 0;
}

static void la_reset(arc_at2_stream* s) {
  free_strs(s->prev, s->n_prev);
  free_strs(s->comm, s->n_comm);
  s->prev = s->comm = NULL;
  s->n_prev = s->n_comm = 0;
}

static char* join_strs(char** v, int n) {
  size_t l = 1;
  for (int i = 0; i < n; ++i) l += strlen(v[i]) + 1;
  char* t = arc_malloc(l);
  t[0] = 0;
  for (int i = 0; i < n; ++i) {
    if (i) strcat(t, " ");
    strcat(t, v[i]);
  }
  return t;
}

/* one more live re-translation (r's; none: NULL). LA-2: commit the prefix two consecutive updates agree on, never retracting
 * what is committed; never a part of a number, nor one that is still being said. Returns the committed prefix (malloc'd). */
static char* la_update(arc_at2_stream* s, const arc_result* r) {
  const char* hi = r ? arc_utt_hindi(r, 0) : NULL;
  const arc_utt_heads_b* hb = hi ? arc_result_heads(r) : NULL;
  char** cur = NULL;
  int nc = hi ? arc_split_words(hi, &cur) : 0;
  if (s->prev) {
    int k = 0;
    while (k < s->n_prev && k < nc && !strcmp(s->prev[k], cur[k])) k++;
    if (hb && (hb->hindi_open || hb->n_hindi_num)) {
      int end = 0, lim = hb->hindi_open ? hb->hindi_open - 1 : -1;   /* the end of the k words; the first byte not to commit */
      for (int i = 0; i < k; ++i) end = (int)(strstr(hi + end, cur[i]) - hi) + (int)strlen(cur[i]);
      for (int i = 0; i < hb->n_hindi_num; ++i)
        if (end > hb->hindi_num[2 * i] && end < hb->hindi_num[2 * i + 1] && (lim < 0 || hb->hindi_num[2 * i] < lim)) lim = hb->hindi_num[2 * i];
      for (int at = 0, i = 0; lim >= 0 && i < k; ++i) {
        at = (int)(strstr(hi + at, cur[i]) - hi) + (int)strlen(cur[i]);
        if (at > lim) k = i;
      }
    }
    int ok = 1;
    for (int i = 0; i < s->n_comm && ok; ++i) ok = i < nc && !strcmp(s->comm[i], cur[i]);
    if (k > s->n_comm && ok) {
      free_strs(s->comm, s->n_comm);
      s->comm = arc_malloc(sizeof(char*) * (size_t)(k + 1));
      for (int i = 0; i < k; ++i) s->comm[i] = arc_strdup(cur[i]);
      s->n_comm = k;
    }
  }
  free_strs(s->prev, s->n_prev);
  s->prev = arc_malloc(sizeof(char*) * (size_t)(nc + 1));
  for (int i = 0; i < nc; ++i) s->prev[i] = arc_strdup(cur[i]);
  s->n_prev = nc;
  arc_free_words(cur, nc);
  return join_strs(s->comm, s->n_comm);
}

void arc_at2_stream_stats(const arc_at2_stream* s, double* compute_s, double* audio_s) {
  if (compute_s) *compute_s = s ? s->compute_ms / 1000.0 : 0;
  if (s && s->moon) {
    if (audio_s) *audio_s = s->fed / 16000.0;
    return;
  }
#ifdef AT2_HAVE_ASR
  if (audio_s) *audio_s = s && s->as ? arc_at2_asr_stream_audio_s(s->as) : 0;
#else
  if (audio_s) *audio_s = 0;
#endif
}

#ifdef AT2_HAVE_ASR
/* the open utterance's words (stream times) as ext words + wtime + text; returns the count */
typedef struct {
  arc_at2_word* w;
  int n;
  arc_ext_word* ew;
  wtime* wt;
  char* text;
} uwords;

static void uw_get(arc_at2_stream* s, uwords* u) {
  memset(u, 0, sizeof *u);
  u->n = arc_at2_asr_stream_words(s->as, s->tok0, arc_at2_asr_stream_tokens(s->as), &u->w);
  u->ew = arc_malloc(sizeof(arc_ext_word) * (size_t)(u->n + 1));
  u->wt = arc_malloc(sizeof(wtime) * (size_t)(u->n + 1));
  size_t l = 1;
  for (int i = 0; i < u->n; ++i) u->ew[i] = (arc_ext_word){u->w[i].text, u->w[i].start, u->w[i].end};
  fix_word_times(s->m, u->ew, u->n, s->last_end, (float)arc_at2_asr_stream_audio_s(s->as));
  for (int i = 0; i < u->n; ++i) {
    u->wt[i] = (wtime){u->ew[i].text, u->ew[i].start, u->ew[i].end};
    l += strlen(u->w[i].text) + 1;
  }
  u->text = arc_malloc(l);
  u->text[0] = 0;
  for (int i = 0; i < u->n; ++i) {
    if (i) strcat(u->text, " ");
    strcat(u->text, u->w[i].text);
  }
}

static void uw_free(uwords* u) {
  arc_at2_asr_words_free(u->w, u->n);
  arc_free(u->ew);
  arc_free(u->wt);
  arc_free(u->text);
}

/* tag layer (+ names, + Hindi with beam hb; -1 none) over the open utterance's words and frames; display: the live
 * display policy on (TAGS / LIVE records), off for the FINAL */
static arc_result* tag_open(arc_at2_stream* s, const uwords* u, int hb, int display) {
  int ffirst = 0, flast = 0, T = arc_at2_asr_stream_frames(s->as);
  arc_at2_asr_stream_token(s->as, s->tok0, &ffirst);
  arc_at2_asr_stream_token(s->as, arc_at2_asr_stream_tokens(s->as) - 1, &flast);
  int f0 = ffirst - AT2S_LEAD, f1 = flast + 1 + AT2S_TRAIL;
  while (f0 < ffirst && !arc_at2_asr_stream_H(s->as, f0)) f0++;
  if (f1 > T) f1 = T;
  int Ta = arc_at2_asr_stream_audio_frames(s->as);   /* after the end: not the frames of the added silence */
  if (f1 > Ta && Ta > f0) f1 = Ta;
  if (f1 <= f0) f1 = f0 + 1 <= T ? f0 + 1 : f0;
  arc_options o;
  memset(&o, 0, sizeof o);
  o.names = !s->c.no_names;
  o.events = !s->c.no_events;
  o.trunk = 1;
  const float* H = f1 > f0 ? arc_at2_asr_stream_H(s->as, f0) : NULL;
  live_ctx* lc = NULL;
  if (display && s->live) {
    s->lc.L = s->live;
    s->lc.raw = u->w;
    s->lc.edge = (float)arc_at2_asr_stream_audio_s(s->as);
    lc = &s->lc;
  }
  return run_ex(s->m, H, H ? arc_at2_asr_stream_E(s->as, f0) : NULL, H ? f1 - f0 : 0, u->wt, u->n, u->text, f0 * 0.08f, f1 * 0.08f, &o, hb, lc);
}

static void emit(arc_at2_stream* s, int kind, const uwords* u, const arc_result* r, const char* hi, const char* st, float ms) {
  if (!s->c.on_output) return;
  arc_at2_stream_out o = {.kind = kind, .id = s->utt, .text = u->text, .words = u->ew, .n_words = u->n, .r = r,
                          .hindi = hi, .hindi_stable = st, .audio_s = (float)arc_at2_asr_stream_audio_s(s->as), .ms = ms,
                          .stable = kind == ARC_AT2_OUT_TAGS ? s->stab : NULL};
  if (u->n) o.start = u->ew[0].start, o.end = u->ew[u->n - 1].end;
  s->c.on_output(&o, s->c.user);
}

static int open_utt(arc_at2_stream* s) { return arc_at2_asr_stream_tokens(s->as) > s->tok0; }

static void finalize(arc_at2_stream* s) {
  if (!open_utt(s)) return;
  uwords u;
  uw_get(s, &u);
  int flast = 0, n_tok = arc_at2_asr_stream_tokens(s->as);
  arc_at2_asr_stream_token(s->as, n_tok - 1, &flast);
  if (u.n) {
    double t = arc_time_ms();
    int hb = s->c.hindi != ARC_AT2_HINDI_OFF && s->m->hindi ? s->c.hindi_beam : -1;
    arc_result* r = tag_open(s, &u, hb, 0);
    float ms = (float)(arc_time_ms() - t);
    const char* hi = r ? arc_utt_hindi(r, 0) : NULL;
    emit(s, ARC_AT2_OUT_FINAL, &u, r, hi, hi, ms);
    arc_result_free(r);
    s->last_end = u.ew[u.n - 1].end;
    s->utt++;
  }
  uw_free(&u);
  s->tok0 = s->seen = n_tok;
  la_reset(s);
  stab_reset(s);
  arc_at2_live_reset(s->live);
  s->tags_frames = 0;
  arc_at2_asr_stream_trim(s->as, flast - AT2S_LEAD - 1, n_tok);
}

/* TAGS: per-word stability against the previous update, then the record */
static void tags_emit(arc_at2_stream* s, const uwords* u, const arc_result* r, float ms) {
  if (!r || !r->n_utts) return;
  const arc_utt* ut = &r->utts[0];
  int n = ut->n_words < u->n ? ut->n_words : u->n;
  double edge = arc_at2_asr_stream_audio_s(s->as);
  char** wl = arc_calloc(sizeof(char*) * (size_t)(n + 1));
  char** wt = arc_calloc(sizeof(char*) * (size_t)(n + 1));
  int* wc = arc_calloc(sizeof(int) * (size_t)(n + 1));
  unsigned char* st = arc_calloc((size_t)n + 1);
  for (int i = 0; i < n; ++i) {
    const char* lab = ut->words[i].tag ? ut->words[i].tag : "";
    int same = i < s->n_wl && !strcmp(s->wt[i], u->w[i].text) && !strcmp(s->wl[i], lab);
    wc[i] = same ? s->wc[i] + 1 : 1;
    wl[i] = arc_strdup(lab);
    wt[i] = arc_strdup(u->w[i].text);
    /* the display policy's own stability (locked, or settled), else 2 equal updates or 1 s behind the edge */
    st[i] = s->live ? (i < s->lc.n && s->lc.stable[i]) : (wc[i] >= 2 || u->w[i].end <= edge - 1.0);
  }
  stab_reset(s);
  s->wl = wl, s->wt = wt, s->wc = wc, s->stab = st, s->n_wl = n;
  emit(s, ARC_AT2_OUT_TAGS, u, r, NULL, NULL, ms);
}

static void live(arc_at2_stream* s, const uwords* u) {
  int want_hi = s->c.hindi == ARC_AT2_HINDI_LIVE && s->m->hindi;
  double t = arc_time_ms();
  arc_result* r = tag_open(s, u, want_hi ? 1 : -1, 1);
  float ms = (float)(arc_time_ms() - t);
  const char* hi = want_hi && r ? arc_utt_hindi(r, 0) : NULL;
  char* stable = want_hi ? la_update(s, r) : NULL;
  emit(s, ARC_AT2_OUT_LIVE, u, r, hi, stable, ms);
  if (s->tags_every_s >= 0) {   /* the same read-out serves as this push's TAGS update */
    tags_emit(s, u, r, ms);
    s->tags_frames = arc_at2_asr_stream_frames(s->as);
    s->next_tags = arc_at2_asr_stream_audio_s(s->as) + s->tags_every_s;
  }
  arc_free(stable);
  arc_result_free(r);
}

/* after audio went in: PARTIAL on new words, LIVE when due, FINAL at an endpoint */
/* a piece that is only punctuation (after the word-start mark) */
static int punct_piece(arc_at2_stream* s, int i) {
  const char* p = arc_at2_asr_piece((arc_at2_asr*)s->m->asr, arc_at2_asr_stream_token(s->as, i, NULL));
  if (!strncmp(p, "\xe2\x96\x81", 3)) p += 3;
  if (!*p) return 0;
  for (; *p; ++p)
    if (!strchr(".,!?;:", *p)) return 0;
  return 1;
}

static void after_push(arc_at2_stream* s) {
  int n_tok = arc_at2_asr_stream_tokens(s->as), T = arc_at2_asr_stream_frames(s->as);
  /* punctuation the RNNT emits after the pause that closed the previous utterance belongs to it, not to the next one */
  while (s->tok0 < n_tok && s->utt > 0 && punct_piece(s, s->tok0)) {
    s->tok0++;
    if (s->seen < s->tok0) s->seen = s->tok0;
  }
  double now = arc_at2_asr_stream_audio_s(s->as);
  if (!open_utt(s)) {
    arc_at2_asr_stream_trim(s->as, T - AT2S_LEAD - 2, n_tok);
    return;
  }
  int ffirst = 0, flast = 0;
  arc_at2_asr_stream_token(s->as, s->tok0, &ffirst);
  arc_at2_asr_stream_token(s->as, n_tok - 1, &flast);
  if (s->seen == s->tok0) s->next_live = now + s->c.live_every_s;   /* the utterance just opened */
  uwords u;
  int have_u = 0;
  if (n_tok > s->seen) {
    uw_get(s, &u);
    have_u = 1;
    if (u.n) emit(s, ARC_AT2_OUT_PARTIAL, &u, NULL, NULL, NULL, 0);
    s->seen = n_tok;
  }
  int ep = (s->c.endpoint_ms + 79) / 80;
  int closes = (T - 1 - flast) >= ep || (T - ffirst) * 0.08f >= s->c.max_utt_s;
  int did_live = 0;
  if (!closes && (s->c.hindi == ARC_AT2_HINDI_LIVE || s->c.live_tags) && now >= s->next_live) {
    if (!have_u) uw_get(s, &u), have_u = 1;
    if (u.n) live(s, &u), did_live = 1;
    s->next_live = now + s->c.live_every_s;
  }
  if (!closes && !did_live && s->tags_every_s >= 0 && T > s->tags_frames && now + 1e-6 >= s->next_tags) {
    if (!have_u) uw_get(s, &u), have_u = 1;
    if (u.n) {
      double t = arc_time_ms();
      arc_result* r = tag_open(s, &u, -1, 1);
      tags_emit(s, &u, r, (float)(arc_time_ms() - t));
      arc_result_free(r);
    }
    s->tags_frames = T;
    s->next_tags = now + s->tags_every_s;
  }
  if (have_u) uw_free(&u);
  if (closes) finalize(s);
}
#endif

/* ------------------------------------------------------------------ 1step Arc Mini streams (Moonshine ASR) */
static void moon_emit(arc_at2_stream* s, int kind, const arc_ext_word* ew, int nw, const char* text, const arc_result* r,
                      const char* stable, float ms) {
  if (!s->c.on_output) return;
  const char* hi = r ? arc_utt_hindi(r, 0) : NULL;
  arc_at2_stream_out o = {.kind = kind, .id = s->utt, .text = text, .words = ew, .n_words = nw, .r = r, .hindi = hi,
                          .hindi_stable = stable ? stable : hi, .audio_s = (float)(s->fed / 16000.0), .ms = ms};
  if (nw) o.start = ew[0].start, o.end = ew[nw - 1].end;
  s->c.on_output(&o, s->c.user);
}

static char* join_ext(const arc_ext_word* ew, int nw) {
  size_t l = 1;
  for (int i = 0; i < nw; ++i) l += strlen(ew[i].text) + 1;
  char* t = arc_malloc(l);
  t[0] = 0;
  for (int i = 0; i < nw; ++i) {
    if (i) strcat(t, " ");
    strcat(t, ew[i].text);
  }
  return t;
}

#define MOON_HINDI_EVERY_S 1.0   /* never translate an open utterance more often than this, whatever live_every_s is */

/* a new utterance starts: nothing translated, nothing committed */
static void moon_hindi_reset(arc_at2_stream* s) {
  la_reset(s);
  arc_free(s->hi_text);
  s->hi_text = NULL;
  s->next_hindi = 0;
}

/* hindi = LIVE: after a PARTIAL, translate the open utterance (its words and sound, greedy) and emit LIVE with the prefix
 * two updates agree on. Skipped when the words are those of the last translation, or when it is not due yet. */
static void moon_live_hindi(arc_at2_stream* s, const float* pcm, size_t n, const arc_ext_word* ew, int nw, const char* text, float off) {
  if (s->c.hindi != ARC_AT2_HINDI_LIVE || !s->m->hindi || !s->m->tags) return;
  double now = s->fed / 16000.0;
  if (now < s->next_hindi || (s->hi_text && !strcmp(s->hi_text, text))) return;
  s->next_hindi = now + MOON_HINDI_EVERY_S;   /* also after a failed translation */
  double t0 = arc_time_ms();
  int T = 0, D = 0;
  float* H = arc_encode_frames80(at2_moon(s->m), pcm, n, &T, &D);   /* closer to the final Hindi than the words alone */
  if (!H) T = 0;
  wtime* ws = arc_malloc(sizeof(wtime) * (size_t)(nw + 1));
  for (int i = 0; i < nw; ++i) ws[i] = (wtime){ew[i].text, ew[i].start, ew[i].end};
  arc_options o;
  memset(&o, 0, sizeof o);
  o.names = !s->c.no_names;
  o.events = !s->c.no_events;
  o.trunk = 1;
  arc_result* r = run_ex(s->m, H, NULL, T, ws, nw, text, off, H ? off + T * 0.08f : ew[nw - 1].end, &o, 1, NULL);
  arc_free(ws);
  arc_free_floats(H);
  if (!r) return;
  char* stable = la_update(s, r);
  moon_emit(s, ARC_AT2_OUT_LIVE, ew, nw, text, r, stable, (float)(arc_time_ms() - t0));
  arc_free(stable);
  arc_result_free(r);
  arc_free(s->hi_text);
  s->hi_text = arc_strdup(text);
}

/* decode stream samples [a, b) (clipped to what is kept) as one utterance; final: also tag it and emit FINAL */
static void moon_utt(arc_at2_stream* s, long a, long b, int final) {
  if (a < s->base) a = s->base;
  if (b > s->fed) b = s->fed;
  if (b - a < 1600) return;
  const float* pcm = s->buf + (a - s->base);
  float* H = NULL;
  int T = 0, nw = 0;
  arc_result* t = moon_words(s->m, pcm, (size_t)(b - a), final ? 0 : 1, 1, 0, final && s->m->tags ? &H : NULL, &T);
  if (!t) return;
  float off = (float)(a / 16000.0);
  arc_ext_word* ew = moon_ext(t, off, &nw);
  char* text = join_ext(ew, nw);
  if (!final) {
    if (nw) moon_emit(s, ARC_AT2_OUT_PARTIAL, ew, nw, text, NULL, NULL, 0);
    if (nw) moon_live_hindi(s, pcm, (size_t)(b - a), ew, nw, text, off);
  } else if (nw) {
    double t0 = arc_time_ms();
    arc_result* r = NULL;
    if (s->m->tags) {
      wtime* ws = arc_malloc(sizeof(wtime) * (size_t)(nw + 1));
      for (int i = 0; i < nw; ++i) ws[i] = (wtime){ew[i].text, ew[i].start, ew[i].end};
      arc_options o;
      memset(&o, 0, sizeof o);
      o.names = !s->c.no_names;
      o.events = !s->c.no_events;
      o.trunk = 1;
      int hb = s->c.hindi != ARC_AT2_HINDI_OFF && s->m->hindi ? s->c.hindi_beam : -1;
      if (o.names) moon_listen(s->m, pcm, (size_t)(b - a), ew, nw, 0, 1);
      r = run_ex(s->m, H, NULL, T, ws, nw, text, off, off + T * 0.08f, &o, hb, NULL);
      heard_clear(s->m);
      arc_free(ws);
    }
    moon_emit(s, ARC_AT2_OUT_FINAL, ew, nw, text, r, NULL, (float)(arc_time_ms() - t0));
    arc_result_free(r);
    s->utt++;
  }
  arc_free(text);
  arc_free(ew);
  arc_free_floats(H);
  arc_result_free(t);
}

/* an utterance [f0, f1] (100 ms frames) closed: decode it with the pad arc_transcribe uses, then drop the audio before it */
static void moon_close(arc_at2_stream* s, int f0, int f1) {
  long pad = (long)(s->m->moon->pad_s * 16000);
  long a = (long)f0 * 1600 - pad, b = (long)(f1 + 1) * 1600 + pad;
  moon_utt(s, a < 0 ? 0 : a, b, 1);
  moon_hindi_reset(s);
  long keep = (long)(f1 + 1) * 1600 - pad;
  if (keep > s->base) {
    long d = keep - s->base;
    if (d > (long)s->nbuf) d = (long)s->nbuf;
    memmove(s->buf, s->buf + d, sizeof(float) * (s->nbuf - (size_t)d));
    s->nbuf -= (size_t)d;
    s->base += d;
  }
}

static int moon_push(arc_at2_stream* s, const float* pcm, size_t n) {
  if (s->nbuf + n > s->cap) {
    size_t c = (s->nbuf + n) * 2 + 16000;
    float* nb = arc_malloc(sizeof(float) * c);
    if (!nb) FAIL_INT(ARC_E_NOMEM, "arc_at2_stream_push: out of memory");
    if (s->nbuf) memcpy(nb, s->buf, sizeof(float) * s->nbuf);
    arc_free(s->buf);
    s->buf = nb;
    s->cap = c;
  }
  memcpy(s->buf + s->nbuf, pcm, sizeof(float) * n);
  s->nbuf += n;
  s->fed += (long)n;
  while ((long)(s->nfr + 1) * 1600 <= s->fed) {
    long a = (long)s->nfr * 1600;
    int f0, f1;
    const char* why;
    if (a >= s->base && arc_seg_feed(s->seg, s->nfr, arc_frame_db(s->buf + (a - s->base), 1600), &f0, &f1, &why)) {
      s->nfr++;
      moon_close(s, f0, f1);
    } else
      s->nfr++;
  }
  int open = arc_seg_open(s->seg);
  if (open >= 0 && s->fed - (long)open * 1600 >= 8000 && s->fed / 16000.0 >= s->next_partial) {   /* >= 0.5 s open */
    moon_utt(s, (long)open * 1600, s->fed, 0);
    s->next_partial = s->fed / 16000.0 + s->c.live_every_s;
  }
  return 0;
}

static void moon_finish(arc_at2_stream* s) {
  if (s->nfr * 1600L < s->fed) {   /* the last partial frame */
    long a = (long)s->nfr * 1600;
    int f0, f1;
    const char* why;
    if (a >= s->base && arc_seg_feed(s->seg, s->nfr, arc_frame_db(s->buf + (a - s->base), (int)(s->fed - a)), &f0, &f1, &why))
      moon_close(s, f0, f1);
    s->nfr++;
  }
  int f0, f1;
  const char* why;
  if (arc_seg_flush(s->seg, &f0, &f1, &why)) moon_close(s, f0, f1);
}

arc_at2_stream* arc_at2_stream_open(arc_at2* m, const arc_at2_stream_config* c) {
  arc_clearerr();
  if (m && m->asr_moon) {
    if (m->n_streams) FAIL_NULL(ARC_E_STATE, "arc_at2_stream_open: this model already has an open stream (one stream per arc_at2: open another arc_at2 for a second one)");
    if (m->components && !(m->components & ARC_AT2_ASR))
      FAIL_NULL(ARC_E_STATE, "arc_at2_stream_open: the ASR is not loaded (ARC_AT2_ASR in arc_at2_config.components)");
    if (c && c->hindi != ARC_AT2_HINDI_OFF && !m->hindi)
      FAIL_NULL(ARC_E_STATE, "arc_at2_stream_open: hindi requested but the Hindi head is not loaded (ARC_AT2_HINDI or arc_at2_set_hindi)");
    arc_engine* e = at2_moon(m);
    if (!e) return NULL;
    arc_at2_stream* s = arc_calloc(sizeof *s);
    if (c) s->c = *c;
    s->c.lookahead = NULL;
    if (s->c.live_every_s <= 0) s->c.live_every_s = 1.0f;
    s->m = m;
    s->moon = 1;
    s->seg = arc_seg_new(&e->seg);
    s->next_partial = s->c.live_every_s;
    m->n_streams++;
    return s;
  }
#ifdef AT2_HAVE_ASR
  if (!m) FAIL_NULL(ARC_E_ARG, "arc_at2_stream_open: NULL model");
  if (m->n_streams) FAIL_NULL(ARC_E_STATE, "arc_at2_stream_open: this model already has an open stream (one stream per arc_at2: open another arc_at2 for a second one)");
  if (m->components && !(m->components & ARC_AT2_ASR))
    FAIL_NULL(ARC_E_STATE, "arc_at2_stream_open: the ASR is not loaded (ARC_AT2_ASR in arc_at2_config.components)");
  if (c && c->hindi != ARC_AT2_HINDI_OFF && !m->hindi)
    FAIL_NULL(ARC_E_STATE, "arc_at2_stream_open: hindi requested but the Hindi head is not loaded (ARC_AT2_HINDI or arc_at2_set_hindi)");
  const char* la = c && c->lookahead && *c->lookahead ? c->lookahead : m->lookahead[0] ? m->lookahead : "70,6";
  if (strcmp(m->lookahead, la) && arc_at2_set_lookahead(m, la)) return NULL;
  arc_at2_asr* a = at2_asr(m);
  if (!a) return NULL;
  arc_at2_stream* s = arc_calloc(sizeof *s);
  if (c) s->c = *c;
  s->c.lookahead = NULL;
  if (s->c.endpoint_ms <= 0) s->c.endpoint_ms = 640;
  if (s->c.max_utt_s <= 0) s->c.max_utt_s = 25;
  if (s->c.live_every_s <= 0) s->c.live_every_s = 1.0f;
  s->tags_every_s = s->c.tags_every_ms < 0 ? -1.0f : s->c.tags_every_ms > 0 ? s->c.tags_every_ms / 1000.0f
                                                    : (!strcmp(la, "70,1") ? 0.4f : 0.0f);
  s->m = m;
  if (!s->c.raw_partial_tags) {   /* the display policy: the engine's defaults (calibration.json), then the config's */
    arc_at2_live_params lp = m->live;
    if (s->c.hold_margin) lp.margin = s->c.hold_margin < 0 ? 0.0f : s->c.hold_margin;
    if (s->c.hold_updates) lp.hold = s->c.hold_updates < 0 ? 1 : s->c.hold_updates;
    if (s->c.commit_s) lp.commit_s = s->c.commit_s < 0 ? 1e9f : s->c.commit_s;
    if (s->c.utt_min_words) lp.utt_min_words = s->c.utt_min_words < 0 ? 0 : s->c.utt_min_words;
    if (s->c.utt_pause_s) lp.utt_pause_s = s->c.utt_pause_s < 0 ? 0.0f : s->c.utt_pause_s;
    if (s->c.first_show) lp.first_show = s->c.first_show > 0 ? s->c.first_show : 0;
    s->live = arc_at2_live_new(&lp);
  }
  if (!(s->as = arc_at2_asr_stream_open(a))) {
    arc_at2_live_free(s->live);
    arc_free(s);
    tag_err(ARC_E_RUNTIME);
    return NULL;
  }
  m->n_streams++;
  return s;
#else
  (void)m;
  (void)c;
  FAIL_NULL(ARC_E_UNSUPPORTED, "arc_at2_stream_open: this libarc was built without ONNX Runtime, so it has no v2 ASR (build with "
                               "make ARC_ORT=/path/to/onnxruntime, or use a prebuilt release)");
#endif
}

#define STREAM_CHECK(s, what)                                                                       \
  do {                                                                                              \
    if (!(s)) FAIL_INT(ARC_E_ARG, what ": NULL stream");                                           \
    if ((s)->finished) FAIL_INT(ARC_E_STATE, what ": the stream is finished (arc_at2_stream_finish was called)"); \
  } while (0)

int arc_at2_stream_push(arc_at2_stream* s, const float* pcm, size_t n) {
  arc_clearerr();
  if (s && s->moon) {
    STREAM_CHECK(s, "arc_at2_stream_push");
    if (!pcm && n) FAIL_INT(ARC_E_ARG, "arc_at2_stream_push: pcm NULL with n %zu", n);
    double t = arc_time_ms();
    int rc = moon_push(s, pcm, n);
    s->compute_ms += arc_time_ms() - t;
    return rc;
  }
#ifdef AT2_HAVE_ASR
  STREAM_CHECK(s, "arc_at2_stream_push");
  if (!pcm && n) FAIL_INT(ARC_E_ARG, "arc_at2_stream_push: pcm NULL with n %zu", n);
  double t = arc_time_ms();
  int rc = arc_at2_asr_stream_push(s->as, pcm, n);
  if (rc) tag_err(ARC_E_RUNTIME);
  if (!rc) after_push(s);
  s->compute_ms += arc_time_ms() - t;
  return rc;
#else
  (void)s;
  FAIL_INT(ARC_E_UNSUPPORTED, "arc_at2_stream_*: this libarc was built without ONNX Runtime");
#endif
}

int arc_at2_stream_end_turn(arc_at2_stream* s) {
  arc_clearerr();
  if (s && s->moon) {
    STREAM_CHECK(s, "arc_at2_stream_end_turn");
    double t = arc_time_ms();
    int f0, f1;
    const char* why;
    if (arc_seg_flush(s->seg, &f0, &f1, &why)) moon_close(s, f0, f1);
    arc_seg_free(s->seg);
    s->seg = arc_seg_new(&s->m->moon->seg);
    s->compute_ms += arc_time_ms() - t;
    return 0;
  }
#ifdef AT2_HAVE_ASR
  STREAM_CHECK(s, "arc_at2_stream_end_turn");
  double t = arc_time_ms();
  finalize(s);
  s->compute_ms += arc_time_ms() - t;
  return 0;
#else
  (void)s;
  FAIL_INT(ARC_E_UNSUPPORTED, "arc_at2_stream_*: this libarc was built without ONNX Runtime");
#endif
}

int arc_at2_stream_finish(arc_at2_stream* s) {
  arc_clearerr();
  if (s && s->moon) {
    STREAM_CHECK(s, "arc_at2_stream_finish");
    double t = arc_time_ms();
    moon_finish(s);
    s->finished = 1;
    s->compute_ms += arc_time_ms() - t;
    return 0;
  }
#ifdef AT2_HAVE_ASR
  STREAM_CHECK(s, "arc_at2_stream_finish");
  double t = arc_time_ms();
  int rc = arc_at2_asr_stream_finish(s->as);
  if (rc) tag_err(ARC_E_RUNTIME);
  s->finished = 1;
  if (!rc) {
    int n_tok = arc_at2_asr_stream_tokens(s->as);
    if (n_tok > s->seen && open_utt(s)) {
      uwords u;
      uw_get(s, &u);
      if (u.n) emit(s, ARC_AT2_OUT_PARTIAL, &u, NULL, NULL, NULL, 0);
      uw_free(&u);
      s->seen = n_tok;
    }
    finalize(s);
  }
  s->compute_ms += arc_time_ms() - t;
  return rc;
#else
  (void)s;
  FAIL_INT(ARC_E_UNSUPPORTED, "arc_at2_stream_*: this libarc was built without ONNX Runtime");
#endif
}

void arc_at2_stream_close(arc_at2_stream* s) {
  if (!s) return;
  if (s->moon) {
    moon_hindi_reset(s);
    arc_seg_free(s->seg);
    arc_free(s->buf);
    if (s->m && s->m->n_streams > 0) s->m->n_streams--;
    arc_free(s);
    return;
  }
#ifdef AT2_HAVE_ASR
  arc_at2_asr_stream_close(s->as);
  if (s->m && s->m->n_streams > 0) s->m->n_streams--;
#endif
  la_reset(s);
  stab_reset(s);
  arc_at2_live_free(s->live);
  arc_free(s->lc.stable);
  arc_free(s);
}

/* The word channel's pieces of words (each word tokenised alone, the tag layer's own
 * pieces_for), for a Hindi head run outside libarc (ONNX Runtime in the host). *pieces / *piece_word malloc'd (free
 * with arc_free_ints); returns the piece count, -1 on error. */
int arc_at2_word_pieces(arc_at2* m, const char* const* words, int nw, int** pieces, int** piece_word, int* n_words) {
  if (!m || !m->tags || !pieces || !piece_word) return -1;
  int nk = 0;
  int L = arc_at2_tags_pieces(m->tags, words, nw, pieces, piece_word, &nk);
  if (n_words) *n_words = nk;
  return L;
}

void arc_free_ints(int* p) { arc_free(p); }
