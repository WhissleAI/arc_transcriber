/* arc-serve: Arc Mini (libarc) as an HTTP + WebSocket service. No Python, no ONNX Runtime, no network at run time.
 *
 *   arc-serve [serve] [--port N] [--host ADDR] [--model DIR]
 *
 * Routes (deploy/openapi.yaml): POST /v1/audio/transcriptions (OpenAI-compatible, plus Arc's words, inline tags, linked
 * names, number values, utterance tags, events and speakers), WS /v1/realtime, GET /health, GET /v1/health/live,
 * GET /v1/health/ready, GET /v1/models, and SageMaker's GET /ping, POST /invocations, GET /execution-parameters.
 * Built with -DARC_SERVE_TAGGER (the combined image) it also links Arc Tagger (arc-tagger-c's tagsrv.c): POST /v1/tags,
 * tags on transcripts (tags=true) and on realtime finals.
 * Built against libarc's ONNX Runtime build (make -C deploy ARC_ORT=...) it also serves an Arc Transcriber v2 folder
 * (arc_model_kind: asr/, tags/, hindi/) through arc_at2_stream_*: the same routes with v2 fields (names, heads, hindi),
 * transcript.live and session.stats on the realtime route. ARC_STATIC_DIR / ARC_SAMPLES_DIR serve a demo page.
 *
 * Environment: PORT (8080), HOST (0.0.0.0), ARC_MODEL_DIR (else the first of /opt/ml/model, /repository,
 * /opt/arc/model holding Arc Mini, also in a mini/ subfolder), ARC_MODEL_ID (arc-mini), ARC_WORKERS (engines, 2),
 * ARC_THREADS (threads per engine; default cores / workers), ARC_DOMAIN (unknown), ARC_MAX_AUDIO_S (900),
 * ARC_MAX_BODY_MB (100), ARC_QUEUE_TIMEOUT_S (60), ARC_MAX_CONNECTIONS (64), ARC_ACCESS_LOG (1).
 * Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0 with the Whissle terms; see LICENSE. */
#define _GNU_SOURCE   /* strcasestr, M_PI, strdup, strtok_r, clock_gettime on glibc with -std=c11 */
#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <dirent.h>
#include <sys/stat.h>
#include <time.h>
#ifdef __APPLE__
#include <sys/sysctl.h>
#endif
#include <unistd.h>

#include "arc.h"
#include "audio.h"
#include "cJSON.h"
#include "http.h"
#include "arc_model_name.h"
#ifdef ARC_SERVE_TAGGER
#include "arctag.h"
#include "tagsrv.h"
#endif

#ifndef ARC_DEPLOY_VERSION
#define ARC_DEPLOY_VERSION "0.1.0"
#endif

/* ------------------------------------------------------------------ settings and the engine pool */
static struct {
  char model_dir[1200];
  char model_id[256];
  char domain[64];
  int workers, threads;
  double max_audio_s;
  int queue_timeout_s;
  char lm_path[1200];   /* ARC_LM: the n-gram LM every engine fuses ("" = none) */
  float lm_weight;      /* ARC_LM_WEIGHT; a request's lm_weight replaces it for that request */
  int lm_topk;
  arc_engine** e;
  int* busy;
  pthread_mutex_t mu;
  pthread_cond_t cv;
  int ready;
  int tagger;           /* the tagger is linked and loaded */
  time_t started;
  int kind;             /* arc_model_kind of the model folder: ARC_MODEL_V1 (Arc Mini) or ARC_MODEL_AT2 */
  arc_at2** m;          /* ARC_MODEL_AT2: the engines (S.e unused) */
  char at2_lookahead[8];   /* ARC_LOOKAHEAD: the default lookahead of v2 streams (70,6) */
  int hindi_loaded;     /* v2: hindi/ loaded on every engine (ARC_HINDI) */
  int at2_calibrated;   /* v2: use the model's calibration.json by default (ARC_CALIBRATED, default 1; per request "calibrated") */
  char static_dir[1200];   /* ARC_STATIC_DIR: files served at / (a demo page); "" = GET / answers the service JSON */
  char samples_dir[1200];  /* ARC_SAMPLES_DIR: WAV / names files served at /samples/ */
} S = {.mu = PTHREAD_MUTEX_INITIALIZER, .cv = PTHREAD_COND_INITIALIZER};

static const char* env_or(const char* k, const char* d) {
  const char* v = getenv(k);
  return v && *v ? v : d;
}

static int acquire_engine(int timeout_s) {
  struct timespec dl;
  clock_gettime(CLOCK_REALTIME, &dl);
  dl.tv_sec += timeout_s;
  pthread_mutex_lock(&S.mu);
  for (;;) {
    for (int i = 0; i < S.workers; ++i)
      if (!S.busy[i]) {
        S.busy[i] = 1;
        pthread_mutex_unlock(&S.mu);
        return i;
      }
    if (pthread_cond_timedwait(&S.cv, &S.mu, &dl) == ETIMEDOUT) {
      pthread_mutex_unlock(&S.mu);
      return -1;
    }
  }
}

/* back to the server's state: no names list, no context, no memory */
static void release_engine(int i) {
  if (S.kind == ARC_MODEL_AT2) {
    arc_at2_set_names(S.m[i], NULL, 0);
    pthread_mutex_lock(&S.mu);
    S.busy[i] = 0;
    pthread_cond_signal(&S.cv);
    pthread_mutex_unlock(&S.mu);
    return;
  }
  arc_engine* e = S.e[i];
  arc_set_names(e, NULL, 0);
  arc_set_context(e, NULL, NULL, 0, NULL, 0, NULL, NULL, 0);
  arc_memory(e, 0);
  arc_memory_reset(e);
  if (S.lm_path[0]) arc_set_lm_weight(e, S.lm_weight);
  pthread_mutex_lock(&S.mu);
  S.busy[i] = 0;
  pthread_cond_signal(&S.cv);
  pthread_mutex_unlock(&S.mu);
}

static int is_model_dir(const char* d) {
  char p[1300];
  struct stat st;
  if (arc_model_kind(d) == ARC_MODEL_AT2) return 1;   /* Arc Transcriber v2: tags/tags.json (+ asr/, hindi/) */
  snprintf(p, sizeof p, "%s/config.json", d);
  if (stat(p, &st)) return 0;
  snprintf(p, sizeof p, "%s/model.q4.safetensors", d);
  if (stat(p, &st)) return 0;
  snprintf(p, sizeof p, "%s/moonshine-streaming-tiny", d);
  return stat(p, &st) == 0;
}

static int find_model_dir(const char* given, char* out, size_t n) {
  const char* roots[] = {given, getenv("ARC_MODEL_DIR"), "/opt/ml/model", "/repository", "/opt/arc/model", NULL};
  const char* subs[] = {"", "/mini", "/arc-v1.1/mini", "/edge", NULL};
  for (int i = 0; i < 5; ++i) {
    if (!roots[i] || !*roots[i]) continue;
    for (int k = 0; subs[k]; ++k) {
      snprintf(out, n, "%s%s", roots[i], subs[k]);
      if (is_model_dir(out)) return 0;
    }
    if (i < 2) { snprintf(out, n, "%s", roots[i]); return -1; }
  }
  return -1;
}

/* ------------------------------------------------------------------ request options */
/* All request options end up in one cJSON object: multipart fields and query parameters as strings, JSON body keys as
 * they are, SageMaker custom attributes (k=v;k=v) as strings. */
static const char* opt_str(const cJSON* o, const char* k) {
  const cJSON* v = cJSON_GetObjectItemCaseSensitive(o, k);
  return cJSON_IsString(v) ? v->valuestring : NULL;
}

static int opt_bool(const cJSON* o, const char* k, int def) {
  const cJSON* v = cJSON_GetObjectItemCaseSensitive(o, k);
  if (cJSON_IsBool(v)) return cJSON_IsTrue(v);
  if (cJSON_IsNumber(v)) return v->valuedouble != 0;
  if (cJSON_IsString(v)) {
    const char* s = v->valuestring;
    if (!strcasecmp(s, "true") || !strcmp(s, "1") || !strcasecmp(s, "yes") || !strcasecmp(s, "on")) return 1;
    if (!strcasecmp(s, "false") || !strcmp(s, "0") || !strcasecmp(s, "no") || !strcasecmp(s, "off")) return 0;
  }
  return def;
}

static int opt_int(const cJSON* o, const char* k, int def) {
  const cJSON* v = cJSON_GetObjectItemCaseSensitive(o, k);
  if (cJSON_IsNumber(v)) return v->valueint;
  if (cJSON_IsString(v) && *v->valuestring) return atoi(v->valuestring);
  return def;
}

static float opt_float(const cJSON* o, const char* k, float def) {
  const cJSON* v = cJSON_GetObjectItemCaseSensitive(o, k);
  if (cJSON_IsNumber(v)) return (float)v->valuedouble;
  if (cJSON_IsString(v) && *v->valuestring) return (float)atof(v->valuestring);
  return def;
}

/* a request's lm_weight: 0 if absent (the server's weight), 1 and *w if valid, -1 and a message if not */
static int opt_lm_weight(const cJSON* o, float* w, char* err, size_t n) {
  const cJSON* v = cJSON_GetObjectItemCaseSensitive(o, "lm_weight");
  if (!v || (cJSON_IsString(v) && !*v->valuestring)) return 0;
  char* end = NULL;
  double x = cJSON_IsNumber(v) ? v->valuedouble : cJSON_IsString(v) ? strtod(v->valuestring, &end) : -1;
  if ((end && *end) || !(x >= 0 && x <= 4)) {
    snprintf(err, n, "lm_weight: a number 0-4");
    return -1;
  }
  if (x > 0 && !S.lm_path[0]) {
    snprintf(err, n, "lm_weight: this server has no n-gram LM (ARC_LM)");
    return -1;
  }
  *w = (float)x;
  return 1;
}

static void opt_set_str(cJSON* o, const char* k, const char* v) {
  if (cJSON_GetObjectItemCaseSensitive(o, k)) return;   /* the first source wins */
  cJSON_AddStringToObject(o, k, v);
}

static void add_query_opts(const http_req* r, cJSON* o) {
  static const char* K[] = {"model", "prompt", "names", "response_format", "language", "domain", "events", "words", "trunk",
                            "numbers", "link_names", "one_utterance", "beams", "terms", "topic", "tags", "tagger_domain",
                            "sample_rate", "channels", "partials", "frames", "delay_ms", "lm_weight",
                            /* Arc Transcriber v2 */ "lookahead", "hindi", "hindi_every", "hindi_beam", "endpoint_ms", "live_tags",
                            "partial_tags_ms", "calibrated", "partial_tags_raw", "hold_margin", "hold_updates", "commit_s",
                            "utt_min_words", "utt_pause_s", "first_show", "speaker_focus", "speaker_focus_action",
                            "speaker_focus_margin_db", NULL};
  char v[4096];
  for (int i = 0; K[i]; ++i)
    if (http_query(r, K[i], v, sizeof v)) opt_set_str(o, K[i], v);
}

static void add_custom_attributes(const http_req* r, cJSON* o) {
  const char* ca = http_header(r, "X-Amzn-SageMaker-Custom-Attributes");
  if (!ca) return;
  char* s = strdup(ca);
  char* save = NULL;
  for (char* kv = strtok_r(s, ";,", &save); kv; kv = strtok_r(NULL, ";,", &save)) {
    while (*kv == ' ') ++kv;
    char* eq = strchr(kv, '=');
    if (!eq) continue;
    *eq = 0;
    opt_set_str(o, kv, eq + 1);
  }
  free(s);
}

/* the names list: a JSON array (strings or {name, kind, group, aliases}), or names separated by newlines / commas */
typedef struct {
  arc_name_entry* e;
  int n;
  cJSON* keep;   /* owns the strings */
} names_t;

static void names_free(names_t* nl) {
  for (int i = 0; i < nl->n; ++i) free((void*)nl->e[i].aliases);
  free(nl->e);
  cJSON_Delete(nl->keep);
  memset(nl, 0, sizeof *nl);
}

static int names_parse(const cJSON* v, names_t* nl, char* err, size_t el) {
  memset(nl, 0, sizeof *nl);
  if (!v) return 0;
  cJSON* arr = NULL;
  if (cJSON_IsArray(v)) arr = cJSON_Duplicate(v, 1);
  else if (cJSON_IsString(v)) {
    const char* s = v->valuestring;
    while (isspace((unsigned char)*s)) ++s;
    if (*s == '[') {
      arr = cJSON_Parse(s);
      if (!cJSON_IsArray(arr)) { cJSON_Delete(arr); snprintf(err, el, "names: invalid JSON array"); return -1; }
    } else if (*s) {
      arr = cJSON_CreateArray();
      char* c = strdup(s);
      char* save = NULL;
      for (char* t = strtok_r(c, "\n,", &save); t; t = strtok_r(NULL, "\n,", &save)) {
        while (isspace((unsigned char)*t)) ++t;
        char* e = t + strlen(t);
        while (e > t && isspace((unsigned char)e[-1])) *--e = 0;
        if (*t) cJSON_AddItemToArray(arr, cJSON_CreateString(t));
      }
      free(c);
    }
  } else { snprintf(err, el, "names: a JSON array or a string"); return -1; }
  if (!arr) return 0;
  int n = cJSON_GetArraySize(arr);
  if (n > 5000) { cJSON_Delete(arr); snprintf(err, el, "names: at most 5000 entries"); return -1; }
  nl->keep = arr;
  nl->e = calloc((size_t)n + 1, sizeof *nl->e);
  const cJSON* it;
  cJSON_ArrayForEach(it, arr) {
    arc_name_entry* x = &nl->e[nl->n];
    if (cJSON_IsString(it)) x->name = it->valuestring;
    else if (cJSON_IsObject(it)) {
      x->name = opt_str(it, "name");
      if (!x->name) continue;
      x->kind = opt_str(it, "kind");
      x->group = opt_str(it, "group");
      const cJSON* al = cJSON_GetObjectItemCaseSensitive(it, "aliases");
      if (cJSON_IsArray(al) && cJSON_GetArraySize(al)) {
        int na = cJSON_GetArraySize(al), k = 0;
        const char** a = calloc((size_t)na, sizeof(char*));
        const cJSON* s;
        cJSON_ArrayForEach(s, al) if (cJSON_IsString(s)) a[k++] = s->valuestring;
        x->aliases = a;
        x->n_aliases = k;
      }
    } else continue;
    nl->n++;
  }
  return 0;
}

/* a list of strings: JSON array or comma-separated */
static int str_list(const cJSON* v, const char*** out, cJSON** keep) {
  *out = NULL;
  *keep = NULL;
  if (!v) return 0;
  cJSON* arr = NULL;
  if (cJSON_IsArray(v)) arr = cJSON_Duplicate(v, 1);
  else if (cJSON_IsString(v)) {
    if (v->valuestring[0] == '[') arr = cJSON_Parse(v->valuestring);
    else {
      arr = cJSON_CreateArray();
      char* c = strdup(v->valuestring);
      char* save = NULL;
      for (char* t = strtok_r(c, ",", &save); t; t = strtok_r(NULL, ",", &save)) {
        while (*t == ' ') ++t;
        if (*t) cJSON_AddItemToArray(arr, cJSON_CreateString(t));
      }
      free(c);
    }
  }
  if (!cJSON_IsArray(arr)) { cJSON_Delete(arr); return 0; }
  int n = 0;
  const char** a = calloc((size_t)cJSON_GetArraySize(arr) + 1, sizeof(char*));
  const cJSON* s;
  cJSON_ArrayForEach(s, arr) if (cJSON_IsString(s)) a[n++] = s->valuestring;
  *out = a;
  *keep = arr;
  return n;
}

/* ------------------------------------------------------------------ JSON output */
static double rnd(double x, int d) {
  double p = pow(10, d);
  return round(x * p) / p;
}

static void add_num(cJSON* o, const char* k, double v, int d) { cJSON_AddNumberToObject(o, k, rnd(v, d)); }
static void add_str_or_null(cJSON* o, const char* k, const char* v) {
  if (v) cJSON_AddStringToObject(o, k, v);
  else cJSON_AddNullToObject(o, k);
}
static void add_p_or_null(cJSON* o, const char* k, float p) {
  if (p >= 0) add_num(o, k, p, 4);
  else cJSON_AddNullToObject(o, k);
}

static cJSON* words_json(const arc_word* w, int n, const char* key, int with_tags) {
  cJSON* a = cJSON_CreateArray();
  for (int i = 0; i < n; ++i) {
    cJSON* o = cJSON_CreateObject();
    cJSON_AddStringToObject(o, key, w[i].text);
    add_num(o, "start", w[i].start, 3);
    add_num(o, "end", w[i].end, 3);
    if (with_tags && w[i].tag) {
      cJSON_AddStringToObject(o, "tag", w[i].tag);
      cJSON_AddBoolToObject(o, "tag_begin", w[i].tag_begin);
    }
    cJSON_AddItemToArray(a, o);
  }
  return a;
}

static char* full_text(const arc_result* r) {
  size_t L = 1;
  for (int i = 0; i < r->n_utts; ++i) L += strlen(r->utts[i].text) + 1;
  char* s = malloc(L);
  s[0] = 0;
  for (int i = 0; i < r->n_utts; ++i) {
    if (!*r->utts[i].text) continue;
    if (*s) strcat(s, " ");
    strcat(s, r->utts[i].text);
  }
  return s;
}

static cJSON* utt_json(const arc_utt* u, int id) {
  cJSON* o = cJSON_CreateObject();
  if (id >= 0) cJSON_AddNumberToObject(o, "id", id);
  add_num(o, "start", u->start, 3);
  add_num(o, "end", u->end, 3);
  cJSON_AddStringToObject(o, "text", u->text ? u->text : "");
  cJSON* tg = cJSON_AddArrayToObject(o, "tags");
  for (int k = 0; k < u->n_tags; ++k) {
    cJSON* t = cJSON_CreateObject();
    cJSON_AddStringToObject(t, "tag", u->tags[k].tag);
    cJSON_AddStringToObject(t, "text", u->tags[k].text ? u->tags[k].text : "");
    cJSON_AddNumberToObject(t, "word_begin", u->tags[k].word_begin);
    cJSON_AddNumberToObject(t, "word_end", u->tags[k].word_end);
    cJSON_AddItemToArray(tg, t);
  }
  if (u->intent.label) {
    cJSON* t = cJSON_AddObjectToObject(o, "intent");
    cJSON_AddStringToObject(t, "label", u->intent.label);
    add_num(t, "p", u->intent.p, 4);
  } else cJSON_AddNullToObject(o, "intent");
  if (u->act.label) {
    cJSON* t = cJSON_AddObjectToObject(o, "act");
    cJSON_AddStringToObject(t, "label", u->act.label);
    add_num(t, "p", u->act.p, 4);
  } else cJSON_AddNullToObject(o, "act");
  add_p_or_null(o, "device_directed", u->device_directed);
  add_p_or_null(o, "command_complete", u->command_complete);
  add_p_or_null(o, "directed_head", u->directed_head);
  cJSON_AddItemToObject(o, "words", words_json(u->words, u->n_words, "word", 1));
  if (u->n_alts > 1) {
    cJSON* a = cJSON_AddArrayToObject(o, "alternatives");
    for (int k = 0; k < u->n_alts; ++k) {
      cJSON* x = cJSON_CreateObject();
      cJSON_AddStringToObject(x, "text", u->alts[k]);
      add_num(x, "score", u->alt_scores[k], 4);
      cJSON_AddItemToArray(a, x);
    }
  }
  return o;
}

static cJSON* names_json(const arc_result* r) {
  cJSON* a = cJSON_CreateArray();
  for (int i = 0; i < r->n_names; ++i) {
    const arc_name* m = &r->names[i];
    cJSON* o = cJSON_CreateObject();
    cJSON_AddStringToObject(o, "heard", m->heard ? m->heard : "");
    add_str_or_null(o, "entity", m->entity);
    cJSON_AddStringToObject(o, "state", m->state ? m->state : "");
    cJSON_AddStringToObject(o, "tag", m->tag ? m->tag : "");
    if (m->kb_index >= 0) cJSON_AddNumberToObject(o, "kb_index", m->kb_index);
    else cJSON_AddNullToObject(o, "kb_index");
    add_p_or_null(o, "p", m->p);
    add_num(o, "start", m->start, 3);
    add_num(o, "end", m->end, 3);
    add_str_or_null(o, "src", m->src);
    add_str_or_null(o, "via", m->via);
    cJSON_AddBoolToObject(o, "show", m->show);
    cJSON_AddItemToArray(a, o);
  }
  return a;
}

static void add_value(cJSON* o, const char* k, int has, double v, int is_int) {
  if (!has) cJSON_AddNullToObject(o, k);
  else if (is_int) cJSON_AddNumberToObject(o, k, (double)llround(v));
  else cJSON_AddNumberToObject(o, k, v);
}

/* arc_audio's date / iso on a number of kind "date" that names one (absent otherwise, as there) */
static void add_date(cJSON* o, const arc_result* r, int i) {
  const arc_date* d = arc_number_date(r, i);
  if (!d) return;
  cJSON* x = cJSON_AddObjectToObject(o, "date");
  add_value(x, "year", d->year != 0, d->year, 1);
  add_value(x, "month", d->month != 0, d->month, 1);
  add_value(x, "day", d->day != 0, d->day, 1);
  add_str_or_null(o, "iso", d->iso);
}

static cJSON* numbers_json(const arc_result* r) {
  cJSON* a = cJSON_CreateArray();
  for (int i = 0; i < r->n_numbers; ++i) {
    const arc_number* m = &r->numbers[i];
    cJSON* o = cJSON_CreateObject();
    cJSON_AddStringToObject(o, "heard", m->heard ? m->heard : "");
    add_str_or_null(o, "kind", m->kind);
    add_str_or_null(o, "unit", m->unit);
    add_value(o, "value", m->has_value, m->value, m->value_int);
    add_value(o, "value2", m->has_value2, m->value2, m->value2_int);
    cJSON_AddStringToObject(o, "state", m->state ? m->state : "");
    add_num(o, "start", m->start, 3);
    add_num(o, "end", m->end, 3);
    add_date(o, r, i);
    cJSON_AddItemToArray(a, o);
  }
  return a;
}

static cJSON* events_json(const arc_event* ev, int n) {
  cJSON* a = cJSON_CreateArray();
  for (int i = 0; i < n; ++i) {
    cJSON* o = cJSON_CreateObject();
    cJSON_AddStringToObject(o, "label", ev[i].label);
    add_num(o, "start", ev[i].start, 2);
    add_num(o, "end", ev[i].end, 2);
    add_num(o, "p", ev[i].p, 4);
    cJSON_AddItemToArray(a, o);
  }
  return a;
}

/* arc_audio's "diarization": [{"speaker", "start", "end"}] */
static void add_turns(cJSON* o, int nt, const arc_speaker_turn* tu) {
  cJSON* d = cJSON_AddArrayToObject(o, "diarization");
  for (int i = 0; i < nt; ++i) {
    cJSON* x = cJSON_CreateObject();
    cJSON_AddStringToObject(x, "speaker", tu[i].speaker);
    add_num(x, "start", tu[i].start, 1);
    add_num(x, "end", tu[i].end, 1);
    cJSON_AddItemToArray(d, x);
  }
}

/* arc_audio's "speakers": {"S1": {"groups": {"speaker.role": {"label", "p"}}, "tags": {}, "last_seen"}} */
static void add_speakers(cJSON* o, int ns, const arc_speaker* sp) {
  cJSON* so = cJSON_AddObjectToObject(o, "speakers");
  for (int i = 0; i < ns; ++i) {
    cJSON* x = cJSON_AddObjectToObject(so, sp[i].id);
    cJSON* g = cJSON_AddObjectToObject(x, "groups");
    for (int k = 0; k < sp[i].n_groups; ++k) {
      cJSON* y = cJSON_AddObjectToObject(g, sp[i].groups[k].group);
      cJSON_AddStringToObject(y, "label", sp[i].groups[k].label);
      add_num(y, "p", sp[i].groups[k].p, 4);
    }
    cJSON* t = cJSON_AddObjectToObject(x, "tags");
    for (int k = 0; k < sp[i].n_tags; ++k) add_num(t, sp[i].tags[k].label, sp[i].tags[k].p, 4);
    add_num(x, "last_seen", sp[i].last_seen, 1);
  }
}

/* both, when the result has a speaker read-out (the trunk ran) */
static void add_result_speakers(cJSON* o, const arc_result* r) {
  const arc_speaker* sp;
  const arc_speaker_turn* tu;
  int ns = arc_speakers(r, &sp), nt = arc_diarization(r, &tu);
  if (ns < 0) return;
  add_speakers(o, ns, sp);
  add_turns(o, nt, tu);
}

/* arc-transcribe --json's record (arc_audio's keys: tools/dump_names.py writes the same), for parity checks */
static cJSON* arc_json_record(const arc_result* r, const char* domain) {
  cJSON* o = cJSON_CreateObject();
  cJSON_AddStringToObject(o, "domain", domain);
  cJSON* tr = cJSON_AddArrayToObject(o, "transcript");
  for (int i = 0; i < r->n_utts; ++i) {
    const arc_utt* u = &r->utts[i];
    cJSON* x = cJSON_CreateObject();
    add_num(x, "start", u->start, 1);
    add_num(x, "end", u->end, 1);
    cJSON_AddStringToObject(x, "text", u->text);
    cJSON_AddItemToObject(x, "words", words_json(u->words, u->n_words, "text", 1));
    cJSON* tg = cJSON_AddArrayToObject(x, "tags");
    for (int k = 0; k < u->n_tags; ++k) {
      cJSON* t = cJSON_CreateArray();
      cJSON_AddItemToArray(t, cJSON_CreateString(u->tags[k].tag));
      cJSON_AddItemToArray(t, cJSON_CreateString(u->tags[k].text));
      cJSON_AddItemToArray(tg, t);
    }
    if (arc_speakers(r, NULL) >= 0) add_str_or_null(x, "speaker", arc_utt_speaker(r, i));   /* arc_transcriber's lines */
    cJSON_AddItemToArray(tr, x);
  }
  cJSON* nm = cJSON_AddArrayToObject(o, "names");
  for (int i = 0; i < r->n_names; ++i) {
    const arc_name* m = &r->names[i];
    cJSON* x = cJSON_CreateObject();
    add_num(x, "start", m->start, 3);
    add_num(x, "end", m->end, 3);
    cJSON_AddStringToObject(x, "tag", m->tag);
    cJSON_AddStringToObject(x, "heard", m->heard);
    add_str_or_null(x, "entity", m->entity);
    cJSON_AddStringToObject(x, "state", m->state);
    cJSON_AddStringToObject(x, "src", m->src);
    if (m->p >= 0) add_num(x, "p", m->p, 4);
    if (m->model_p >= 0) {
      cJSON* md = cJSON_AddObjectToObject(x, "model");
      add_str_or_null(md, "entity", m->model_entity);
      add_num(md, "p", m->model_p, 4);
    }
    if (m->via) cJSON_AddStringToObject(x, "via", m->via);
    if (m->snap_score >= 0) add_num(x, "snap_score", m->snap_score, 3);
    if (m->kb_index >= 0) cJSON_AddNumberToObject(x, "kb_index", m->kb_index);
    if (m->span_p >= 0) add_num(x, "span_p", m->span_p, 4);
    cJSON_AddBoolToObject(x, "show", m->show);
    cJSON* ws = cJSON_AddArrayToObject(x, "words");
    for (int k = 0; k < m->n_words; ++k) {
      cJSON* w = cJSON_CreateObject();
      cJSON_AddStringToObject(w, "w", m->words[k].text);
      add_num(w, "start", m->words[k].start, 3);
      add_num(w, "end", m->words[k].end, 3);
      cJSON_AddItemToArray(ws, w);
    }
    cJSON_AddItemToArray(nm, x);
  }
  cJSON* nu = cJSON_AddArrayToObject(o, "numbers");
  for (int i = 0; i < r->n_numbers; ++i) {
    const arc_number* m = &r->numbers[i];
    cJSON* x = cJSON_CreateObject();
    add_num(x, "start", m->start, 3);
    add_num(x, "end", m->end, 3);
    add_str_or_null(x, "kind", m->kind);
    add_str_or_null(x, "unit", m->unit);
    cJSON_AddStringToObject(x, "heard", m->heard);
    add_value(x, "value", m->has_value, m->value, m->value_int);
    add_value(x, "value2", m->has_value2, m->value2, m->value2_int);
    cJSON_AddStringToObject(x, "state", m->state);
    add_str_or_null(x, "kind_head", m->kind_head);
    add_date(x, r, i);
    cJSON_AddItemToArray(nu, x);
  }
  cJSON_AddItemToObject(o, "audio_events", events_json(r->events, r->n_events));
  add_result_speakers(o, r);
  return o;
}

static void fmt_ts(char* b, size_t n, double t, char sep) {
  if (t < 0) t = 0;
  long ms = lround(t * 1000);
  snprintf(b, n, "%02ld:%02ld:%02ld%c%03ld", ms / 3600000, ms / 60000 % 60, ms / 1000 % 60, sep, ms % 1000);
}

static char* subtitles(const arc_result* r, int vtt) {
  size_t cap = 256, len = 0;
  char* s = malloc(cap);
  s[0] = 0;
  if (vtt) len += (size_t)snprintf(s, cap, "WEBVTT\n\n");
  int k = 0;
  for (int i = 0; i < r->n_utts; ++i) {
    const arc_utt* u = &r->utts[i];
    if (!*u->text) continue;
    char a[32], b[32];
    fmt_ts(a, sizeof a, u->start, vtt ? '.' : ',');
    fmt_ts(b, sizeof b, u->end, vtt ? '.' : ',');
    size_t need = strlen(u->text) + 96;
    while (len + need >= cap) cap *= 2;
    s = realloc(s, cap);
    if (vtt) len += (size_t)snprintf(s + len, cap - len, "%s --> %s\n%s\n\n", a, b, u->text);
    else len += (size_t)snprintf(s + len, cap - len, "%d\n%s --> %s\n%s\n\n", ++k, a, b, u->text);
  }
  return s;
}

/* ------------------------------------------------------------------ transcription */
typedef struct {
  int status;
  char err[1024];
  const char* err_type;
} outcome;

static void fail(outcome* oc, int status, const char* type, const char* msg) {
  oc->status = status;
  oc->err_type = type;
  snprintf(oc->err, sizeof oc->err, "%s", msg);
}

/* decode one audio payload (bytes + an optional declared content type) to 16 kHz mono */
static float* decode_audio(const unsigned char* d, size_t n, const char* ctype, const cJSON* opts, size_t* ns, outcome* oc) {
  char err[512] = "";
  float* pcm = NULL;
  if (n == 0) { fail(oc, 400, "invalid_request_error", "empty audio"); return NULL; }
  if (n >= 4 && (!memcmp(d, "fLaC", 4) || !memcmp(d, "OggS", 4) || !memcmp(d, "ID3", 3) || (d[0] == 0xFF && (d[1] & 0xE0) == 0xE0) ||
                 (n >= 8 && !memcmp(d + 4, "ftyp", 4)) || !memcmp(d, "\x1a\x45\xdf\xa3", 4))) {
    fail(oc, 415, "invalid_request_error",
         "this server decodes WAV and raw PCM16 only (no MP3 / FLAC / Ogg / MP4 / WebM decoder is linked); convert first, "
         "for example: ffmpeg -i in.mp3 -ar 16000 -ac 1 out.wav");
    return NULL;
  }
  if (audio_is_wav(d, n)) {
    int rate = 0;
    pcm = audio_decode_wav(d, n, ns, &rate, err, sizeof err);
  } else if (!ctype || !strncasecmp(ctype, "audio/pcm", 9) || !strncasecmp(ctype, "audio/l16", 9) ||
             !strncasecmp(ctype, "audio/raw", 9) || !strncasecmp(ctype, "application/octet-stream", 24) ||
             !strncasecmp(ctype, "audio/x-raw", 11)) {
    int rate = opt_int(opts, "sample_rate", 16000), ch = opt_int(opts, "channels", 1);
    if (ctype) {   /* audio/L16;rate=8000;channels=2 */
      const char* p = strcasestr(ctype, "rate=");
      if (p) rate = atoi(p + 5);
      p = strcasestr(ctype, "channels=");
      if (p) ch = atoi(p + 9);
    }
    pcm = audio_decode_pcm16(d, n, rate, ch, ns, err, sizeof err);
  } else {
    char m[640];
    snprintf(m, sizeof m, "unsupported audio type %s: send audio/wav (any PCM / float WAV) or audio/pcm (16-bit LE, ?sample_rate=)", ctype);
    fail(oc, 415, "invalid_request_error", m);
    return NULL;
  }
  if (!pcm) { fail(oc, 400, "invalid_request_error", err); return NULL; }
  if ((double)*ns / ARC_SAMPLE_RATE > S.max_audio_s) {
    char m[256];
    snprintf(m, sizeof m, "audio is %.0f s; this server takes at most %.0f s per request (ARC_MAX_AUDIO_S)", (double)*ns / ARC_SAMPLE_RATE, S.max_audio_s);
    free(pcm);
    fail(oc, 413, "invalid_request_error", m);
    return NULL;
  }
  return pcm;
}

#ifdef ARC_SERVE_TAGGER
/* the transcript's words -> arctag words (times, eou at each utterance end) */
static char* result_words_for_tagger(const arc_result* r) {
  cJSON* a = cJSON_CreateArray();
  for (int i = 0; i < r->n_utts; ++i) {
    const arc_utt* u = &r->utts[i];
    int before = cJSON_GetArraySize(a);
    if (u->n_words) {
      for (int k = 0; k < u->n_words; ++k) {
        cJSON* w = cJSON_CreateObject();
        cJSON_AddStringToObject(w, "w", u->words[k].text);
        add_num(w, "t0", u->words[k].start, 3);
        add_num(w, "t1", u->words[k].end, 3);
        cJSON_AddItemToArray(a, w);
      }
    } else {
      char* c = strdup(u->text ? u->text : "");
      char* save = NULL;
      for (char* t = strtok_r(c, " ", &save); t; t = strtok_r(NULL, " ", &save)) {
        cJSON* w = cJSON_CreateObject();
        cJSON_AddStringToObject(w, "w", t);
        cJSON_AddItemToArray(a, w);
      }
      free(c);
    }
    int after = cJSON_GetArraySize(a);
    if (after > before) cJSON_AddBoolToObject(cJSON_GetArrayItem(a, after - 1), "eou", 1);
  }
  char* s = cJSON_GetArraySize(a) ? cJSON_PrintUnformatted(a) : NULL;
  cJSON_Delete(a);
  return s;
}

static cJSON* tagger_opts(const cJSON* opts) {
  const cJSON* t = cJSON_GetObjectItemCaseSensitive(opts, "tagger");
  cJSON* o = NULL;
  if (cJSON_IsObject(t)) o = cJSON_Duplicate(t, 1);
  else if (cJSON_IsString(t) && t->valuestring[0] == '{') o = cJSON_Parse(t->valuestring);
  const char* d = opt_str(opts, "tagger_domain");
  if (d) {
    if (!o) o = cJSON_CreateObject();
    cJSON_DeleteItemFromObjectCaseSensitive(o, "domain");
    cJSON_AddStringToObject(o, "domain", d);
  }
  return o;
}
#endif

/* ------------------------------------------------------------------ Arc Transcriber v2 (ARC_MODEL_AT2) */
/* v2 utterance heads (one row each) as {head: {...}}: cls / soft -> label, p (soft: also every label's p); bin -> p;
 * mbin / soft_mb -> labels at p >= 0.5 with their p; reg -> {label: value}. Word, frame and per-second heads are
 * given as tags and events instead. */
static cJSON* at2_heads_json(const arc_result* r, int i) {
  const arc_head* h = NULL;
  int nh = arc_utt_heads(r, i, &h);
  cJSON* o = cJSON_CreateObject();
  for (int k = 0; k < nh; ++k) {
    const arc_head* x = &h[k];
    if (x->rows != 1 || !strcmp(x->kind, "word") || !strcmp(x->kind, "wbin") || !strcmp(x->kind, "frame") ||
        !strcmp(x->kind, "sec") || !strcmp(x->kind, "fbin"))
      continue;
    cJSON* y = cJSON_AddObjectToObject(o, x->head);
    const float* thr = arc_utt_head_thresholds(r, i, k);
    if (!strcmp(x->kind, "cls") || !strcmp(x->kind, "soft")) {
      int b = 0;
      for (int c = 1; c < x->n; ++c)
        if (x->p[c] > x->p[b]) b = c;
      cJSON_AddStringToObject(y, "label", x->label ? x->label : x->labels[b]);
      add_num(y, "p", x->label ? x->label_p : x->p[b], 4);
      /* shown: the calibrated label clears its threshold (else abstain) and the live display shows it */
      cJSON_AddBoolToObject(y, "shown", arc_utt_head_shown(r, i, k));
      if (!strcmp(x->kind, "soft")) {
        cJSON* d = cJSON_AddObjectToObject(y, "dist");
        for (int c = 0; c < x->n; ++c) add_num(d, x->labels[c], x->p[c], 4);
      }
    } else if (!strcmp(x->kind, "bin") && x->n == 1) {
      add_num(y, "p", x->p[0], 4);
      if (thr) cJSON_AddBoolToObject(y, "on", x->p[0] >= thr[0]);   /* calibrated: p at or above the head's threshold */
    } else if (!strcmp(x->kind, "reg")) {
      for (int c = 0; c < x->n; ++c) add_num(y, x->labels[c], x->p[c], 4);
    } else {   /* bin with several labels, mbin, soft_mb: the labels that fire (calibrated thresholds, else 0.5) */
      for (int c = 0; c < x->n; ++c)
        if (x->p[c] >= (thr ? thr[c] : 0.5f)) add_num(y, x->labels[c], x->p[c], 4);
    }
  }
  return o;
}

/* one v2 utterance: the v1 segment shape (utt_json) plus names, events, heads and hindi */
static cJSON* at2_utt_json(const arc_result* r, int i, int id) {
  cJSON* o = utt_json(&r->utts[i], id);
  /* the calibrated probability of each word's tag */
  cJSON* ws = cJSON_GetObjectItemCaseSensitive(o, "words");
  int nw = cJSON_GetArraySize(ws);
  for (int k = 0; k < nw; ++k) {
    float p = arc_utt_word_tag_p(r, i, k);
    if (p >= 0) add_num(cJSON_GetArrayItem(ws, k), "tag_p", p, 4);
  }
  cJSON_AddItemToObject(o, "names", names_json(r));
  cJSON_AddItemToObject(o, "events", events_json(r->events, r->n_events));
  cJSON_AddItemToObject(o, "heads", at2_heads_json(r, i));
  add_str_or_null(o, "hindi", arc_utt_hindi(r, i));
  return o;
}

static int at2_hindi_mode(const char* v, int def) {
  if (!v || !*v) return def;
  if (!strcmp(v, "off") || !strcmp(v, "0") || !strcmp(v, "false")) return ARC_AT2_HINDI_OFF;
  if (!strcmp(v, "live")) return ARC_AT2_HINDI_LIVE;
  return ARC_AT2_HINDI_FINAL;
}

static const char* at2_lookahead(const char* v) {
  if (!v || !*v) return S.at2_lookahead;
  if (!strcmp(v, "70,1") || !strcmp(v, "160") || !strcmp(v, "70_1")) return "70,1";
  if (!strcmp(v, "70,6") || !strcmp(v, "560") || !strcmp(v, "70_6")) return "70,6";
  return NULL;
}

/* Speaker focus (v2; arc.h "Speaker focus"): speaker_focus off (default: nothing changes) | main (keep the dominant
 * talker); speaker_focus_action ignore (default: the audio is gated before the ASR, so the background talker's words
 * are not transcribed) | retain (the audio is left as is and each final word carries focus: "main" | "background");
 * speaker_focus_margin_db overrides the gate's margin. */
typedef struct {
  int on;       /* 0 off, 1 main */
  int retain;   /* 1 retain, 0 ignore */
  float margin_db;
} focus_opt;

/* 0 and *f on success (an absent option leaves *f as it is); -1 and a message */
static int focus_parse(const cJSON* o, focus_opt* f, char* err, size_t el) {
  const char* m = opt_str(o, "speaker_focus");
  const cJSON* mv = cJSON_GetObjectItemCaseSensitive(o, "speaker_focus");
  if (cJSON_IsBool(mv)) m = cJSON_IsTrue(mv) ? "main" : "off";
  if (m && *m) {
    if (!strcmp(m, "off") || !strcmp(m, "false") || !strcmp(m, "0")) f->on = 0;
    else if (!strcmp(m, "main")) f->on = 1;
    else if (!strcmp(m, "enrolled")) {
      snprintf(err, el, "speaker_focus=enrolled (a caller voiceprint) is not available yet: off | main");
      return -1;
    } else {
      snprintf(err, el, "speaker_focus: off | main");
      return -1;
    }
  }
  const char* a = opt_str(o, "speaker_focus_action");
  if (a && *a) {
    if (!strcmp(a, "ignore")) f->retain = 0;
    else if (!strcmp(a, "retain")) f->retain = 1;
    else {
      snprintf(err, el, "speaker_focus_action: ignore | retain");
      return -1;
    }
  }
  float mg = opt_float(o, "speaker_focus_margin_db", f->margin_db);
  if (!(mg >= 0 && mg <= 60)) {
    snprintf(err, el, "speaker_focus_margin_db: 0-60 (0 = default)");
    return -1;
  }
  f->margin_db = mg;
  return 0;
}

static arc_focus* focus_new(const focus_opt* f) {
  arc_focus_config c;
  arc_focus_config_default(&c);
  if (f->margin_db > 0) c.margin_db = f->margin_db;
  return arc_focus_new(&c);
}

static void focus_json(cJSON* o, const focus_opt* f) {
  cJSON* x = cJSON_AddObjectToObject(o, "speaker_focus");
  cJSON_AddStringToObject(x, "mode", f->on ? "main" : "off");
  cJSON_AddStringToObject(x, "action", f->retain ? "retain" : "ignore");
  arc_focus_config c;
  arc_focus_config_default(&c);
  add_num(x, "margin_db", f->margin_db > 0 ? f->margin_db : c.margin_db, 2);
}

/* retain: mark each word of a words array {word, start, end} with focus main / background (t0: the focus' start in
 * stream seconds) */
static void focus_mark_words(cJSON* ws, const arc_focus* f, double t0) {
  cJSON* w;
  cJSON_ArrayForEach(w, ws) {
    const cJSON* a = cJSON_GetObjectItemCaseSensitive(w, "start");
    const cJSON* b = cJSON_GetObjectItemCaseSensitive(w, "end");
    if (!cJSON_IsNumber(a) || !cJSON_IsNumber(b)) continue;
    float s = arc_focus_word(f, (float)(a->valuedouble - t0), (float)(b->valuedouble - t0));
    cJSON_AddStringToObject(w, "focus", s == 0.0f ? "background" : "main");
  }
}

/* a file through the live stream path (so long clips split into utterances), collected for the batch routes */
typedef struct {
  cJSON* segs;
  cJSON* allw;
  cJSON* names;
  cJSON* events;
  char* text;
  size_t text_len;
  const arc_focus* focus;   /* speaker_focus retain: mark the words */
} at2_collect;

static void at2_collect_out(const arc_at2_stream_out* out, void* user) {
  at2_collect* c = user;
  if (out->kind != ARC_AT2_OUT_FINAL || !out->r || !out->r->n_utts) return;
  int id = cJSON_GetArraySize(c->segs);
  cJSON* seg = at2_utt_json(out->r, 0, id);
  cJSON* nm = cJSON_DetachItemFromObjectCaseSensitive(seg, "names");
  cJSON* ev = cJSON_DetachItemFromObjectCaseSensitive(seg, "events");
  cJSON* it;
  while ((it = cJSON_DetachItemFromArray(nm, 0))) cJSON_AddItemToArray(c->names, it);
  while ((it = cJSON_DetachItemFromArray(ev, 0))) cJSON_AddItemToArray(c->events, it);
  cJSON_Delete(nm);
  cJSON_Delete(ev);
  cJSON_AddItemToArray(c->segs, seg);
  if (c->focus) focus_mark_words(cJSON_GetObjectItemCaseSensitive(seg, "words"), c->focus, 0);
  const arc_utt* u = &out->r->utts[0];
  for (int k = 0; k < u->n_words; ++k) {
    cJSON* x = cJSON_CreateObject();
    cJSON_AddStringToObject(x, "word", u->words[k].text);
    add_num(x, "start", u->words[k].start, 3);
    add_num(x, "end", u->words[k].end, 3);
    if (u->words[k].tag) cJSON_AddStringToObject(x, "tag", u->words[k].tag);
    cJSON_AddNumberToObject(x, "segment", id);
    if (c->focus) cJSON_AddStringToObject(x, "focus", arc_focus_word(c->focus, u->words[k].start, u->words[k].end) == 0.0f ? "background" : "main");
    cJSON_AddItemToArray(c->allw, x);
  }
  size_t l = strlen(u->text ? u->text : "");
  if (l) {
    c->text = realloc(c->text, c->text_len + l + 2);
    if (c->text_len) c->text[c->text_len++] = ' ';
    memcpy(c->text + c->text_len, u->text, l + 1);
    c->text_len += l;
  }
}

static char* transcribe_at2(const float* pcm, size_t n, const cJSON* opts, const char* default_format, const char** ctype, outcome* oc) {
  const char* fmt = opt_str(opts, "response_format");
  if (!fmt || !*fmt) fmt = default_format;
  if (strcmp(fmt, "json") && strcmp(fmt, "text") && strcmp(fmt, "verbose_json")) {
    fail(oc, 400, "invalid_request_error", "response_format (Arc Transcriber v2): json | text | verbose_json");
    return NULL;
  }
  const char* lang = opt_str(opts, "language");
  if (lang && *lang && strncasecmp(lang, "en", 2)) {
    fail(oc, 400, "invalid_request_error", "Arc Transcriber v2 transcribes English only (language=en; Hindi is a translation: hindi=final)");
    return NULL;
  }
  const char* la = at2_lookahead(opt_str(opts, "lookahead"));
  if (!la) { fail(oc, 400, "invalid_request_error", "lookahead: 70,6 | 70,1"); return NULL; }
  names_t nl;
  char err[512];
  focus_opt fo = {0, 0, 0};
  if (focus_parse(opts, &fo, err, sizeof err)) {
    fail(oc, 400, "invalid_request_error", err);
    return NULL;
  }
  if (names_parse(cJSON_GetObjectItemCaseSensitive(opts, "names"), &nl, err, sizeof err)) {
    fail(oc, 400, "invalid_request_error", err);
    return NULL;
  }
  /* speaker focus: the whole clip through the offline gate (ignore: the ASR hears the gated copy) */
  arc_focus* focus = NULL;
  float* gated = NULL;
  if (fo.on) {
    focus = focus_new(&fo);
    gated = !fo.retain ? malloc(sizeof(float) * (n ? n : 1)) : NULL;
    if (gated) memcpy(gated, pcm, sizeof(float) * n);
    if (!focus || (!fo.retain && !gated) || arc_focus_offline(focus, gated ? gated : (float*)pcm, n, !fo.retain)) {
      arc_focus_free(focus);
      free(gated);
      names_free(&nl);
      fail(oc, 500, "server_error", "speaker focus failed");
      return NULL;
    }
    if (gated) pcm = gated;
  }
  int wi = acquire_engine(S.queue_timeout_s);
  if (wi < 0) {
    names_free(&nl);
    arc_focus_free(focus);
    free(gated);
    fail(oc, 503, "server_busy", "all transcription workers are busy; retry");
    return NULL;
  }
  arc_at2* m = S.m[wi];
  arc_at2_set_calibration(m, opt_bool(opts, "calibrated", S.at2_calibrated));
  at2_collect c = {cJSON_CreateArray(), cJSON_CreateArray(), cJSON_CreateArray(), cJSON_CreateArray(), NULL, 0, fo.retain ? focus : NULL};
  arc_at2_stream_config sc = {.lookahead = la,
                              .endpoint_ms = opt_int(opts, "endpoint_ms", 0),
                              .hindi = S.hindi_loaded ? at2_hindi_mode(opt_str(opts, "hindi"), ARC_AT2_HINDI_FINAL) : ARC_AT2_HINDI_OFF,
                              .no_names = !opt_bool(opts, "link_names", 1),
                              .no_events = !opt_bool(opts, "events", 1),
                              .on_output = at2_collect_out,
                              .user = &c};
  if (sc.hindi == ARC_AT2_HINDI_LIVE) sc.hindi = ARC_AT2_HINDI_FINAL;
  double t0 = http_now_ms();
  int rc = nl.n ? arc_at2_set_names(m, nl.e, nl.n) : 0;
  arc_at2_stream* st = rc ? NULL : arc_at2_stream_open(m, &sc);
  if (st) {
    for (size_t off = 0; off < n && !rc; off += 16000) rc = arc_at2_stream_push(st, pcm + off, n - off < 16000 ? n - off : 16000);
    if (!rc) rc = arc_at2_stream_finish(st);
  } else rc = -1;
  if (rc) snprintf(err, sizeof err, "transcription failed: %s", arc_last_error());
  arc_at2_stream_close(st);
  release_engine(wi);
  names_free(&nl);
  double wall = http_now_ms() - t0;
  char* body = NULL;
  if (rc) {
    fail(oc, 500, "server_error", err);
  } else {
    double audio_s = (double)n / ARC_SAMPLE_RATE;
    *ctype = "application/json";
    if (!strcmp(fmt, "text")) {
      body = malloc(c.text_len + 2);
      sprintf(body, "%s\n", c.text ? c.text : "");
      *ctype = "text/plain; charset=utf-8";
    } else {
      cJSON* out = cJSON_CreateObject();
      if (!strcmp(fmt, "verbose_json")) {
        cJSON_AddStringToObject(out, "task", "transcribe");
        cJSON_AddStringToObject(out, "language", "english");
        add_num(out, "duration", audio_s, 3);
      }
      cJSON_AddStringToObject(out, "text", c.text ? c.text : "");
      if (!strcmp(fmt, "verbose_json")) {
        cJSON_AddItemToObject(out, "segments", c.segs), c.segs = NULL;
        cJSON_AddItemToObject(out, "words", c.allw), c.allw = NULL;
        cJSON_AddItemToObject(out, "names", c.names), c.names = NULL;
        cJSON_AddItemToObject(out, "events", c.events), c.events = NULL;
        cJSON_AddStringToObject(out, "lookahead", la);
        if (fo.on) focus_json(out, &fo);
        add_num(out, "wall_ms", wall, 1);
      }
      cJSON_AddStringToObject(out, "model", S.model_id);
      cJSON* us = cJSON_AddObjectToObject(out, "usage");
      cJSON_AddStringToObject(us, "type", "duration");
      cJSON_AddNumberToObject(us, "seconds", ceil(audio_s));
      body = cJSON_PrintUnformatted(out);
      cJSON_Delete(out);
    }
    oc->status = 200;
  }
  cJSON_Delete(c.segs);
  cJSON_Delete(c.allw);
  cJSON_Delete(c.names);
  cJSON_Delete(c.events);
  free(c.text);
  arc_focus_free(focus);
  free(gated);
  return body;
}

/* Transcribe one clip with the request's options; returns the response body (malloc'd) and its content type. */
static char* transcribe(const float* pcm, size_t n, const cJSON* opts, const char* default_format, const char** ctype, outcome* oc) {
  if (S.kind == ARC_MODEL_AT2) return transcribe_at2(pcm, n, opts, default_format, ctype, oc);
  const char* fmt = opt_str(opts, "response_format");
  if (!fmt || !*fmt) fmt = default_format;
  if (strcmp(fmt, "json") && strcmp(fmt, "text") && strcmp(fmt, "verbose_json") && strcmp(fmt, "srt") && strcmp(fmt, "vtt") &&
      strcmp(fmt, "arc_json")) {
    fail(oc, 400, "invalid_request_error", "response_format: json | text | verbose_json | srt | vtt | arc_json");
    return NULL;
  }
  const char* lang = opt_str(opts, "language");
  if (lang && *lang && strncasecmp(lang, "en", 2)) {
    fail(oc, 400, "invalid_request_error", "Arc Mini transcribes English only (language=en)");
    return NULL;
  }
  const char* domain = opt_str(opts, "domain");
  if (!domain || !*domain) domain = S.domain;
  names_t nl;
  char err[512];
  if (names_parse(cJSON_GetObjectItemCaseSensitive(opts, "names"), &nl, err, sizeof err)) {
    fail(oc, 400, "invalid_request_error", err);
    return NULL;
  }
  const char** terms;
  cJSON* terms_keep;
  int n_terms = str_list(cJSON_GetObjectItemCaseSensitive(opts, "terms"), &terms, &terms_keep);
  const char* prompt = opt_str(opts, "prompt");
  const char* topic = opt_str(opts, "topic");
  int trunk = opt_bool(opts, "trunk", 1);
  const char* diar = opt_str(opts, "diarization");
  if (diar && *diar && strcmp(diar, "auto") && strcmp(diar, "slots") && strcmp(diar, "fused") && strcmp(diar, "voice")) {
    names_free(&nl);
    free(terms);
    cJSON_Delete(terms_keep);
    fail(oc, 400, "invalid_request_error", "diarization: auto | slots | fused | voice");
    return NULL;
  }
  arc_options o = {.domain = domain,
                   .one_utterance = opt_bool(opts, "one_utterance", 0),
                   .beams = opt_int(opts, "beams", 0),
                   .trunk = trunk,
                   .events = opt_bool(opts, "events", trunk),
                   .bias_names = nl.n > 0 || n_terms > 0,
                   .words = opt_bool(opts, "words", 1),
                   .names = opt_bool(opts, "link_names", trunk),
                   .numbers = opt_bool(opts, "numbers", trunk)};
  if (o.beams < 0 || o.beams > 16) o.beams = 0;
  float lmw = 0;
  int has_lmw = opt_lm_weight(opts, &lmw, err, sizeof err);
  if (has_lmw < 0) {
    names_free(&nl);
    free(terms);
    cJSON_Delete(terms_keep);
    fail(oc, 400, "invalid_request_error", err);
    return NULL;
  }
  int wi = acquire_engine(S.queue_timeout_s);
  if (wi < 0) {
    names_free(&nl);
    free(terms);
    cJSON_Delete(terms_keep);
    fail(oc, 503, "server_busy", "all transcription workers are busy; retry");
    return NULL;
  }
  arc_engine* e = S.e[wi];
  int rc = arc_set_diarization(e, diar && *diar ? diar : NULL);   /* per request (the engine is shared) */
  if (!rc && has_lmw) rc = arc_set_lm_weight(e, lmw);
  if (!rc && nl.n) rc = arc_set_names(e, nl.e, nl.n);
  if (!rc && (prompt || topic || n_terms)) rc = arc_set_context(e, NULL, NULL, 0, terms, n_terms, topic, prompt, 0);
  if (!rc && n_terms && !nl.n) rc = arc_set_bias(e, terms, n_terms);
  arc_result* r = rc ? NULL : arc_transcribe(e, pcm, n, &o);
  if (!r) snprintf(err, sizeof err, "transcription failed: %s", arc_last_error());
  release_engine(wi);
  names_free(&nl);
  free(terms);
  cJSON_Delete(terms_keep);
  if (!r) { fail(oc, rc ? 400 : 500, rc ? "invalid_request_error" : "server_error", err); return NULL; }

  char* body = NULL;
  *ctype = "application/json";
  double audio_s = (double)n / ARC_SAMPLE_RATE;
  if (!strcmp(fmt, "text")) {
    char* t = full_text(r);
    body = malloc(strlen(t) + 2);
    sprintf(body, "%s\n", t);
    free(t);
    *ctype = "text/plain; charset=utf-8";
  } else if (!strcmp(fmt, "srt") || !strcmp(fmt, "vtt")) {
    body = subtitles(r, !strcmp(fmt, "vtt"));
    *ctype = !strcmp(fmt, "vtt") ? "text/vtt; charset=utf-8" : "application/x-subrip; charset=utf-8";
  } else {
    cJSON* out;
    if (!strcmp(fmt, "arc_json")) out = arc_json_record(r, domain);
    else {
      out = cJSON_CreateObject();
      char* t = full_text(r);
      if (!strcmp(fmt, "verbose_json")) {
        cJSON_AddStringToObject(out, "task", "transcribe");
        cJSON_AddStringToObject(out, "language", "english");
        add_num(out, "duration", audio_s, 3);
      }
      cJSON_AddStringToObject(out, "text", t);
      free(t);
      if (!strcmp(fmt, "verbose_json")) {
        cJSON* segs = cJSON_AddArrayToObject(out, "segments");
        cJSON* allw = cJSON_AddArrayToObject(out, "words");
        int has_spk = arc_speakers(r, NULL) >= 0;
        for (int i = 0; i < r->n_utts; ++i) {
          cJSON* seg = utt_json(&r->utts[i], i);
          if (has_spk) add_str_or_null(seg, "speaker", arc_utt_speaker(r, i));
          cJSON_AddItemToArray(segs, seg);
          for (int k = 0; k < r->utts[i].n_words; ++k) {
            const arc_word* w = &r->utts[i].words[k];
            cJSON* x = cJSON_CreateObject();
            cJSON_AddStringToObject(x, "word", w->text);
            add_num(x, "start", w->start, 3);
            add_num(x, "end", w->end, 3);
            if (w->tag) cJSON_AddStringToObject(x, "tag", w->tag);
            cJSON_AddNumberToObject(x, "segment", i);
            cJSON_AddItemToArray(allw, x);
          }
        }
        cJSON_AddItemToObject(out, "names", names_json(r));
        cJSON_AddItemToObject(out, "numbers", numbers_json(r));
        cJSON_AddItemToObject(out, "events", events_json(r->events, r->n_events));
        add_result_speakers(out, r);
      }
    }
#ifdef ARC_SERVE_TAGGER
    if (S.tagger && opt_bool(opts, "tags", 1) && strcmp(fmt, "json")) {
      char* wj = result_words_for_tagger(r);
      if (wj) {
        cJSON* to = tagger_opts(opts);
        int st = 0;
        cJSON* tg = tagsrv_tag_words(wj, to, &st);
        cJSON_Delete(to);
        free(wj);
        cJSON_AddItemToObject(out, "arc_tags", tg);
      }
    }
#endif
    cJSON_AddStringToObject(out, "model", S.model_id);
    cJSON* us = cJSON_AddObjectToObject(out, "usage");
    cJSON_AddStringToObject(us, "type", "duration");
    cJSON_AddNumberToObject(us, "seconds", ceil(audio_s));
    if (strcmp(fmt, "json")) add_num(out, "wall_ms", r->wall_ms, 1);
    body = cJSON_PrintUnformatted(out);
    cJSON_Delete(out);
  }
  arc_result_free(r);
  oc->status = 200;
  return body;
}

/* ------------------------------------------------------------------ HTTP handlers */
static void respond_outcome(http_req* r, outcome* oc, char* body, const char* ctype) {
  if (body) http_respond(r, 200, ctype, body, strlen(body));
  else http_respond_error(r, oc->status ? oc->status : 500, oc->err_type, "%s", oc->err);
  free(body);
}

/* a JSON request carrying audio: {"audio": "<base64 or data: URI>", ...options} */
static char* transcribe_json_item(const cJSON* item, const char* default_format, const char** ctype, outcome* oc) {
  const char* a = opt_str(item, "audio");
  if (!a) a = opt_str(item, "file");
  if (!a) { fail(oc, 400, "invalid_request_error", "missing audio (base64)"); return NULL; }
  const char* actype = opt_str(item, "content_type");
  if (!strncmp(a, "data:", 5)) {
    const char* comma = strchr(a, ',');
    if (!comma) { fail(oc, 400, "invalid_request_error", "bad data: URI"); return NULL; }
    a = comma + 1;
  } else if (!strncmp(a, "http://", 7) || !strncmp(a, "https://", 8) || !strncmp(a, "s3://", 5)) {
    fail(oc, 400, "invalid_request_error", "audio URLs are not fetched (the server makes no network calls): send the bytes");
    return NULL;
  }
  size_t bl = 0;
  unsigned char* bytes = b64_decode(a, strlen(a), &bl);
  if (!bytes) { fail(oc, 400, "invalid_request_error", "audio is not valid base64"); return NULL; }
  size_t ns = 0;
  float* pcm = decode_audio(bytes, bl, actype, item, &ns, oc);
  free(bytes);
  if (!pcm) return NULL;
  char* body = transcribe(pcm, ns, item, default_format, ctype, oc);
  free(pcm);
  return body;
}

static void handle_transcriptions(http_req* r, const char* default_format) {
  cJSON* opts = cJSON_CreateObject();
  outcome oc = {0};
  const char* ctype = NULL;
  char* body = NULL;
  if (http_ctype_is(r, "multipart/form-data")) {
    http_part parts[64];
    int np = http_multipart(r, parts, 64);
    if (np < 0) {
      cJSON_Delete(opts);
      http_respond_error(r, 400, "invalid_request_error", "malformed multipart body");
      return;
    }
    const http_part* file = http_part_get(parts, np, "file");
    if (!file) file = http_part_get(parts, np, "audio");
    cJSON* namearr = NULL;
    for (int i = 0; i < np; ++i) {
      if (!parts[i].name || &parts[i] == file) continue;
      char* v = http_part_str(parts, np, parts[i].name);
      if (!strcmp(parts[i].name, "names[]") || !strcmp(parts[i].name, "terms[]")) {   /* repeated fields */
        char key[16];
        snprintf(key, sizeof key, "%.*s", (int)strlen(parts[i].name) - 2, parts[i].name);
        if (!strcmp(key, "names")) {
          if (!namearr) namearr = cJSON_AddArrayToObject(opts, "names");
          char* vi = malloc(parts[i].len + 1);
          memcpy(vi, parts[i].data, parts[i].len);
          vi[parts[i].len] = 0;
          cJSON_AddItemToArray(namearr, cJSON_CreateString(vi));
          free(vi);
        } else opt_set_str(opts, key, v);
      } else {
        char* vi = malloc(parts[i].len + 1);
        memcpy(vi, parts[i].data, parts[i].len);
        vi[parts[i].len] = 0;
        opt_set_str(opts, parts[i].name, vi);
        free(vi);
      }
      free(v);
    }
    add_query_opts(r, opts);
    add_custom_attributes(r, opts);
    if (!file) {
      cJSON_Delete(opts);
      http_respond_error(r, 400, "invalid_request_error", "missing the 'file' part");
      return;
    }
    size_t ns = 0;
    float* pcm = decode_audio((const unsigned char*)file->data, file->len, file->content_type, opts, &ns, &oc);
    if (pcm) body = transcribe(pcm, ns, opts, default_format, &ctype, &oc);
    free(pcm);
  } else if (http_ctype_is(r, "application/json")) {
    cJSON* j = cJSON_ParseWithLength(r->body, r->body_len);
    if (!cJSON_IsObject(j)) {
      cJSON_Delete(j);
      cJSON_Delete(opts);
      http_respond_error(r, 400, "invalid_request_error", "invalid JSON body");
      return;
    }
    add_query_opts(r, j);
    add_custom_attributes(r, j);
    body = transcribe_json_item(j, default_format, &ctype, &oc);
    cJSON_Delete(j);
  } else {   /* raw audio bytes */
    add_query_opts(r, opts);
    add_custom_attributes(r, opts);
    size_t ns = 0;
    float* pcm = decode_audio((const unsigned char*)r->body, r->body_len, http_header(r, "Content-Type"), opts, &ns, &oc);
    if (pcm) body = transcribe(pcm, ns, opts, default_format, &ctype, &oc);
    free(pcm);
  }
  cJSON_Delete(opts);
  respond_outcome(r, &oc, body, ctype);
}

#ifdef ARC_SERVE_TAGGER
static int is_tagger_request(const cJSON* j) {
  return cJSON_GetObjectItemCaseSensitive(j, "text") || cJSON_GetObjectItemCaseSensitive(j, "words") ||
         cJSON_GetObjectItemCaseSensitive(j, "segments");
}
#endif

/* one JSON request object for /invocations: audio -> transcription, text / words / segments -> tags */
static cJSON* invoke_item(const cJSON* item, int* status) {
  outcome oc = {0};
  if (cJSON_IsObject(item) && (opt_str(item, "audio") || opt_str(item, "file"))) {
    const char* ct = NULL;
    char* body = transcribe_json_item(item, "verbose_json", &ct, &oc);
    *status = oc.status;
    if (body) {
      cJSON* o = cJSON_Parse(body);
      if (!o) { o = cJSON_CreateObject(); cJSON_AddStringToObject(o, "text", body); }
      free(body);
      return o;
    }
  }
#ifdef ARC_SERVE_TAGGER
  else if (cJSON_IsObject(item) && is_tagger_request(item)) return tagsrv_process(item, status);
  else if (cJSON_IsString(item)) {
    cJSON* t = cJSON_CreateObject();
    cJSON_AddStringToObject(t, "text", item->valuestring);
    cJSON* o = tagsrv_process(t, status);
    cJSON_Delete(t);
    return o;
  }
#endif
  else fail(&oc, 400, "invalid_request_error",
#ifdef ARC_SERVE_TAGGER
            "each request is {\"audio\": base64, ...} (transcribe) or {\"text\" | \"words\" | \"segments\": ...} (tags)"
#else
            "each request is {\"audio\": base64, ...options}; this image transcribes (no tagger linked)"
#endif
    );
  *status = oc.status;
  cJSON* o = cJSON_CreateObject();
  cJSON* e = cJSON_AddObjectToObject(o, "error");
  cJSON_AddStringToObject(e, "message", oc.err);
  cJSON_AddNumberToObject(e, "code", oc.status);
  return o;
}

static void respond_obj(http_req* r, int status, cJSON* o) {
  char* s = cJSON_PrintUnformatted(o);
  http_respond_json(r, status, s);
  free(s);
  cJSON_Delete(o);
}

static void handle_invocations(http_req* r) {
  if (http_ctype_is(r, "application/jsonlines") || http_ctype_is(r, "application/jsonl") || http_ctype_is(r, "application/x-jsonlines")) {
    size_t cap = 4096, len = 0;
    char* out = malloc(cap);
    char* save = NULL;
    for (char* line = strtok_r(r->body, "\n", &save); line; line = strtok_r(NULL, "\n", &save)) {
      while (*line == ' ' || *line == '\r') ++line;
      if (!*line) continue;
      cJSON* j = cJSON_Parse(line);
      int st = 0;
      cJSON* res = j ? invoke_item(j, &st) : NULL;
      if (!res) {
        res = cJSON_CreateObject();
        cJSON_AddStringToObject(cJSON_AddObjectToObject(res, "error"), "message", "invalid JSON line");
      }
      cJSON_Delete(j);
      char* s = cJSON_PrintUnformatted(res);
      cJSON_Delete(res);
      size_t sl = strlen(s);
      while (len + sl + 2 > cap) cap *= 2;
      out = realloc(out, cap);
      memcpy(out + len, s, sl);
      len += sl;
      out[len++] = '\n';
      free(s);
    }
    http_respond(r, 200, "application/jsonlines", out, len);
    free(out);
    return;
  }
  if (http_ctype_is(r, "application/json")) {
    cJSON* j = cJSON_ParseWithLength(r->body, r->body_len);
    if (!j) { http_respond_error(r, 400, "invalid_request_error", "invalid JSON body"); return; }
    add_custom_attributes(r, j);
    const cJSON* batch = cJSON_IsArray(j) ? j : cJSON_GetObjectItemCaseSensitive(j, "instances");
    if (!batch) batch = cJSON_GetObjectItemCaseSensitive(j, "inputs");
    if (cJSON_IsArray(batch)) {
      cJSON* out = cJSON_CreateObject();
      cJSON_AddStringToObject(out, "model", S.model_id);
      cJSON* arr = cJSON_AddArrayToObject(out, "results");
      const cJSON* it;
      cJSON_ArrayForEach(it, batch) {
        int st = 0;
        cJSON_AddItemToArray(arr, invoke_item(it, &st));
      }
      cJSON_Delete(j);
      respond_obj(r, 200, out);
      return;
    }
    int st = 0;
    cJSON* res = invoke_item(j, &st);
    cJSON_Delete(j);
    respond_obj(r, st ? st : 500, res);
    return;
  }
#ifdef ARC_SERVE_TAGGER
  if (http_ctype_is(r, "text/plain")) {
    cJSON* t = cJSON_CreateObject();
    cJSON_AddStringToObject(t, "text", r->body);
    int st = 0;
    cJSON* res = tagsrv_process(t, &st);
    cJSON_Delete(t);
    respond_obj(r, st, res);
    return;
  }
#endif
  const char* accept = http_header(r, "Accept");
  handle_transcriptions(r, accept && !strncasecmp(accept, "text/plain", 10) ? "text" : "verbose_json");
}

#ifdef ARC_SERVE_TAGGER
static void handle_tags(http_req* r) {
  cJSON* req = NULL;
  if (http_ctype_is(r, "application/json")) req = cJSON_ParseWithLength(r->body, r->body_len);
  else if (http_ctype_is(r, "text/plain") || !http_header(r, "Content-Type")) {
    req = cJSON_CreateObject();
    cJSON_AddStringToObject(req, "text", r->body);
  } else { http_respond_error(r, 415, "invalid_request_error", "send application/json or text/plain"); return; }
  if (!req) { http_respond_error(r, 400, "invalid_request_error", "invalid JSON body"); return; }
  if (cJSON_IsArray(req)) {
    cJSON* w = cJSON_CreateObject();
    cJSON_AddItemToObject(w, "inputs", req);
    req = w;
  }
  int st = 0;
  cJSON* out = tagsrv_process(req, &st);
  cJSON_Delete(req);
  respond_obj(r, st, out);
}
#endif

static void handle_models(http_req* r, const char* only) {
  cJSON* list = cJSON_CreateArray();
  cJSON* m = cJSON_CreateObject();
  cJSON_AddStringToObject(m, "id", S.model_id);
  cJSON_AddStringToObject(m, "object", "model");
  cJSON_AddNumberToObject(m, "created", (double)S.started);
  cJSON_AddStringToObject(m, "owned_by", "whissle");
  cJSON* caps = cJSON_AddArrayToObject(m, "capabilities");
  cJSON_AddItemToArray(caps, cJSON_CreateString("transcriptions"));
  cJSON_AddItemToArray(caps, cJSON_CreateString("realtime"));
  cJSON_AddStringToObject(m, "libarc", arc_version());
  cJSON_AddStringToObject(m, "backbone", "mini");
  cJSON_AddStringToObject(m, "server_version", ARC_DEPLOY_VERSION);
  cJSON_AddNumberToObject(m, "workers", S.workers);
  cJSON_AddNumberToObject(m, "threads_per_worker", S.threads);
  cJSON_AddItemToArray(list, m);
#ifdef ARC_SERVE_TAGGER
  if (S.tagger) {
    cJSON* t = cJSON_CreateObject();
    cJSON_AddStringToObject(t, "id", tagsrv_model_id());
    cJSON_AddStringToObject(t, "object", "model");
    cJSON_AddNumberToObject(t, "created", (double)S.started);
    cJSON_AddStringToObject(t, "owned_by", "whissle");
    cJSON* tc = cJSON_AddArrayToObject(t, "capabilities");
    cJSON_AddItemToArray(tc, cJSON_CreateString("tags"));
    cJSON_AddStringToObject(t, "arctag", arctag_version());
    cJSON_AddItemToArray(list, t);
  }
#endif
  if (only) {
    cJSON* it;
    cJSON_ArrayForEach(it, list) if (!strcmp(opt_str(it, "id"), only)) {
      cJSON* c = cJSON_Duplicate(it, 1);
      cJSON_Delete(list);
      respond_obj(r, 200, c);
      return;
    }
    cJSON_Delete(list);
    http_respond_error(r, 404, "invalid_request_error", "model '%s' not found", only);
    return;
  }
  cJSON* o = cJSON_CreateObject();
  cJSON_AddStringToObject(o, "object", "list");
  cJSON_AddItemToObject(o, "data", list);
  respond_obj(r, 200, o);
}

/* ------------------------------------------------------------------ WS /v1/realtime */
typedef struct {
  int fd;
  int frames;
  arc_stream* st;   /* set once open (callbacks come from push / finish calls) */
#ifdef ARC_SERVE_TAGGER
  tagsrv_stream* tag;
#endif
} rt_ctx;

static void ws_obj(int fd, cJSON* o) {
  char* s = cJSON_PrintUnformatted(o);
  ws_send_text(fd, s);
  free(s);
  cJSON_Delete(o);
}

static void ws_err(int fd, const char* msg) {
  cJSON* o = cJSON_CreateObject();
  cJSON_AddStringToObject(o, "type", "error");
  cJSON_AddStringToObject(o, "message", msg);
  ws_obj(fd, o);
}

static void on_stream(const arc_stream_out* out, void* user) {
  rt_ctx* c = user;
  cJSON* o = cJSON_CreateObject();
  switch (out->kind) {
    case ARC_OUT_PARTIAL:
      cJSON_AddStringToObject(o, "type", "transcript.partial");
      cJSON_AddNumberToObject(o, "utterance", out->id);
      cJSON_AddStringToObject(o, "text", out->utt && out->utt->text ? out->utt->text : "");
      if (out->utt) { add_num(o, "start", out->utt->start, 3); add_num(o, "end", out->utt->end, 3); }
      break;
    case ARC_OUT_ENDPOINT:
      cJSON_AddStringToObject(o, "type", "transcript.endpoint");
      cJSON_AddNumberToObject(o, "utterance", out->id);
      if (out->utt) { add_num(o, "start", out->utt->start, 3); add_num(o, "end", out->utt->end, 3); }
      break;
    case ARC_OUT_FINAL:
    case ARC_OUT_TAGS: {
      cJSON_AddStringToObject(o, "type", out->kind == ARC_OUT_FINAL ? "transcript.final" : "transcript.tags");
      cJSON_AddNumberToObject(o, "utterance", out->id);
      cJSON_AddBoolToObject(o, "tags_final", out->kind == ARC_OUT_TAGS || out->tags_final);
      if (out->utt) {
        cJSON* u = utt_json(out->utt, -1);
        cJSON* it = u->child;
        while (it) {   /* flatten the utterance into the message */
          cJSON* next = it->next;
          cJSON_AddItemToObject(o, it->string, cJSON_DetachItemViaPointer(u, it));
          it = next;
        }
        cJSON_Delete(u);
        /* the diarization turn so far it overlaps most (the turn still open included) */
        if (c->st && arc_stream_diarization(c->st, NULL) >= 0)
          add_str_or_null(o, "speaker", arc_stream_speaker(c->st, out->utt->start, out->utt->end));
      }
#ifdef ARC_SERVE_TAGGER
      if (out->kind == ARC_OUT_FINAL && c->tag && out->utt && out->utt->text && *out->utt->text) {
        cJSON* p = cJSON_CreateObject();
        cJSON* ws = cJSON_AddArrayToObject(p, "words");
        if (out->utt->n_words) {
          for (int k = 0; k < out->utt->n_words; ++k) {
            cJSON* w = cJSON_CreateObject();
            cJSON_AddStringToObject(w, "w", out->utt->words[k].text);
            add_num(w, "t0", out->utt->words[k].start, 3);
            add_num(w, "t1", out->utt->words[k].end, 3);
            cJSON_AddItemToArray(ws, w);
          }
        } else {
          char* cpy = strdup(out->utt->text);
          char* save = NULL;
          for (char* t = strtok_r(cpy, " ", &save); t; t = strtok_r(NULL, " ", &save)) cJSON_AddItemToArray(ws, cJSON_CreateString(t));
          free(cpy);
        }
        cJSON_AddBoolToObject(p, "endpoint", 1);
        char* js = cJSON_PrintUnformatted(p);
        cJSON_Delete(p);
        cJSON_AddItemToObject(o, "arc_tags", tagsrv_stream_push(c->tag, js));
        free(js);
      }
#endif
      break;
    }
    case ARC_OUT_EVENT:
      cJSON_AddStringToObject(o, "type", "event");
      if (out->event) {
        cJSON_AddStringToObject(o, "label", out->event->label);
        add_num(o, "start", out->event->start, 2);
        add_num(o, "end", out->event->end, 2);
        add_num(o, "p", out->event->p, 4);
      }
      break;
    case ARC_OUT_FRAME:
      if (!c->frames || !out->frame) { cJSON_Delete(o); return; }
      cJSON_AddStringToObject(o, "type", "frame");
      add_num(o, "t", out->frame->t, 2);
      add_num(o, "speech", out->frame->speech, 4);
      cJSON_AddBoolToObject(o, "in_utterance", out->frame->in_utterance);
      add_p_or_null(o, "device_directed", out->frame->device_directed);
      add_p_or_null(o, "command_complete", out->frame->command_complete);
      break;
  }
  add_num(o, "audio_s", out->audio_s, 3);
  ws_obj(c->fd, o);
}

static int push_pcm16(arc_stream* st, const unsigned char* d, size_t n) {
  size_t ns = n / 2;
  if (!ns) return 0;
  float* x = malloc(sizeof(float) * ns);
  for (size_t i = 0; i < ns; ++i) x[i] = (int16_t)(d[2 * i] | d[2 * i + 1] << 8) / 32768.0f;
  int rc = arc_stream_push(st, x, ns);
  free(x);
  return rc;
}

static int apply_session(arc_engine* e, const cJSON* ses, char* err, size_t el) {
  names_t nl;
  if (names_parse(cJSON_GetObjectItemCaseSensitive(ses, "names"), &nl, err, el)) return -1;
  int rc = 0;
  if (cJSON_GetObjectItemCaseSensitive(ses, "names")) rc = arc_set_names(e, nl.e, nl.n);
  names_free(&nl);
  const char** terms;
  cJSON* keep;
  int nt = str_list(cJSON_GetObjectItemCaseSensitive(ses, "terms"), &terms, &keep);
  const char *prompt = opt_str(ses, "prompt"), *topic = opt_str(ses, "topic");
  if (!rc && (prompt || topic || nt)) rc = arc_set_context(e, NULL, NULL, 0, terms, nt, topic, prompt, opt_bool(ses, "auto_prev", 0));
  free(terms);
  cJSON_Delete(keep);
  if (rc) snprintf(err, el, "%s", arc_last_error());
  return rc;
}

static void handle_realtime(http_req* r) {
  cJSON* q = cJSON_CreateObject();
  add_query_opts(r, q);
  int rate = opt_int(q, "sample_rate", 16000);
  if (rate != ARC_SAMPLE_RATE) {
    cJSON_Delete(q);
    http_respond_error(r, 400, "invalid_request_error", "realtime audio is 16 kHz mono PCM16 (sample_rate=16000)");
    return;
  }
  int wi = acquire_engine(atoi(env_or("ARC_STREAM_WAIT_S", "5")));
  if (wi < 0) {
    cJSON_Delete(q);
    http_respond_error(r, 503, "server_busy", "all workers are busy; retry");
    return;
  }
  arc_engine* e = S.e[wi];
  const char* domain = opt_str(q, "domain");
  char domain_buf[64];
  snprintf(domain_buf, sizeof domain_buf, "%s", domain && *domain ? domain : S.domain);
  rt_ctx ctx = {.fd = r->fd, .frames = opt_bool(q, "frames", 0)};
  arc_stream_config sc = {.mode = ARC_STREAM_FULL,
                          .domain = domain_buf,
                          .on_output = on_stream,
                          .user = &ctx,
                          .frames = ctx.frames,
                          .events = opt_bool(q, "events", 1),
                          .partial_ms = opt_int(q, "partials", 0),
                          .beams = opt_int(q, "beams", 0),
                          .bias_names = 1,
                          .delay_ms = opt_int(q, "delay_ms", 0)};
  char err[512] = "";
  float lmw = 0;
  int has_lmw = opt_lm_weight(q, &lmw, err, sizeof err);
  if (has_lmw < 0 || (has_lmw && arc_set_lm_weight(e, lmw))) {
    if (has_lmw > 0) snprintf(err, sizeof err, "%s", arc_last_error());
    release_engine(wi);
    cJSON_Delete(q);
    http_respond_error(r, 400, "invalid_request_error", "%s", err);
    return;
  }
  const char* diar = opt_str(q, "diarization");
  if (arc_set_diarization(e, diar && *diar ? diar : NULL)) {
    snprintf(err, sizeof err, "%s", arc_last_error());
    release_engine(wi);
    cJSON_Delete(q);
    http_respond_error(r, 400, "invalid_request_error", "%s", err);
    return;
  }
  if (cJSON_GetObjectItemCaseSensitive(q, "names") && apply_session(e, q, err, sizeof err)) {
    release_engine(wi);
    cJSON_Delete(q);
    http_respond_error(r, 400, "invalid_request_error", "%s", err);
    return;
  }
#ifdef ARC_SERVE_TAGGER
  if (S.tagger && opt_bool(q, "tags", 1)) {
    cJSON* to = tagger_opts(q);
    ctx.tag = tagsrv_stream_open(to, err, sizeof err);
    cJSON_Delete(to);
  }
#endif
  cJSON_Delete(q);
  arc_stream* st = arc_stream_open(e, &sc);
  if (!st) {
    snprintf(err, sizeof err, "%s", arc_last_error());
#ifdef ARC_SERVE_TAGGER
    tagsrv_stream_close(ctx.tag);
#endif
    release_engine(wi);
    http_respond_error(r, 500, "server_error", "stream: %s", err);
    return;
  }
  ctx.st = st;
  if (ws_accept(r)) goto done;
  {
    cJSON* o = cJSON_CreateObject();
    cJSON_AddStringToObject(o, "type", "session.created");
    cJSON_AddStringToObject(o, "model", S.model_id);
    cJSON_AddStringToObject(o, "domain", domain_buf);
    cJSON_AddNumberToObject(o, "sample_rate", ARC_SAMPLE_RATE);
    cJSON_AddStringToObject(o, "audio_format", "pcm16");
#ifdef ARC_SERVE_TAGGER
    cJSON_AddBoolToObject(o, "tags", ctx.tag != NULL);
#endif
    ws_obj(r->fd, o);
  }
  for (;;) {
    unsigned char* data;
    size_t len;
    int op = ws_recv(r->fd, &data, &len, (size_t)16 << 20);
    if (op < 0 || op == WS_CLOSE) break;
    if (op == WS_BINARY) {
      if (push_pcm16(st, data, len)) ws_err(r->fd, arc_last_error());
      free(data);
      continue;
    }
    cJSON* m = cJSON_Parse((const char*)data);
    free(data);
    if (!m) { ws_err(r->fd, "invalid JSON"); continue; }
    const char* t = opt_str(m, "type");
    if (!t) t = "";
    if (!strcmp(t, "input_audio_buffer.append")) {
      const char* a = opt_str(m, "audio");
      size_t bl = 0;
      unsigned char* b = a ? b64_decode(a, strlen(a), &bl) : NULL;
      if (!b) ws_err(r->fd, "audio: base64 PCM16 expected");
      else if (push_pcm16(st, b, bl)) ws_err(r->fd, arc_last_error());
      free(b);
    } else if (!strcmp(t, "input_audio_buffer.commit")) {
      if (arc_stream_end_turn(st)) ws_err(r->fd, arc_last_error());
    } else if (!strcmp(t, "session.update")) {
      const cJSON* ses = cJSON_GetObjectItemCaseSensitive(m, "session");
      if (apply_session(e, ses ? ses : m, err, sizeof err)) ws_err(r->fd, err);
      else {
        cJSON* o = cJSON_CreateObject();
        cJSON_AddStringToObject(o, "type", "session.updated");
        ws_obj(r->fd, o);
      }
    } else if (!strcmp(t, "input_audio_buffer.finish") || !strcmp(t, "session.close")) {
      arc_stream_finish(st);
      cJSON* o = cJSON_CreateObject();
      cJSON_AddStringToObject(o, "type", "session.closed");
      {   /* the whole stream's speakers and diarization (as a transcription of the same audio) */
        const arc_speaker* sp = NULL;
        const arc_speaker_turn* tu = NULL;
        int ns = arc_stream_speakers(st, &sp);   /* each call answers into a fresh buffer: copy before the next */
        if (ns >= 0) add_speakers(o, ns, sp);
        int nt = arc_stream_diarization(st, &tu);
        if (nt >= 0) add_turns(o, nt, tu);
      }
      ws_obj(r->fd, o);
      ws_close(r->fd, 1000, "done");
      cJSON_Delete(m);
      break;
    } else {
      ws_err(r->fd, "unknown type (input_audio_buffer.append | input_audio_buffer.commit | input_audio_buffer.finish | "
                    "session.update | session.close), or send binary PCM16 frames");
    }
    cJSON_Delete(m);
  }
done:
  arc_stream_close(st);
#ifdef ARC_SERVE_TAGGER
  tagsrv_stream_close(ctx.tag);
#endif
  release_engine(wi);
}

/* WS /v1/realtime on an Arc Transcriber v2 model: the same envelope as v1 (session.created, transcript.partial,
 * transcript.final, session.closed, error) with v2 fields, plus transcript.live (provisional tags and the live Hindi
 * line) and session.stats. Query: lookahead (70,6 | 70,1), hindi (final | live | off), hindi_every (s),
 * endpoint_ms, live_tags, names. */
typedef struct {
  int fd;
  arc_at2_stream* st;
  double last_stats;   /* audio_s of the last session.stats */
  double t_open;
  focus_opt fo;        /* speaker focus (session.update can change it) */
  arc_focus* focus;    /* created when focus is first switched on; the audio goes through it from then on */
  size_t pushed;       /* samples pushed into the stream */
  double focus_t0;     /* stream seconds at the focus' first frame */
} at2_rt;

static void at2_stats(at2_rt* c, cJSON* o) {
  double cs = 0, as = 0;
  arc_at2_stream_stats(c->st, &cs, &as);
  cJSON* x = cJSON_AddObjectToObject(o, "stats");
  add_num(x, "audio_s", as, 3);
  add_num(x, "compute_s", cs, 3);
  add_num(x, "rtf", as > 0 ? cs / as : 0, 3);
}

static cJSON* at2_words_plain(const arc_ext_word* w, int n) {
  cJSON* a = cJSON_CreateArray();
  for (int i = 0; i < n; ++i) {
    cJSON* x = cJSON_CreateObject();
    cJSON_AddStringToObject(x, "word", w[i].text);
    add_num(x, "start", w[i].start, 3);
    add_num(x, "end", w[i].end, 3);
    cJSON_AddItemToArray(a, x);
  }
  return a;
}

static void at2_on_stream(const arc_at2_stream_out* out, void* user) {
  at2_rt* c = user;
  cJSON* o = cJSON_CreateObject();
  if (out->kind == ARC_AT2_OUT_PARTIAL) {
    cJSON_AddStringToObject(o, "type", "transcript.partial");
    cJSON_AddNumberToObject(o, "utterance", out->id);
    cJSON_AddStringToObject(o, "text", out->text ? out->text : "");
    add_num(o, "start", out->start, 3);
    add_num(o, "end", out->end, 3);
    cJSON_AddItemToObject(o, "words", at2_words_plain(out->words, out->n_words));
  } else if (out->kind == ARC_AT2_OUT_TAGS) {
    /* tags as it happens: the tag layer on the open utterance's words and streamed frames so far */
    cJSON_AddStringToObject(o, "type", "transcript.partial_tags");
    cJSON_AddNumberToObject(o, "utterance", out->id);
    if (out->r && out->r->n_utts) {
      cJSON* u = at2_utt_json(out->r, 0, -1);
      cJSON_DeleteItemFromObjectCaseSensitive(u, "hindi");
      cJSON_DeleteItemFromObjectCaseSensitive(u, "events");
      /* stability: per word, and per span (every word of it stable) */
      cJSON* ws = cJSON_GetObjectItemCaseSensitive(u, "words");
      int nw = cJSON_GetArraySize(ws);
      for (int k = 0; k < nw; ++k)
        cJSON_AddBoolToObject(cJSON_GetArrayItem(ws, k), "stable", out->stable && k < out->n_words ? out->stable[k] : 0);
      cJSON* tg;
      cJSON_ArrayForEach(tg, cJSON_GetObjectItemCaseSensitive(u, "tags")) {
        int a = cJSON_GetObjectItemCaseSensitive(tg, "word_begin")->valueint, b = cJSON_GetObjectItemCaseSensitive(tg, "word_end")->valueint;
        int st = out->stable != NULL;
        for (int k = a; k < b && st; ++k) st = k < out->n_words && out->stable[k];
        cJSON_AddBoolToObject(tg, "stable", st);
      }
      cJSON* it = u->child;
      while (it) {
        cJSON* next = it->next;
        cJSON_AddItemToObject(o, it->string, cJSON_DetachItemViaPointer(u, it));
        it = next;
      }
      cJSON_Delete(u);
    }
    cJSON_AddBoolToObject(o, "heads_tentative", 1);
    add_num(o, "ms", out->ms, 1);
  } else if (out->kind == ARC_AT2_OUT_LIVE) {
    cJSON_AddStringToObject(o, "type", "transcript.live");
    cJSON_AddNumberToObject(o, "utterance", out->id);
    if (out->r && out->r->n_utts) {
      cJSON* u = utt_json(&out->r->utts[0], -1);
      cJSON_AddItemToObject(u, "names", names_json(out->r));
      cJSON* it = u->child;
      while (it) {
        cJSON* next = it->next;
        cJSON_AddItemToObject(o, it->string, cJSON_DetachItemViaPointer(u, it));
        it = next;
      }
      cJSON_Delete(u);
    } else {
      cJSON_AddStringToObject(o, "text", out->text ? out->text : "");
      cJSON_AddItemToObject(o, "words", at2_words_plain(out->words, out->n_words));
    }
    if (out->hindi) {
      cJSON* h = cJSON_AddObjectToObject(o, "hindi");
      cJSON_AddStringToObject(h, "text", out->hindi);
      cJSON_AddStringToObject(h, "stable", out->hindi_stable ? out->hindi_stable : "");
    }
    add_num(o, "ms", out->ms, 1);
  } else {
    cJSON_AddStringToObject(o, "type", "transcript.final");
    cJSON_AddNumberToObject(o, "utterance", out->id);
    if (out->r && out->r->n_utts) {
      cJSON* u = at2_utt_json(out->r, 0, -1);
      if (c->fo.on && c->fo.retain && c->focus) focus_mark_words(cJSON_GetObjectItemCaseSensitive(u, "words"), c->focus, c->focus_t0);
      cJSON* it = u->child;
      while (it) {
        cJSON* next = it->next;
        cJSON_AddItemToObject(o, it->string, cJSON_DetachItemViaPointer(u, it));
        it = next;
      }
      cJSON_Delete(u);
    }
    add_num(o, "ms", out->ms, 1);
  }
  add_num(o, "audio_s", out->audio_s, 3);
  if (out->kind == ARC_AT2_OUT_FINAL || out->kind == ARC_AT2_OUT_LIVE) at2_stats(c, o);
  ws_obj(c->fd, o);
}

static int at2_push_pcm16(at2_rt* c, const unsigned char* d, size_t n) {
  size_t ns = n / 2;
  if (!ns) return 0;
  float* x = malloc(sizeof(float) * ns);
  for (size_t i = 0; i < ns; ++i) x[i] = (int16_t)(d[2 * i] | d[2 * i + 1] << 8) / 32768.0f;
  int rc;
  if (c->focus) {   /* through the live gate: whole 10 ms frames out (the last partial frame waits) */
    float* y = malloc(sizeof(float) * (ns + 160));
    long w = arc_focus_push(c->focus, x, ns, y, c->fo.on && !c->fo.retain);
    rc = w < 0 ? -1 : w ? arc_at2_stream_push(c->st, y, (size_t)w) : 0;
    if (w > 0) c->pushed += (size_t)w;
    free(y);
  } else {
    rc = arc_at2_stream_push(c->st, x, ns);
    c->pushed += ns;
  }
  free(x);
  double cs = 0, as = 0;
  arc_at2_stream_stats(c->st, &cs, &as);
  if (as - c->last_stats >= 2.0) {   /* every 2 s of audio */
    c->last_stats = as;
    cJSON* o = cJSON_CreateObject();
    cJSON_AddStringToObject(o, "type", "session.stats");
    at2_stats(c, o);
    add_num(o, "wall_s", (http_now_ms() - c->t_open) / 1000.0, 3);
    ws_obj(c->fd, o);
  }
  return rc;
}

static int at2_apply_session(arc_at2* m, const cJSON* ses, char* err, size_t el, int* n_names) {
  const cJSON* v = cJSON_GetObjectItemCaseSensitive(ses, "names");
  if (!v) return 0;
  names_t nl;
  if (names_parse(v, &nl, err, el)) return -1;
  int rc = arc_at2_set_names(m, nl.e, nl.n);
  if (n_names) *n_names = nl.n;
  names_free(&nl);
  if (rc) snprintf(err, el, "names: %s", arc_last_error());
  return rc;
}

static void handle_realtime_at2(http_req* r) {
  cJSON* q = cJSON_CreateObject();
  add_query_opts(r, q);
  int rate = opt_int(q, "sample_rate", 16000);
  const char* la = at2_lookahead(opt_str(q, "lookahead"));
  if (rate != ARC_SAMPLE_RATE || !la) {
    cJSON_Delete(q);
    http_respond_error(r, 400, "invalid_request_error", !la ? "lookahead: 70,6 | 70,1" : "realtime audio is 16 kHz mono PCM16 (sample_rate=16000)");
    return;
  }
  int wi = acquire_engine(atoi(env_or("ARC_STREAM_WAIT_S", "5")));
  if (wi < 0) {
    cJSON_Delete(q);
    http_respond_error(r, 503, "server_busy", "all workers are busy; retry");
    return;
  }
  arc_at2* m = S.m[wi];
  char err[512] = "";
  int n_names = 0;
  arc_at2_set_calibration(m, opt_bool(q, "calibrated", S.at2_calibrated));
  if (at2_apply_session(m, q, err, sizeof err, &n_names)) {
    release_engine(wi);
    cJSON_Delete(q);
    http_respond_error(r, 400, "invalid_request_error", "%s", err);
    return;
  }
  at2_rt ctx = {.fd = r->fd, .t_open = http_now_ms()};
  if (focus_parse(q, &ctx.fo, err, sizeof err) || (ctx.fo.on && !(ctx.focus = focus_new(&ctx.fo)))) {
    release_engine(wi);
    cJSON_Delete(q);
    http_respond_error(r, 400, "invalid_request_error", "%s", err[0] ? err : "speaker focus failed");
    return;
  }
  const char* every = opt_str(q, "hindi_every");
  arc_at2_stream_config sc = {.lookahead = la,
                              .endpoint_ms = opt_int(q, "endpoint_ms", 0),
                              .hindi = S.hindi_loaded ? at2_hindi_mode(opt_str(q, "hindi"), ARC_AT2_HINDI_FINAL) : ARC_AT2_HINDI_OFF,
                              .hindi_beam = opt_int(q, "hindi_beam", 0),
                              .live_every_s = every ? (float)atof(every) : 1.0f,
                              .live_tags = opt_bool(q, "live_tags", 0),
                              .tags_every_ms = opt_int(q, "partial_tags_ms", 0),
                              .no_names = !opt_bool(q, "link_names", 1),
                              .no_events = !opt_bool(q, "events", 1),
                              .on_output = at2_on_stream,
                              .user = &ctx,
                              /* live display policy for partial_tags (0 = the model's calibration.json defaults) */
                              .raw_partial_tags = opt_bool(q, "partial_tags_raw", 0),
                              .hold_margin = opt_float(q, "hold_margin", 0),
                              .hold_updates = opt_int(q, "hold_updates", 0),
                              .commit_s = opt_float(q, "commit_s", 0),
                              .utt_min_words = opt_int(q, "utt_min_words", 0),
                              .utt_pause_s = opt_float(q, "utt_pause_s", 0),
                              .first_show = opt_int(q, "first_show", 0)};
  if (sc.live_every_s < 0.25f) sc.live_every_s = 0.25f;
  cJSON_Delete(q);
  double t_open = http_now_ms();
  arc_at2_stream* st = arc_at2_stream_open(m, &sc);
  double open_ms = http_now_ms() - t_open;
  if (!st) {
    snprintf(err, sizeof err, "%s", arc_last_error());
    arc_focus_free(ctx.focus);
    release_engine(wi);
    http_respond_error(r, 500, "server_error", "stream: %s", err);
    return;
  }
  ctx.st = st;
  if (ws_accept(r)) goto done;
  {
    cJSON* o = cJSON_CreateObject();
    cJSON_AddStringToObject(o, "type", "session.created");
    cJSON_AddStringToObject(o, "model", S.model_id);
    cJSON_AddStringToObject(o, "model_kind", "arc-transcriber-v2");
    cJSON_AddNumberToObject(o, "sample_rate", ARC_SAMPLE_RATE);
    cJSON_AddStringToObject(o, "audio_format", "pcm16");
    cJSON_AddStringToObject(o, "lookahead", la);
    cJSON_AddNumberToObject(o, "chunk_ms", !strcmp(la, "70,1") ? 160 : 560);
    cJSON_AddStringToObject(o, "hindi", sc.hindi == ARC_AT2_HINDI_LIVE ? "live" : sc.hindi == ARC_AT2_HINDI_FINAL ? "final" : "off");
    add_num(o, "hindi_every", sc.live_every_s, 2);
    cJSON_AddNumberToObject(o, "threads", S.threads);
    cJSON_AddNumberToObject(o, "names", n_names);
    cJSON_AddBoolToObject(o, "calibrated", arc_at2_calibration(m));
    cJSON_AddBoolToObject(o, "partial_tags_raw", sc.raw_partial_tags);
    if (ctx.fo.on) focus_json(o, &ctx.fo);
    add_num(o, "open_ms", open_ms, 1);
    ws_obj(r->fd, o);
  }
  for (;;) {
    unsigned char* data;
    size_t len;
    int op = ws_recv(r->fd, &data, &len, (size_t)16 << 20);
    if (op < 0 || op == WS_CLOSE) break;
    if (op == WS_BINARY) {
      if (at2_push_pcm16(&ctx, data, len)) ws_err(r->fd, arc_last_error());
      free(data);
      continue;
    }
    cJSON* msg = cJSON_Parse((const char*)data);
    free(data);
    if (!msg) { ws_err(r->fd, "invalid JSON"); continue; }
    const char* t = opt_str(msg, "type");
    if (!t) t = "";
    if (!strcmp(t, "input_audio_buffer.append")) {
      const char* a = opt_str(msg, "audio");
      size_t bl = 0;
      unsigned char* b = a ? b64_decode(a, strlen(a), &bl) : NULL;
      if (!b) ws_err(r->fd, "audio: base64 PCM16 expected");
      else if (at2_push_pcm16(&ctx, b, bl)) ws_err(r->fd, arc_last_error());
      free(b);
    } else if (!strcmp(t, "input_audio_buffer.commit")) {
      if (arc_at2_stream_end_turn(st)) ws_err(r->fd, arc_last_error());
    } else if (!strcmp(t, "session.update")) {
      const cJSON* ses = cJSON_GetObjectItemCaseSensitive(msg, "session");
      if (!ses) ses = msg;
      int nn = 0;
      focus_opt fo = ctx.fo;
      int has_focus = cJSON_GetObjectItemCaseSensitive(ses, "speaker_focus") || cJSON_GetObjectItemCaseSensitive(ses, "speaker_focus_action") ||
                      cJSON_GetObjectItemCaseSensitive(ses, "speaker_focus_margin_db");
      if (has_focus && focus_parse(ses, &fo, err, sizeof err)) ws_err(r->fd, err);
      else if (has_focus && fo.margin_db != ctx.fo.margin_db && ctx.focus)
        ws_err(r->fd, "speaker_focus_margin_db is fixed once focus has started in a session");
      else if (at2_apply_session(m, ses, err, sizeof err, &nn)) ws_err(r->fd, err);
      else {
        /* focus from the next audio on: the first switch-on starts the gate at the stream's current time */
        if (fo.on && !ctx.focus) {
          ctx.focus = focus_new(&fo);
          ctx.focus_t0 = (double)ctx.pushed / ARC_SAMPLE_RATE;
        }
        ctx.fo = fo;
        cJSON* o = cJSON_CreateObject();
        cJSON_AddStringToObject(o, "type", "session.updated");
        cJSON_AddNumberToObject(o, "names", nn);
        if (has_focus) focus_json(o, &ctx.fo);
        ws_obj(r->fd, o);
      }
    } else if (!strcmp(t, "input_audio_buffer.finish") || !strcmp(t, "session.close")) {
      if (ctx.focus) {   /* the gate's last partial frame */
        float tail[160];
        long w = arc_focus_flush(ctx.focus, tail, ctx.fo.on && !ctx.fo.retain);
        if (w > 0) arc_at2_stream_push(st, tail, (size_t)w), ctx.pushed += (size_t)w;
      }
      arc_at2_stream_finish(st);
      cJSON* o = cJSON_CreateObject();
      cJSON_AddStringToObject(o, "type", "session.closed");
      at2_stats(&ctx, o);
      ws_obj(r->fd, o);
      ws_close(r->fd, 1000, "done");
      cJSON_Delete(msg);
      break;
    } else {
      ws_err(r->fd, "unknown type (input_audio_buffer.append | input_audio_buffer.commit | input_audio_buffer.finish | "
                    "session.update | session.close), or send binary PCM16 frames");
    }
    cJSON_Delete(msg);
  }
done:
  arc_at2_stream_close(st);
  arc_focus_free(ctx.focus);
  release_engine(wi);
}

/* Snowflake service functions (SPCS): {"data": [[row, audio, options_json?], ...]} -> {"data": [[row, verbose_json], ...]}.
 * audio: a path under ARC_FILE_ROOT (a stage mounted as a volume, e.g. /stage/calls/a.wav) or base64 bytes.
 *   CREATE FUNCTION arc_transcribe(path VARCHAR) RETURNS VARIANT SERVICE=arc ENDPOINT=api AS '/v1/snowflake/transcribe'; */
static unsigned char* read_stage_file(const char* path, size_t* n, outcome* oc) {
  const char* root = getenv("ARC_FILE_ROOT");
  if (!root || !*root) { fail(oc, 400, "invalid_request_error", "file paths need ARC_FILE_ROOT (the mounted stage); send base64 otherwise"); return NULL; }
  size_t rl = strlen(root);
  if (strncmp(path, root, rl) || (path[rl] != '/' && path[rl] != 0)) {
    char m[256];
    snprintf(m, sizeof m, "path outside ARC_FILE_ROOT (%s)", root);
    fail(oc, 400, "invalid_request_error", m);
    return NULL;
  }
  char real[4096], rroot[4096];
  size_t rrl;
  /* the resolved path (symlinks, "..") must still be inside the resolved root */
  if (!realpath(path, real) || !realpath(root, rroot) || strncmp(real, rroot, (rrl = strlen(rroot))) || (real[rrl] != '/' && real[rrl] != 0)) {
    fail(oc, 404, "invalid_request_error", "no such file under ARC_FILE_ROOT");
    return NULL;
  }
  FILE* f = fopen(real, "rb");
  if (!f) { fail(oc, 404, "invalid_request_error", "cannot open the file"); return NULL; }
  fseek(f, 0, SEEK_END);
  long len = ftell(f);
  fseek(f, 0, SEEK_SET);
  if (len < 0 || (size_t)len > ((size_t)atoi(env_or("ARC_MAX_BODY_MB", "100")) << 20)) { fclose(f); fail(oc, 413, "invalid_request_error", "file too large"); return NULL; }
  unsigned char* b = malloc((size_t)len + 1);
  *n = fread(b, 1, (size_t)len, f);
  fclose(f);
  return b;
}

static void handle_snowflake(http_req* r, int tags) {
  cJSON* j = cJSON_ParseWithLength(r->body, r->body_len);
  const cJSON* rows = j ? cJSON_GetObjectItemCaseSensitive(j, "data") : NULL;
  if (!cJSON_IsArray(rows)) {
    cJSON_Delete(j);
    http_respond_error(r, 400, "invalid_request_error", "expected {\"data\": [[row, value, ...], ...]}");
    return;
  }
  cJSON* out = cJSON_CreateObject();
  cJSON* data = cJSON_AddArrayToObject(out, "data");
  const cJSON* row;
  cJSON_ArrayForEach(row, rows) {
    const cJSON* idx = cJSON_GetArrayItem(row, 0);
    const cJSON* val = cJSON_GetArrayItem(row, 1);
    const cJSON* opt = cJSON_GetArrayItem(row, 2);
    cJSON* item = NULL;
    if (cJSON_IsString(opt) && opt->valuestring[0] == '{') item = cJSON_Parse(opt->valuestring);
    else if (cJSON_IsObject(opt)) item = cJSON_Duplicate(opt, 1);
    if (!item) item = cJSON_CreateObject();
    cJSON* res = NULL;
    int st = 0;
    const char* v = cJSON_IsString(val) ? val->valuestring : "";
    if (tags) {
#ifdef ARC_SERVE_TAGGER
      cJSON_DeleteItemFromObjectCaseSensitive(item, "text");
      cJSON_AddStringToObject(item, "text", v);
      res = tagsrv_process(item, &st);
#endif
    } else if (v[0] == '/') {
      outcome oc = {0};
      size_t n = 0;
      unsigned char* b = read_stage_file(v, &n, &oc);
      char* body = NULL;
      if (b) {
        size_t ns = 0;
        float* pcm = decode_audio(b, n, NULL, item, &ns, &oc);
        free(b);
        const char* ct;
        if (pcm) body = transcribe(pcm, ns, item, "verbose_json", &ct, &oc);
        free(pcm);
      }
      if (body) { res = cJSON_Parse(body); if (!res) { res = cJSON_CreateObject(); cJSON_AddStringToObject(res, "text", body); } free(body); }
      else {
        res = cJSON_CreateObject();
        cJSON* e = cJSON_AddObjectToObject(res, "error");
        cJSON_AddStringToObject(e, "message", oc.err);
        cJSON_AddNumberToObject(e, "code", oc.status);
      }
    } else {
      cJSON_DeleteItemFromObjectCaseSensitive(item, "audio");
      cJSON_AddStringToObject(item, "audio", v);
      res = invoke_item(item, &st);
    }
    cJSON_Delete(item);
    cJSON* pair = cJSON_CreateArray();
    cJSON_AddItemToArray(pair, idx ? cJSON_Duplicate(idx, 1) : cJSON_CreateNull());
    cJSON_AddItemToArray(pair, res ? res : cJSON_CreateNull());
    cJSON_AddItemToArray(data, pair);
  }
  cJSON_Delete(j);
  respond_obj(r, 200, out);
}

/* ------------------------------------------------------------------ routing */
static void send_file(http_req* r, const char* path, const char* ctype) {
  FILE* fp = fopen(path, "rb");
  if (!fp) { http_respond_error(r, 404, "invalid_request_error", "not bundled"); return; }
  fseek(fp, 0, SEEK_END);
  long n = ftell(fp);
  fseek(fp, 0, SEEK_SET);
  char* s = malloc((size_t)n + 1);
  size_t got = fread(s, 1, (size_t)n, fp);
  fclose(fp);
  http_respond(r, 200, ctype, s, got);
  free(s);
}

/* ARC_STATIC_DIR / ARC_SAMPLES_DIR: plain files (no subfolders, no dot files); "/" = index.html; samples: "/" = a JSON
 * list of the folder's .wav / .json / .txt files. 1 when answered. */
static int serve_static(http_req* r, const char* dir, const char* p, int listing) {
  const char* name = p[0] == '/' ? p + 1 : p;
  if (!*name) {
    if (!listing) name = "index.html";
    else {
      cJSON* a = cJSON_CreateArray();
      char cmd[1300];
      snprintf(cmd, sizeof cmd, "%s", dir);
      DIR* d = opendir(cmd);
      struct dirent* de;
      while (d && (de = readdir(d))) {
        const char* x = strrchr(de->d_name, '.');
        if (de->d_name[0] != '.' && x && (!strcmp(x, ".wav") || !strcmp(x, ".json") || !strcmp(x, ".txt")))
          cJSON_AddItemToArray(a, cJSON_CreateString(de->d_name));
      }
      if (d) closedir(d);
      respond_obj(r, 200, a);
      return 1;
    }
  }
  if (name[0] == '.' || strchr(name, '/') || strstr(name, "..")) return 0;
  const char* x = strrchr(name, '.');
  if (!x) return 0;
  const char* ct = !strcmp(x, ".html") ? "text/html; charset=utf-8" : !strcmp(x, ".js") ? "text/javascript; charset=utf-8"
                 : !strcmp(x, ".css") ? "text/css; charset=utf-8" : !strcmp(x, ".wav") ? "audio/wav"
                 : !strcmp(x, ".json") ? "application/json" : !strcmp(x, ".txt") ? "text/plain; charset=utf-8"
                 : !strcmp(x, ".svg") ? "image/svg+xml" : NULL;
  if (!ct) return 0;
  char path[2400];
  snprintf(path, sizeof path, "%s/%s", dir, name);
  struct stat st;
  if (stat(path, &st) || !S_ISREG(st.st_mode)) return 0;
  send_file(r, path, ct);
  return 1;
}

static void handler(http_req* r, void* user) {
  (void)user;
  const char* p = r->path;
  int get = !strcmp(r->method, "GET") || !strcmp(r->method, "HEAD"), post = !strcmp(r->method, "POST");
  if (get && (!strcmp(p, "/health") || !strcmp(p, "/v1/health/live") || !strcmp(p, "/healthz"))) {
    http_respond_json(r, 200, "{\"status\":\"ok\"}");
  } else if (get && (!strcmp(p, "/v1/health/ready") || !strcmp(p, "/ping") || !strcmp(p, "/readyz"))) {
    if (S.ready) http_respond_json(r, 200, "{\"status\":\"ready\"}");
    else http_respond_json(r, 503, "{\"status\":\"loading\"}");
  } else if (get && !strcmp(p, "/v1/models")) {
    handle_models(r, NULL);
  } else if (get && !strncmp(p, "/v1/models/", 11)) {
    handle_models(r, p + 11);
  } else if (!strcmp(p, "/v1/realtime")) {
    if (!http_is_ws_upgrade(r)) http_respond_error(r, 400, "invalid_request_error", "WebSocket upgrade required");
    else if (S.kind == ARC_MODEL_AT2) handle_realtime_at2(r);
    else handle_realtime(r);
  } else if (!strcmp(p, "/v1/audio/transcriptions")) {
    if (!post) http_respond_error(r, 405, "invalid_request_error", "use POST");
    else handle_transcriptions(r, "json");
  } else if (!strcmp(p, "/invocations")) {
    if (!post) http_respond_error(r, 405, "invalid_request_error", "use POST");
    else handle_invocations(r);
#ifdef ARC_SERVE_TAGGER
  } else if (!strcmp(p, "/v1/tags")) {
    if (!post) http_respond_error(r, 405, "invalid_request_error", "use POST");
    else handle_tags(r);
#endif
  } else if (!strcmp(p, "/v1/snowflake/transcribe")) {
    if (!post) http_respond_error(r, 405, "invalid_request_error", "use POST");
    else handle_snowflake(r, 0);
#ifdef ARC_SERVE_TAGGER
  } else if (!strcmp(p, "/v1/snowflake/tags")) {
    if (!post) http_respond_error(r, 405, "invalid_request_error", "use POST");
    else handle_snowflake(r, 1);
#endif
  } else if (get && !strcmp(p, "/execution-parameters")) {
    char b[256];
    snprintf(b, sizeof b, "{\"MaxConcurrentTransforms\":%d,\"BatchStrategy\":\"SINGLE_RECORD\",\"MaxPayloadInMB\":%d}", S.workers,
             atoi(env_or("ARC_MAX_BODY_MB", "100")) > 100 ? 100 : atoi(env_or("ARC_MAX_BODY_MB", "100")));
    http_respond_json(r, 200, b);
  } else if (get && !strcmp(p, "/openapi.yaml")) {
    send_file(r, env_or("ARC_OPENAPI", "/opt/arc/openapi.yaml"), "application/yaml");
  } else if (get && S.static_dir[0] && serve_static(r, S.static_dir, p, 0)) {
  } else if (get && S.samples_dir[0] && !strncmp(p, "/samples/", 9) && serve_static(r, S.samples_dir, p + 8, 1)) {
  } else if (get && !strcmp(p, "/")) {
    char b[512];
    snprintf(b, sizeof b, "{\"service\":\"%s\",\"model\":\"%s\",\"version\":\"%s\",\"libarc\":\"%s\",\"openapi\":\"/openapi.yaml\"}",
             S.tagger ? "arc-transcriber+tagger" : "arc-transcriber", S.model_id, ARC_DEPLOY_VERSION, arc_version());
    http_respond_json(r, 200, b);
  } else {
    http_respond_error(r, 404, "invalid_request_error", "no route %s %s", r->method, p);
  }
}

static void on_term(int sig) {
  (void)sig;
  http_server_stop();
  _exit(0);
}

int main(int argc, char** argv) {
  const char* port_s = env_or("PORT", env_or("SAGEMAKER_BIND_TO_PORT", "8080"));
  const char* host = env_or("HOST", "0.0.0.0");
  const char* model = NULL;
  const char* lm = env_or("ARC_LM", NULL);
  const char* lm_w = env_or("ARC_LM_WEIGHT", "0.3");
  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "serve")) continue;   /* SageMaker runs the image as `docker run IMAGE serve` */
    else if (!strcmp(argv[i], "--port") && i + 1 < argc) port_s = argv[++i];
    else if (!strcmp(argv[i], "--host") && i + 1 < argc) host = argv[++i];
    else if (!strcmp(argv[i], "--model") && i + 1 < argc) model = argv[++i];
    else if (!strcmp(argv[i], "--lm") && i + 1 < argc) lm = argv[++i];
    else if (!strcmp(argv[i], "--lm-weight") && i + 1 < argc) lm_w = argv[++i];
    else if (!strcmp(argv[i], "--threads") && i + 1 < argc) setenv("ARC_THREADS", argv[++i], 1);
    else if (!strcmp(argv[i], "--workers") && i + 1 < argc) setenv("ARC_WORKERS", argv[++i], 1);
    else if (!strcmp(argv[i], "--lookahead") && i + 1 < argc) setenv("ARC_LOOKAHEAD", argv[++i], 1);
    else if (!strcmp(argv[i], "--hindi") && i + 1 < argc) setenv("ARC_HINDI", argv[++i], 1);
    else if (!strcmp(argv[i], "--uncalibrated")) setenv("ARC_CALIBRATED", "0", 1);
    else if (!strcmp(argv[i], "--static") && i + 1 < argc) setenv("ARC_STATIC_DIR", argv[++i], 1);
    else if (!strcmp(argv[i], "--samples") && i + 1 < argc) setenv("ARC_SAMPLES_DIR", argv[++i], 1);
    else if (!strcmp(argv[i], "--healthcheck")) return http_healthcheck(atoi(port_s), "/v1/health/ready");
    else if (!strcmp(argv[i], "--version")) { printf("arc-serve %s (libarc %s)\n", ARC_DEPLOY_VERSION, arc_version()); return 0; }
    else {
      fprintf(stderr, "usage: %s [serve] [--port N] [--host ADDR] [--model DIR|NAME] [--lm FILE.arclm] [--lm-weight W] [--threads N]\n"
                      "       [--workers N] [--lookahead 70,6|70,1] [--hindi int8|fp32|off] [--uncalibrated] [--static DIR] [--samples DIR]\n", argv[0]);
      return 2;
    }
  }
  if (arc_abi_version() != ARC_ABI_VERSION) {
    fprintf(stderr, "arc-serve: libarc ABI %d, header %d\n", arc_abi_version(), ARC_ABI_VERSION);
    return 1;
  }
  static char model_res[1024];
  if (model) {   /* --model at2-v2-int8: a registry name resolves to the model cache (scripts/fetch_model.sh) */
    if (arc_model_resolve(model, argv[0], model_res, sizeof model_res)) return 1;
    model = model_res;
  }
  if (find_model_dir(model, S.model_dir, sizeof S.model_dir)) {
    fprintf(stderr, "arc-serve: no Arc Mini folder (config.json, model.q4.safetensors, moonshine-streaming-tiny/) or Arc Transcriber v2 folder (tags/, asr/) at %s; set "
                    "ARC_MODEL_DIR or mount the weights at /opt/ml/model or /repository\n", model || getenv("ARC_MODEL_DIR") ? S.model_dir : "the default paths");
    return 1;
  }
  S.kind = arc_model_kind(S.model_dir) == ARC_MODEL_AT2 ? ARC_MODEL_AT2 : ARC_MODEL_V1;
  snprintf(S.model_id, sizeof S.model_id, "%s", env_or("ARC_MODEL_ID", S.kind == ARC_MODEL_AT2 ? "arc-transcriber-v2" : "arc-mini"));
  snprintf(S.static_dir, sizeof S.static_dir, "%s", env_or("ARC_STATIC_DIR", ""));
  snprintf(S.samples_dir, sizeof S.samples_dir, "%s", env_or("ARC_SAMPLES_DIR", ""));
  snprintf(S.domain, sizeof S.domain, "%s", env_or("ARC_DOMAIN", "unknown"));
  long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
  if (ncpu < 1) ncpu = 1;
  S.workers = atoi(env_or("ARC_WORKERS", S.kind == ARC_MODEL_AT2 ? "1" : "2"));
  if (S.workers < 1) S.workers = 1;
  if (S.workers > 64) S.workers = 64;
  S.threads = atoi(env_or("ARC_THREADS", "0"));
#ifdef __APPLE__
  {   /* Apple silicon: the performance cores only (efficiency cores slow the encoder's parallel ops down) */
    int pc = 0;
    size_t len = sizeof pc;
    if (S.threads <= 0 && !sysctlbyname("hw.perflevel0.physicalcpu", &pc, &len, NULL, 0) && pc > 0) ncpu = pc;
  }
#endif
  if (S.threads <= 0) S.threads = (int)(ncpu / S.workers) > 0 ? (int)(ncpu / S.workers) : 1;
  S.max_audio_s = atof(env_or("ARC_MAX_AUDIO_S", "900"));
  S.queue_timeout_s = atoi(env_or("ARC_QUEUE_TIMEOUT_S", "60"));
  if (lm) {
    snprintf(S.lm_path, sizeof S.lm_path, "%s", lm);
    S.lm_weight = (float)atof(lm_w);
    S.lm_topk = atoi(env_or("ARC_LM_TOPK", "0"));
    if (!(S.lm_weight >= 0 && S.lm_weight <= 4)) {
      fprintf(stderr, "arc-serve: ARC_LM_WEIGHT must be 0-4\n");
      return 1;
    }
  }
  S.started = time(NULL);
  double t0 = http_now_ms();
  S.e = calloc((size_t)S.workers, sizeof *S.e);
  S.busy = calloc((size_t)S.workers, sizeof *S.busy);
  if (S.kind == ARC_MODEL_AT2) {
    const char* la = env_or("ARC_LOOKAHEAD", "70,6");
    const char* hm = env_or("ARC_HINDI", "int8");
    S.at2_calibrated = atoi(env_or("ARC_CALIBRATED", "1")) != 0;
    snprintf(S.at2_lookahead, sizeof S.at2_lookahead, "%s", la);
    if (strcmp(la, "70,6") && strcmp(la, "70,1")) {
      fprintf(stderr, "arc-serve: ARC_LOOKAHEAD must be 70,6 or 70,1\n");
      return 1;
    }
    S.m = calloc((size_t)S.workers, sizeof *S.m);
    for (int i = 0; i < S.workers; ++i) {
      char err[512];
      if (!(S.m[i] = arc_at2_create(S.model_dir, S.threads, err, sizeof err))) {
        fprintf(stderr, "arc-serve: %s: %s\n", S.model_dir, err);
        return 1;
      }
      arc_at2_set_lookahead(S.m[i], la);
      if (strcmp(hm, "off")) {
        arc_at2_hindi_config hc;
        arc_at2_hindi_config_default(&hc);
        hc.threads = S.threads;
        hc.int8 = strcmp(hm, "fp32") != 0;
        if (arc_at2_set_hindi(S.m[i], 1, &hc, err, sizeof err)) fprintf(stderr, "arc-serve: no Hindi (%s)\n", err);
        else S.hindi_loaded = 1;
      }
      /* open the ASR now (the first stream would otherwise wait for it): a one-second silent stream */
      arc_at2_stream_config sc = {.lookahead = la};
      arc_at2_stream* st = arc_at2_stream_open(S.m[i], &sc);
      if (!st) {
        fprintf(stderr, "arc-serve: %s/asr: %s\n", S.model_dir, arc_last_error());
        return 1;
      }
      float* z = calloc(16000, sizeof(float));
      arc_at2_stream_push(st, z, 16000);
      arc_at2_stream_finish(st);
      arc_at2_stream_close(st);
      free(z);
    }
    fprintf(stderr, "arc-serve: Arc Transcriber v2, lookahead %s, Hindi %s\n", la, S.hindi_loaded ? hm : "off");
  }
  for (int i = 0; i < S.workers && S.kind != ARC_MODEL_AT2; ++i) {
    char err[512];
    S.e[i] = arc_create(S.model_dir, S.threads, err, sizeof err);
    if (!S.e[i]) {
      fprintf(stderr, "arc-serve: %s: %s\n", S.model_dir, err);
      return 1;
    }
    if (S.lm_path[0] && arc_set_lm(S.e[i], S.lm_path, S.lm_weight, S.lm_topk)) {
      fprintf(stderr, "arc-serve: %s\n", arc_last_error());
      return 1;
    }
  }
  if (S.lm_path[0]) fprintf(stderr, "arc-serve: n-gram LM %s, weight %.2f\n", S.lm_path, S.lm_weight);
#ifdef ARC_SERVE_TAGGER
  {
    char td[1200] = "", err[1024];
    const char* cand[] = {getenv("ARCTAG_MODEL_DIR"), "/opt/ml/model/arc-tagger", "/repository/arc-tagger", "/opt/arc/model/arc-tagger",
                          "/opt/arc/tagger", NULL};
    for (int i = 0; i < 5 && !*td; ++i) {
      if (!cand[i]) continue;
      char p[1300];
      struct stat st;
      snprintf(p, sizeof p, "%s/arctag_meta.json", cand[i]);
      if (!stat(p, &st)) snprintf(td, sizeof td, "%s", cand[i]);
    }
    if (!*td) {
      fprintf(stderr, "arc-serve: no Arc Tagger folder (arctag_meta.json); set ARCTAG_MODEL_DIR\n");
      return 1;
    }
    if (tagsrv_init(td, err, sizeof err)) {
      fprintf(stderr, "arc-serve: tagger %s: %s\n", td, err);
      return 1;
    }
    S.tagger = 1;
    fprintf(stderr, "arc-serve: tagger %s (%s)\n", tagsrv_model_id(), td);
  }
#endif
  S.ready = 1;
  signal(SIGTERM, on_term);
  signal(SIGINT, on_term);
  http_server_config c = {0};
  c.host = host;
  c.port = atoi(port_s);
  c.max_connections = atoi(env_or("ARC_MAX_CONNECTIONS", "64"));
  c.max_body = (size_t)atoi(env_or("ARC_MAX_BODY_MB", "100")) << 20;
  c.access_log = atoi(env_or("ARC_ACCESS_LOG", "1"));
  c.handler = handler;
  fprintf(stderr, "arc-serve %s (libarc %s): %s from %s, %d workers x %d threads, loaded in %.0f ms; listening on %s:%d\n",
          ARC_DEPLOY_VERSION, arc_version(), S.model_id, S.model_dir, S.workers, S.threads, http_now_ms() - t0, host, c.port);
  return http_serve(&c);
}
