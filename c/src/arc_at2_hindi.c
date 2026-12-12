/* Arc Transcriber v2 Hindi head (see arc.h, "Hindi translation"): the lexical bridge and the decoder step run as two
 * ONNX graphs (hindi_bridge.onnx, hindi_step.onnx, from c/tools/export_at2_hindi.py); the generation loop (greedy,
 * beam search with length penalty, no-repeat n-gram) and the pruned-vocabulary detokeniser are libarc's own C and
 * match c/tools/at2_hindi_ort.py step for step.
 * Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE. */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "arc.h"
#include "arc_base.h"

enum { H_BOS = 0, H_PAD = 1, H_EOS = 2, H_UNK = 3, H_MARKERS = 10 };
#define H_NEG (-1e9f)

typedef struct {
  int n;
  char** piece;
  unsigned char* special;
} hvocab;

static void hvocab_free(hvocab* v) {
  if (v->piece)
    for (int i = 0; i < v->n; ++i) arc_free(v->piece[i]);
  arc_free(v->piece);
  arc_free(v->special);
  memset(v, 0, sizeof *v);
}

static int hvocab_load(hvocab* v, const char* path) {
  char* text = NULL;
  size_t len = 0;
  arc_json* j = NULL;
  memset(v, 0, sizeof *v);
  if (arc_read_file(path, &text, &len)) return -1;
  if (!(j = arc_json_parse(text, len))) goto fail;
  const arc_json* pc = arc_json_get(j, "pieces");
  const arc_json* sp = arc_json_get(j, "special");
  if (!pc || pc->type != ARC_JARR || !pc->n) {
    arc_seterr("%s: no pieces", path);
    goto fail;
  }
  v->n = pc->n;
  v->piece = arc_calloc(sizeof(char*) * (size_t)v->n);
  v->special = arc_calloc((size_t)v->n);
  if (!v->piece || !v->special) goto fail;
  for (int i = 0; i < v->n; ++i) v->piece[i] = arc_strdup(arc_json_str(arc_json_at(pc, i), ""));
  if (sp && sp->type == ARC_JARR)
    for (int i = 0; i < sp->n; ++i) {
      int id = (int)arc_json_num(arc_json_at(sp, i), -1);
      if (id >= 0 && id < v->n) v->special[id] = 1;
    }
  arc_json_free(j);
  arc_free(text);
  return 0;
fail:
  arc_json_free(j);
  arc_free(text);
  hvocab_free(v);
  return -1;
}

static int is_ws(unsigned char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v'; }

/* pieces joined (ids <= UNK and special ids skipped), U+2581 -> space, whitespace runs -> one space, trimmed;
 * malloc'd */
static char* hvocab_decode(const hvocab* v, const int* ids, int n) {
  size_t cap = 16;
  for (int i = 0; i < n; ++i)
    if (ids[i] >= 0 && ids[i] < v->n) cap += strlen(v->piece[ids[i]]);
  char* raw = arc_malloc(cap);
  char* out = malloc(cap);   /* public: the caller free()s it */
  if (!raw || !out) {
    arc_free(raw);
    free(out);
    return NULL;
  }
  size_t k = 0;
  for (int i = 0; i < n; ++i) {
    int id = ids[i];
    if (id <= H_UNK || id >= v->n || v->special[id]) continue;
    for (const char* c = v->piece[id]; *c;) {
      if (!strncmp(c, "\xE2\x96\x81", 3)) {
        raw[k++] = ' ';
        c += 3;
      } else raw[k++] = *c++;
    }
  }
  raw[k] = 0;
  size_t o = 0;
  int sp = 0;
  for (size_t i = 0; i < k; ++i) {
    if (is_ws((unsigned char)raw[i])) {
      sp = 1;
      continue;
    }
    if (sp && o) out[o++] = ' ';
    sp = 0;
    out[o++] = raw[i];
  }
  out[o] = 0;
  arc_free(raw);
  return out;
}

void arc_at2_hindi_config_default(arc_at2_hindi_config* c) {
  memset(c, 0, sizeof *c);
  c->beam = 4;
  c->threads = 4;
  c->int8 = 0;
  c->len_pen = 1.0f;
  c->no_repeat_ngram = 3;
  c->max_len = 160;
  c->num_placeholders = 1;
}

#ifndef ARC_HAVE_ORT

struct arc_at2_hindi {
  hvocab v;
};

arc_at2_hindi* arc_at2_hindi_create(const char* dir, const arc_at2_hindi_config* cfg, char* err, size_t err_len) {
  if (err && err_len) snprintf(err, err_len, "Hindi head: libarc was built without ONNX Runtime (make ARC_ORT=...)");
  return NULL;
}
void arc_at2_hindi_free(arc_at2_hindi* h) {}
int arc_at2_hindi_translate_ids(arc_at2_hindi* h, const arc_at2_hindi_input* in, int beam, int* out, int cap) { return -1; }
char* arc_at2_hindi_translate(arc_at2_hindi* h, const arc_at2_hindi_input* in, int beam) { return NULL; }
char* arc_at2_hindi_decode(const arc_at2_hindi* h, const int* ids, int n) { return NULL; }
int arc_at2_hindi_n_markers(const arc_at2_hindi* h) { return 0; }
char* arc_at2_hindi_restore(const arc_at2_hindi* h, const int* ids, int n, const char* const* num_text, int n_num) { return NULL; }

#else

#include "onnxruntime_c_api.h"

static const OrtApi* g_ort;

struct arc_at2_hindi {
  arc_at2_hindi_config cfg;
  hvocab v;
  int layers, heads, head_dim, d_trunk, n_tok, vocab, pool, lang;
  int* gid;   /* [vocab] placeholder marker group of each target id, -1 = none */
  OrtEnv* env;
  OrtSession *bridge, *step;
  OrtMemoryInfo* mi;
  OrtAllocator* alloc;
  char err[512];
};

static int hok(arc_at2_hindi* h, OrtStatus* s, const char* what) {
  if (!s) return 0;
  snprintf(h->err, sizeof h->err, "onnxruntime: %s: %s", what, g_ort->GetErrorMessage(s));
  arc_seterr("%s", h->err);
  g_ort->ReleaseStatus(s);
  return -1;
}
#define HORT(call, what)                 \
  do {                                   \
    if (hok(h, (call), what)) goto fail; \
  } while (0)

void arc_at2_hindi_free(arc_at2_hindi* h) {
  if (!h) return;
  if (g_ort) {
    if (h->bridge) g_ort->ReleaseSession(h->bridge);
    if (h->step) g_ort->ReleaseSession(h->step);
    if (h->mi) g_ort->ReleaseMemoryInfo(h->mi);
    if (h->env) g_ort->ReleaseEnv(h->env);
  }
  hvocab_free(&h->v);
  arc_free(h->gid);
  arc_free(h);
}

arc_at2_hindi* arc_at2_hindi_create(const char* dir, const arc_at2_hindi_config* cfg, char* err, size_t err_len) {
  char path[4096];
  char* text = NULL;
  size_t len = 0;
  arc_json* j = NULL;
  OrtSessionOptions* so = NULL;
  arc_at2_hindi* h = arc_calloc(sizeof *h);
  if (!h) return NULL;
  if (cfg) h->cfg = *cfg;
  else arc_at2_hindi_config_default(&h->cfg);
  if (h->cfg.threads < 1) h->cfg.threads = 1;
  if (h->cfg.max_len < 2) h->cfg.max_len = 160;
  if (h->cfg.len_pen <= 0) h->cfg.len_pen = 1.0f;
  if (!g_ort) g_ort = OrtGetApiBase()->GetApi(ORT_API_VERSION);
  if (!g_ort) {
    snprintf(h->err, sizeof h->err, "onnxruntime: API version %d not available", ORT_API_VERSION);
    goto fail_msg;
  }
  snprintf(path, sizeof path, "%s/hindi_config.json", dir);
  if (arc_read_file(path, &text, &len) || !(j = arc_json_parse(text, len))) {
    snprintf(h->err, sizeof h->err, "%.500s", arc_geterr());
    goto fail_msg;
  }
  h->layers = (int)arc_json_num(arc_json_get(j, "layers"), 12);
  h->heads = (int)arc_json_num(arc_json_get(j, "heads"), 16);
  h->head_dim = (int)arc_json_num(arc_json_get(j, "head_dim"), 64);
  h->d_trunk = (int)arc_json_num(arc_json_get(j, "d_trunk"), 512);
  h->n_tok = (int)arc_json_num(arc_json_get(j, "n_tok"), 1024);
  h->vocab = (int)arc_json_num(arc_json_get(j, "vocab"), 0);
  h->pool = (int)arc_json_num(arc_json_get(j, "pool"), 4);
  h->lang = (int)arc_json_num(arc_json_get(j, "lang_tok"), 4);
  arc_json_free(j);
  j = NULL;
  arc_free(text);
  text = NULL;
  snprintf(path, sizeof path, "%s/hindi_vocab.json", dir);
  if (hvocab_load(&h->v, path)) {
    snprintf(h->err, sizeof h->err, "%.500s", arc_geterr());
    goto fail_msg;
  }
  if (h->v.n != h->vocab) {
    snprintf(h->err, sizeof h->err, "%.400s: %d pieces, config says %d", path, h->v.n, h->vocab);
    goto fail_msg;
  }
  /* placeholder markers: each group's target pieces (the surface with and without the word-start mark) */
  {
    static const char* const MK[H_MARKERS][2] = {
        {"\xE2\x96\x81$", "$"}, {"\xE2\x96\x81\xC2\xA3", "\xC2\xA3"}, {"\xE2\x96\x81\xE2\x82\xAC", "\xE2\x82\xAC"},
        {"\xE2\x96\x81}", "}"}, {"\xE2\x96\x81^", "^"}, {"\xE2\x96\x81_", "_"}, {"\xE2\x96\x81*", "*"},
        {"\xE2\x96\x81=", "="}, {"\xE2\x96\x81+", "+"}, {"\xE2\x96\x81==", "=="}};
    h->gid = arc_malloc(sizeof(int) * (size_t)h->vocab);
    if (!h->gid) goto fail_msg;
    for (int i = 0; i < h->vocab; ++i) h->gid[i] = -1;
    for (int g = 0; g < H_MARKERS; ++g)
      for (int k = 0; k < 2; ++k)
        for (int i = 0; i < h->vocab; ++i)
          if (!strcmp(h->v.piece[i], MK[g][k])) h->gid[i] = g;
  }
  HORT(g_ort->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "arc_at2_hindi", &h->env), "CreateEnv");
  HORT(g_ort->CreateSessionOptions(&so), "CreateSessionOptions");
  HORT(g_ort->SetIntraOpNumThreads(so, h->cfg.threads), "SetIntraOpNumThreads");
  HORT(g_ort->SetInterOpNumThreads(so, 1), "SetInterOpNumThreads");
  HORT(g_ort->SetSessionGraphOptimizationLevel(so, ORT_ENABLE_ALL), "SetSessionGraphOptimizationLevel");
  const char* sfx = h->cfg.int8 ? ".int8" : "";
  snprintf(path, sizeof path, "%s/hindi_bridge.onnx", dir);
  HORT(g_ort->CreateSession(h->env, path, so, &h->bridge), path);
  snprintf(path, sizeof path, "%s/hindi_step%s.onnx", dir, sfx);
  {   /* an int8-only folder (release bundles): the 8-bit step graph whatever cfg.int8 says */
    FILE* f = fopen(path, "rb");
    if (f) fclose(f);
    else if (!h->cfg.int8) snprintf(path, sizeof path, "%s/hindi_step.int8.onnx", dir);
  }
  HORT(g_ort->CreateSession(h->env, path, so, &h->step), path);
  HORT(g_ort->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &h->mi), "CreateCpuMemoryInfo");
  HORT(g_ort->GetAllocatorWithDefaultOptions(&h->alloc), "GetAllocatorWithDefaultOptions");
  g_ort->ReleaseSessionOptions(so);
  return h;
fail:
  if (so) g_ort->ReleaseSessionOptions(so);
fail_msg:
  if (err && err_len) snprintf(err, err_len, "%s", h->err[0] ? h->err : arc_geterr());
  arc_json_free(j);
  arc_free(text);
  arc_at2_hindi_free(h);
  return NULL;
}

char* arc_at2_hindi_decode(const arc_at2_hindi* h, const int* ids, int n) { return hvocab_decode(&h->v, ids, n); }

int arc_at2_hindi_n_markers(const arc_at2_hindi* h) { return H_MARKERS; }

/* placeholder restore: segments between markers decoded alone, markers replaced, joined with spaces;
 * re.sub(r"\s+([।,.!?;:])", r"\1"); whitespace runs -> one space; trimmed */
char* arc_at2_hindi_restore(const arc_at2_hindi* h, const int* ids, int n, const char* const* num_text, int n_num) {
  int* seg = arc_malloc(sizeof(int) * (size_t)(n + 1));
  if (!seg) return NULL;
  if (n_num <= 0) {   /* no restore: the ids without markers, decoded at once */
    int k = 0;
    for (int i = 0; i < n; ++i)
      if (ids[i] < 0 || ids[i] >= h->vocab || h->gid[ids[i]] < 0) seg[k++] = ids[i];
    char* s = hvocab_decode(&h->v, seg, k);
    arc_free(seg);
    return s;
  }
  size_t cap = 64;
  for (int i = 0; i < n; ++i)
    if (ids[i] >= 0 && ids[i] < h->vocab) cap += strlen(h->v.piece[ids[i]]) + 2;
  for (int k = 0; k < n_num; ++k) cap += (num_text[k] ? strlen(num_text[k]) : 0) * (size_t)(n + 1) + 2;
  char* joined = arc_malloc(cap);
  if (!joined) {
    arc_free(seg);
    return NULL;
  }
  size_t jl = 0;
  joined[0] = 0;
  int ns = 0;
#define PUT(str)                               \
  do {                                         \
    const char* s_ = (str);                    \
    if (s_ && *s_) {                           \
      if (jl) joined[jl++] = ' ';              \
      size_t l_ = strlen(s_);                  \
      memcpy(joined + jl, s_, l_);             \
      jl += l_;                                \
      joined[jl] = 0;                          \
    }                                          \
  } while (0)
  for (int i = 0; i <= n; ++i) {
    int g = i < n && ids[i] >= 0 && ids[i] < h->vocab ? h->gid[ids[i]] : -1;
    if (i == n || g >= 0) {
      char* d = hvocab_decode(&h->v, seg, ns);
      PUT(d);
      free(d);
      ns = 0;
      if (i < n) PUT(g < n_num && g < 4 ? num_text[g] : "");
    } else
      seg[ns++] = ids[i];
  }
#undef PUT
  arc_free(seg);
  /* spaces before punctuation, whitespace runs, trim */
  char* out = malloc(jl + 1);
  size_t o = 0;
  for (size_t i = 0; i < jl;) {
    if (joined[i] == ' ' || joined[i] == '\t' || joined[i] == '\n') {
      size_t j = i;
      while (j < jl && (joined[j] == ' ' || joined[j] == '\t' || joined[j] == '\n')) j++;
      int punct = j < jl && (strchr(",.!?;:", joined[j]) || !strncmp(joined + j, "\xE0\xA5\xA4", 3));
      if (!punct && o && j < jl) out[o++] = ' ';
      i = j;
    } else
      out[o++] = joined[i++];
  }
  out[o] = 0;
  arc_free(joined);
  return out;
}

static OrtValue* tensor_f32(arc_at2_hindi* h, float* data, const int64_t* shape, int nd) {
  size_t n = 1;
  for (int i = 0; i < nd; ++i) n *= (size_t)shape[i];
  OrtValue* v = NULL;
  if (hok(h, g_ort->CreateTensorWithDataAsOrtValue(h->mi, data, n * sizeof(float), shape, (size_t)nd,
                                                   ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &v), "tensor f32"))
    return NULL;
  return v;
}
static OrtValue* tensor_i64(arc_at2_hindi* h, int64_t* data, const int64_t* shape, int nd) {
  size_t n = 1;
  for (int i = 0; i < nd; ++i) n *= (size_t)shape[i];
  OrtValue* v = NULL;
  if (hok(h, g_ort->CreateTensorWithDataAsOrtValue(h->mi, data, n * sizeof(int64_t), shape, (size_t)nd,
                                                   ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &v), "tensor i64"))
    return NULL;
  return v;
}

/* the top k of x[0..n) by value, ties to the lower index (as a stable descending sort) */
static void topk(const float* x, int n, int k, int* idx, float* val) {
  int m = 0;
  for (int i = 0; i < n; ++i) {
    float v = x[i];
    if (m == k && !(v > val[k - 1])) continue;
    int p = m < k ? m++ : k - 1;
    while (p > 0 && v > val[p - 1]) {
      val[p] = val[p - 1];
      idx[p] = idx[p - 1];
      --p;
    }
    val[p] = v;
    idx[p] = i;
  }
}

int arc_at2_hindi_translate_ids(arc_at2_hindi* h, const arc_at2_hindi_input* in, int beam, int* out, int cap) {
  const int nL = h->layers, H = h->heads, dh = h->head_dim, dt = h->d_trunk, V = h->vocab;
  int K = beam < 1 ? (h->cfg.beam < 1 ? 1 : h->cfg.beam) : beam;
  if (K > 64) K = 64;
  const int max_len = h->cfg.max_len, ng = h->cfg.no_repeat_ngram;
  int ret = -1;
  /* bridge inputs: absent parts become one masked dummy slot (the graph needs non-empty tensors) */
  int W = in->n_words > 0 ? in->n_words : 1;
  int L = in->n_pieces > 0 ? in->n_pieces : 1;
  int T = in->n_audio > 0 ? in->n_audio : 1;
  float* cls = arc_malloc(sizeof(float) * (size_t)dt);
  float* words = arc_calloc(sizeof(float) * (size_t)W * dt);
  float* audio = arc_calloc(sizeof(float) * (size_t)T * dt);
  int64_t* pieces = arc_malloc(sizeof(int64_t) * (size_t)L);
  int64_t* pw = arc_malloc(sizeof(int64_t) * (size_t)L);
  unsigned char* am = arc_calloc((size_t)T);
  int* ids = arc_calloc(sizeof(int) * (size_t)K * (max_len + 2));
  float* score = arc_calloc(sizeof(float) * (size_t)K);
  float* lp = arc_malloc(sizeof(float) * (size_t)K * V);
  float* cand = K > 1 ? arc_malloc(sizeof(float) * (size_t)K * V) : NULL;
  unsigned char *done = arc_calloc((size_t)K), *done2 = arc_calloc((size_t)K);
  int *out_len = arc_calloc(sizeof(int) * (size_t)K), *len2 = arc_calloc(sizeof(int) * (size_t)K);
  int* ids2 = arc_calloc(sizeof(int) * (size_t)K * (max_len + 2));
  int *bi = arc_malloc(sizeof(int) * (size_t)K), *nxt = arc_malloc(sizeof(int) * (size_t)K);
  float* topv = arc_malloc(sizeof(float) * (size_t)K);
  int64_t* step_ids = arc_malloc(sizeof(int64_t) * (size_t)K);
  /* placeholder constraints: rem[r][g] = times beam row r must still emit marker g */
  const int G = in->need ? H_MARKERS : 0;
  int* rem = G ? arc_calloc(sizeof(int) * (size_t)K * G) : NULL;
  int* rem2 = G ? arc_calloc(sizeof(int) * (size_t)K * G) : NULL;
  if (G)
    for (int r = 0; r < K; ++r)
      for (int g = 0; g < G; ++g) rem[r * G + g] = in->need[g] > 0 ? in->need[g] : 0;
  float* tmp = NULL;
  OrtValue *bin[6] = {0}, *bout[3] = {0}, *sk = NULL, *sv = NULL, *sout[3] = {0}, *vid = NULL, *vt = NULL;
  if (!cls || !words || !audio || !pieces || !pw || !am || !ids || !score || !lp || (K > 1 && !cand) || !done ||
      !done2 || !out_len || !len2 || !ids2 || !bi || !nxt || !topv || !step_ids)
    goto done_;
  memcpy(cls, in->cls, sizeof(float) * (size_t)dt);
  if (in->n_words > 0) memcpy(words, in->words, sizeof(float) * (size_t)W * dt);
  if (in->n_audio > 0) {
    memcpy(audio, in->audio, sizeof(float) * (size_t)T * dt);
    memset(am, 1, (size_t)T);
  }
  if (in->n_pieces > 0)
    for (int i = 0; i < L; ++i) {
      pieces[i] = in->pieces[i];
      pw[i] = in->piece_word[i];
    }
  else {
    pieces[0] = h->n_tok;
    pw[0] = -1;
  }
  int n_words = in->n_words;
  {
    int64_t s_cls[2] = {1, dt}, s_w[3] = {1, W, dt}, s_p[2] = {1, L}, s_a[3] = {1, T, dt}, s_am[2] = {1, T};
    if (!(bin[0] = tensor_f32(h, cls, s_cls, 2)) || !(bin[1] = tensor_f32(h, words, s_w, 3)) ||
        !(bin[2] = tensor_i64(h, pieces, s_p, 2)) || !(bin[3] = tensor_i64(h, pw, s_p, 2)) ||
        !(bin[4] = tensor_f32(h, audio, s_a, 3)))
      goto done_;
    if (hok(h, g_ort->CreateTensorWithDataAsOrtValue(h->mi, am, (size_t)T, s_am, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL,
                                                     &bin[5]), "tensor bool"))
      goto done_;
    const char* bn_in[6] = {"cls", "words", "pieces", "piece_word", "audio", "audio_mask"};
    const char* bn_out[3] = {"mem_k", "mem_v", "mem_bias"};
    if (hok(h, g_ort->Run(h->bridge, NULL, bn_in, (const OrtValue* const*)bin, 6, bn_out, 3, bout), "bridge"))
      goto done_;
  }
  /* the empty past (P = 0) */
  {
    int64_t s0[5] = {nL, K, H, 0, dh};
    if (hok(h, g_ort->CreateTensorAsOrtValue(h->alloc, s0, 5, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &sk), "past") ||
        hok(h, g_ort->CreateTensorAsOrtValue(h->alloc, s0, 5, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &sv), "past"))
      goto done_;
  }
  int lim = (int)((double)(n_words > 4 ? n_words : 4) * 3.0 + 10);
  if (lim > max_len) lim = max_len;
  const char* sn_in[7] = {"ids", "t", "self_k", "self_v", "mem_k", "mem_v", "mem_bias"};
  const char* sn_out[3] = {"logp", "self_k_out", "self_v_out"};
  int64_t s_ids[2] = {K, 1}, s_t[1] = {1}, tval = 0;
  int len = 1;   /* tokens per row in ids */
  for (int r = 0; r < K; ++r) ids[r * (max_len + 2)] = H_EOS;
  if (K > 1)
    for (int r = 1; r < K; ++r) score[r] = H_NEG;
  for (int t = 0; t < max_len; ++t) {
    for (int r = 0; r < K; ++r) step_ids[r] = ids[r * (max_len + 2) + len - 1];
    tval = t;
    if (!(vid = tensor_i64(h, step_ids, s_ids, 2)) || !(vt = tensor_i64(h, &tval, s_t, 1))) goto done_;
    const OrtValue* sin_[7] = {vid, vt, sk, sv, bout[0], bout[1], bout[2]};
    if (hok(h, g_ort->Run(h->step, NULL, sn_in, sin_, 7, sn_out, 3, sout), "step")) goto done_;
    g_ort->ReleaseValue(vid);
    g_ort->ReleaseValue(vt);
    vid = vt = NULL;
    g_ort->ReleaseValue(sk);
    g_ort->ReleaseValue(sv);
    sk = sout[1];
    sv = sout[2];
    sout[1] = sout[2] = NULL;
    if (t == 0) {   /* position 0 primes the cache; the language token is forced at position 1 */
      g_ort->ReleaseValue(sout[0]);
      sout[0] = NULL;
      for (int r = 0; r < K; ++r) ids[r * (max_len + 2) + 1] = h->lang;
      len = 2;
      continue;
    }
    float* lo = NULL;
    if (hok(h, g_ort->GetTensorMutableData(sout[0], (void**)&lo), "logp")) goto done_;
    memcpy(lp, lo, sizeof(float) * (size_t)K * V);
    g_ort->ReleaseValue(sout[0]);
    sout[0] = NULL;
    for (int r = 0; r < K; ++r) {
      float* l = lp + (size_t)r * V;
      l[H_PAD] = H_NEG;
      l[H_BOS] = H_NEG;
      if (G) {   /* a marker only where still needed; no end while one is missing */
        int missing = 0;
        for (int g = 0; g < G; ++g) missing |= rem[r * G + g] > 0;
        for (int v = 0; v < V; ++v)
          if (h->gid[v] >= 0 && rem[r * G + h->gid[v]] <= 0) l[v] = H_NEG;
        if (missing) l[H_EOS] = H_NEG;
      }
      if (t + 1 >= lim && !done[r]) {
        for (int v = 0; v < V; ++v) l[v] = H_NEG;
        l[H_EOS] = 0.0f;
      }
      if (done[r]) {
        for (int v = 0; v < V; ++v) l[v] = H_NEG;
        l[H_PAD] = 0.0f;
      }
      /* no-repeat n-gram over the emitted tokens (after EOS and the language token) */
      if (ng > 0 && len >= ng && !done[r]) {
        const int* seq = ids + r * (max_len + 2) + 2;
        int n = len - 2;
        if (n >= ng - 1)
          for (int i = 0; i <= n - ng; ++i) {
            int same = 1;
            for (int q = 0; q < ng - 1; ++q)
              if (seq[i + q] != seq[n - (ng - 1) + q]) {
                same = 0;
                break;
              }
            if (same) l[seq[i + ng - 1]] = H_NEG;
          }
      }
    }
    if (K == 1) {
      int best = 0;
      for (int v = 1; v < V; ++v)
        if (lp[v] > lp[best]) best = v;
      nxt[0] = best;
      bi[0] = 0;
    } else {
      for (int r = 0; r < K; ++r)
        for (int v = 0; v < V; ++v) cand[(size_t)r * V + v] = score[r] + lp[(size_t)r * V + v];
      int top[64];
      topk(cand, K * V, K, top, topv);
      int reorder = 0;
      for (int r = 0; r < K; ++r) {
        score[r] = topv[r];
        bi[r] = top[r] / V;
        nxt[r] = top[r] % V;
        reorder |= bi[r] != r;
      }
      for (int r = 0; r < K; ++r) {
        memcpy(ids2 + r * (max_len + 2), ids + bi[r] * (max_len + 2), sizeof(int) * (size_t)len);
        done2[r] = done[bi[r]];
        len2[r] = out_len[bi[r]];
      }
      memcpy(ids, ids2, sizeof(int) * (size_t)K * (max_len + 2));
      memcpy(done, done2, (size_t)K);
      if (G) {
        for (int r = 0; r < K; ++r) memcpy(rem2 + r * G, rem + bi[r] * G, sizeof(int) * (size_t)G);
        memcpy(rem, rem2, sizeof(int) * (size_t)K * G);
      }
      memcpy(out_len, len2, sizeof(int) * (size_t)K);
      if (reorder) {   /* gather the past along the beam axis: [nL, K, H, P, dh] */
        int P = t + 1;
        size_t blk = (size_t)H * P * dh;
        float *k = NULL, *v = NULL;
        if (hok(h, g_ort->GetTensorMutableData(sk, (void**)&k), "past") ||
            hok(h, g_ort->GetTensorMutableData(sv, (void**)&v), "past"))
          goto done_;
        if (!tmp) tmp = arc_malloc(sizeof(float) * (size_t)K * H * (max_len + 1) * dh);
        if (!tmp) goto done_;
        for (int pass = 0; pass < 2; ++pass) {
          float* x = pass ? v : k;
          for (int l = 0; l < nL; ++l) {
            float* base = x + (size_t)l * K * blk;
            for (int r = 0; r < K; ++r) memcpy(tmp + r * blk, base + (size_t)bi[r] * blk, sizeof(float) * blk);
            memcpy(base, tmp, sizeof(float) * K * blk);
          }
        }
      }
    }
    if (G)
      for (int r = 0; r < K; ++r)
        if (!done[r] && h->gid[nxt[r]] >= 0 && rem[r * G + h->gid[nxt[r]]] > 0) rem[r * G + h->gid[nxt[r]]]--;
    int all = 1;
    for (int r = 0; r < K; ++r) {
      out_len[r] += !done[r];
      done[r] = done[r] || nxt[r] == H_EOS;
      ids[r * (max_len + 2) + len] = nxt[r];
      all &= done[r];
    }
    len++;
    if (all) break;
  }
  int best = 0;
  if (K > 1) {
    float bv = 0;
    for (int r = 0; r < K; ++r) {
      float nv = score[r] / powf((float)(out_len[r] > 1 ? out_len[r] : 1), h->cfg.len_pen);
      if (r == 0 || nv > bv) {
        bv = nv;
        best = r;
      }
    }
  }
  ret = 0;
  for (int i = 2; i < len; ++i) {
    int x = ids[best * (max_len + 2) + i];
    if (x == H_EOS || x == H_PAD) break;
    if (ret < cap) out[ret] = x;
    ret++;
  }
done_:
  for (int i = 0; i < 6; ++i)
    if (bin[i]) g_ort->ReleaseValue(bin[i]);
  for (int i = 0; i < 3; ++i) {
    if (bout[i]) g_ort->ReleaseValue(bout[i]);
    if (sout[i]) g_ort->ReleaseValue(sout[i]);
  }
  if (sk) g_ort->ReleaseValue(sk);
  if (sv) g_ort->ReleaseValue(sv);
  if (vid) g_ort->ReleaseValue(vid);
  if (vt) g_ort->ReleaseValue(vt);
  arc_free(cls);
  arc_free(words);
  arc_free(audio);
  arc_free(pieces);
  arc_free(pw);
  arc_free(am);
  arc_free(ids);
  arc_free(ids2);
  arc_free(score);
  arc_free(lp);
  arc_free(cand);
  arc_free(done);
  arc_free(done2);
  arc_free(out_len);
  arc_free(len2);
  arc_free(bi);
  arc_free(nxt);
  arc_free(topv);
  arc_free(step_ids);
  arc_free(tmp);
  arc_free(rem);
  arc_free(rem2);
  return ret;
}

char* arc_at2_hindi_translate(arc_at2_hindi* h, const arc_at2_hindi_input* in, int beam) {
  int cap = h->cfg.max_len + 2;
  int* ids = arc_malloc(sizeof(int) * (size_t)cap);
  if (!ids) return NULL;
  int n = arc_at2_hindi_translate_ids(h, in, beam, ids, cap);
  char* s = n >= 0 ? hvocab_decode(&h->v, ids, n < cap ? n : cap) : NULL;
  arc_free(ids);
  return s;
}

#endif
