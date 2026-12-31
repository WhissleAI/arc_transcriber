/* Add-on heads of the 1step Mini library (see arc.h, "Add-on heads"): voice.onnx (the first layers of 1step Mini, pooled over a piece of sound) and one
 * small NAME.onnx + NAME.json per head. The loudness level, the pieces and the cutoffs are those of the head folder's run.py and give the same numbers.
 * Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE. */
#define _POSIX_C_SOURCE 200809L
#include <dirent.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "arc.h"
#include "arc_base.h"

#ifndef ARC_HAVE_ORT

arc_heads* arc_heads_open(const char* dir, int threads) {
  (void)dir, (void)threads;
  arc_seterr_code(ARC_E_UNSUPPORTED, "add-on heads need libarc built with ONNX Runtime (make ARC_ORT=...)");
  return NULL;
}
int arc_heads_listen(arc_heads* h, const float* pcm, size_t n, int all, arc_head_mark** marks, int* n_marks) {
  (void)h, (void)pcm, (void)n, (void)all;
  if (marks) *marks = NULL;
  if (n_marks) *n_marks = 0;
  arc_seterr_code(ARC_E_UNSUPPORTED, "add-on heads need libarc built with ONNX Runtime");
  return -1;
}
void arc_heads_close(arc_heads* h) { (void)h; }

#else

#include "onnxruntime_c_api.h"

enum { HD_SR = 16000, HD_STEP = 1280, HD_MAX = 16, HD_TAGS = 64 };

typedef struct {
  char name[64];
  int n_tags;
  char tag[HD_TAGS][48];
  float cutoff[HD_TAGS];   /* < 0: the tag is in the file but switched off */
  float seconds;           /* the length of the pieces this head hears */
  OrtSession* s;
} hd;

struct arc_heads {
  const OrtApi* ort;
  OrtEnv* env;
  OrtSession* voice;
  OrtMemoryInfo* mi;
  int n;
  hd head[HD_MAX];
};

static int ok(const OrtApi* ort, OrtStatus* s, const char* what) {
  if (!s) return 0;
  arc_seterr_code(ARC_E_RUNTIME, "onnxruntime: %s: %s", what, ort->GetErrorMessage(s));
  ort->ReleaseStatus(s);
  return -1;
}

void arc_heads_close(arc_heads* h) {
  if (!h) return;
  for (int i = 0; i < h->n; ++i)
    if (h->head[i].s) h->ort->ReleaseSession(h->head[i].s);
  if (h->voice) h->ort->ReleaseSession(h->voice);
  if (h->mi) h->ort->ReleaseMemoryInfo(h->mi);
  if (h->env) h->ort->ReleaseEnv(h->env);
  arc_free(h);
}

/* NAME.json -> 0 a head, 1 some other JSON file, -1 a broken head */
static int head_read(hd* d, const char* path, const char* name) {
  char* text = NULL;
  size_t len = 0;
  int rc = -1;
  if (arc_read_file(path, &text, &len)) return -1;
  arc_json* j = arc_json_parse(text, len);
  if (!j) goto done;
  const arc_json* tags = arc_json_get(j, "tags");
  const arc_json* cuts = arc_json_get(j, "cutoffs");
  if (!tags || tags->type != ARC_JARR || !cuts || cuts->type != ARC_JOBJ) {
    rc = 1;
    goto done;
  }
  if (tags->n < 1 || tags->n > HD_TAGS) {
    arc_seterr_code(ARC_E_MODEL, "%s: %d tags", path, tags->n);
    goto done;
  }
  snprintf(d->name, sizeof d->name, "%s", name);
  d->n_tags = tags->n;
  d->seconds = (float)arc_json_num(arc_json_get(j, "seconds"), 4);
  if (!(d->seconds >= 0.5f && d->seconds <= 60)) {
    arc_seterr_code(ARC_E_MODEL, "%s: seconds out of range", path);
    goto done;
  }
  for (int i = 0; i < d->n_tags; ++i) {
    snprintf(d->tag[i], sizeof d->tag[i], "%s", arc_json_str(arc_json_at(tags, i), ""));
    const arc_json* c = arc_json_get(cuts, d->tag[i]);
    d->cutoff[i] = c && c->type == ARC_JNUM ? (float)c->num : -1;
  }
  rc = 0;
done:
  arc_json_free(j);
  arc_free(text);
  return rc;
}

static int by_name(const void* a, const void* b) { return strcmp(((const hd*)a)->name, ((const hd*)b)->name); }

arc_heads* arc_heads_open(const char* dir, int threads) {
  char path[4096];
  OrtSessionOptions* so = NULL;
  arc_clearerr();
  if (!dir) {
    arc_seterr_code(ARC_E_ARG, "no heads folder given");
    return NULL;
  }
  arc_heads* h = arc_calloc(sizeof *h);
  if (!h) return NULL;
  h->ort = OrtGetApiBase()->GetApi(ORT_API_VERSION);
  if (!h->ort) {
    arc_seterr_code(ARC_E_UNSUPPORTED, "onnxruntime: API version %d not available", ORT_API_VERSION);
    arc_free(h);
    return NULL;
  }
  DIR* d = opendir(dir);
  if (!d) {
    arc_seterr_code(ARC_E_MODEL, "cannot open %s", dir);
    goto fail;
  }
  for (struct dirent* e; (e = readdir(d));) {
    size_t n = strlen(e->d_name);
    if (n < 6 || n - 5 >= sizeof h->head[0].name || e->d_name[0] == '.' || strcmp(e->d_name + n - 5, ".json")) continue;
    char name[64];
    snprintf(name, sizeof name, "%.*s", (int)(n - 5), e->d_name);
    snprintf(path, sizeof path, "%s/%s", dir, e->d_name);
    if (h->n == HD_MAX) break;
    int rc = head_read(&h->head[h->n], path, name);
    if (rc < 0) {
      closedir(d);
      goto fail;
    }
    if (!rc) h->n++;
  }
  closedir(d);
  if (!h->n) {
    arc_seterr_code(ARC_E_MODEL, "%s: no heads (NAME.json with NAME.onnx)", dir);
    goto fail;
  }
  qsort(h->head, (size_t)h->n, sizeof h->head[0], by_name);
  if (ok(h->ort, h->ort->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "arc_heads", &h->env), "CreateEnv") ||
      ok(h->ort, h->ort->CreateSessionOptions(&so), "CreateSessionOptions") ||
      ok(h->ort, h->ort->SetIntraOpNumThreads(so, threads > 0 ? threads : 1), "SetIntraOpNumThreads") ||
      ok(h->ort, h->ort->SetInterOpNumThreads(so, 1), "SetInterOpNumThreads") ||
      ok(h->ort, h->ort->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &h->mi), "CreateCpuMemoryInfo"))
    goto fail;
  snprintf(path, sizeof path, "%s/voice.onnx", dir);
  if (ok(h->ort, h->ort->CreateSession(h->env, path, so, &h->voice), path)) goto fail;
  for (int i = 0; i < h->n; ++i) {
    snprintf(path, sizeof path, "%s/%s.onnx", dir, h->head[i].name);
    if (ok(h->ort, h->ort->CreateSession(h->env, path, so, &h->head[i].s), path)) goto fail;
  }
  h->ort->ReleaseSessionOptions(so);
  return h;
fail:
  if (so) h->ort->ReleaseSessionOptions(so);
  arc_heads_close(h);
  return NULL;
}

/* one input tensor -> one output tensor (the caller releases it) */
static OrtValue* run1(arc_heads* h, OrtSession* s, const char* in, const char* out, float* data, const int64_t* shape, int nd) {
  size_t n = 1;
  for (int i = 0; i < nd; ++i) n *= (size_t)shape[i];
  OrtValue *x = NULL, *y = NULL;
  if (ok(h->ort, h->ort->CreateTensorWithDataAsOrtValue(h->mi, data, n * sizeof(float), shape, (size_t)nd, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &x), "tensor")) return NULL;
  if (ok(h->ort, h->ort->Run(s, NULL, &in, (const OrtValue* const*)&x, 1, &out, 1, &y), "run")) y = NULL;
  h->ort->ReleaseValue(x);
  return y;
}

int arc_heads_listen(arc_heads* h, const float* pcm, size_t n, int all, arc_head_mark** marks, int* n_marks) {
  arc_head_mark* out = NULL;
  float* w = NULL;
  int count = 0, cap = 0;
  arc_clearerr();
  if (marks) *marks = NULL;
  if (n_marks) *n_marks = 0;
  if (!h || !marks || !n_marks || (!pcm && n)) {
    arc_seterr_code(ARC_E_ARG, "arc_heads_listen: a NULL argument");
    return -1;
  }
  for (int k = 0; k < h->n; ++k) {
    hd* d = &h->head[k];
    size_t piece = (size_t)(d->seconds * HD_SR);
    size_t most = piece + HD_STEP > 4 * HD_STEP ? piece + HD_STEP : 4 * HD_STEP;
    w = arc_malloc(sizeof(float) * most);
    if (!w) goto fail;
    for (size_t at = 0; at == 0 || at + HD_SR / 2 < n; at += piece) {
      size_t m = at < n ? (n - at < piece ? n - at : piece) : 0;
      float top = 0;
      double sq = 0;
      for (size_t i = 0; i < m; ++i) {
        float a = fabsf(pcm[at + i]);
        if (a > top) top = a;
        sq += (double)pcm[at + i] * pcm[at + i];
      }
      if (m < HD_SR * 3 / 10 || top < 1e-3f) continue;   /* too short or silent: nothing to say */
      /* every piece is brought to the same loudness (-24 dB), as in training */
      float g = (float)(pow(10.0, -24.0 / 20.0) / (sqrt(sq / (double)m) + 1e-7)), peak = top * g / 0.98f;
      if (peak > 1) g /= peak;
      size_t len = m < 4 * HD_STEP ? 4 * HD_STEP : (m + HD_STEP - 1) / HD_STEP * HD_STEP;
      for (size_t i = 0; i < len; ++i) w[i] = i < m ? pcm[at + i] * g : 0;
      int64_t shape[2] = {1, (int64_t)len};
      OrtValue* pooled = run1(h, h->voice, "audio", "pooled", w, shape, 2);
      if (!pooled) goto fail;
      float* pd = NULL;
      OrtTensorTypeAndShapeInfo* info = NULL;
      int64_t ps[2] = {0, 0};
      if (ok(h->ort, h->ort->GetTensorMutableData(pooled, (void**)&pd), "output") || ok(h->ort, h->ort->GetTensorTypeAndShape(pooled, &info), "output shape") ||
          ok(h->ort, h->ort->GetDimensions(info, ps, 2), "output dims")) {
        if (info) h->ort->ReleaseTensorTypeAndShapeInfo(info);
        h->ort->ReleaseValue(pooled);
        goto fail;
      }
      h->ort->ReleaseTensorTypeAndShapeInfo(info);
      OrtValue* chance = run1(h, d->s, "pooled", "chance", pd, ps, 2);
      h->ort->ReleaseValue(pooled);
      float* p = NULL;
      if (!chance || ok(h->ort, h->ort->GetTensorMutableData(chance, (void**)&p), "chances")) {
        if (chance) h->ort->ReleaseValue(chance);
        goto fail;
      }
      for (int t = 0; t < d->n_tags; ++t) {
        int on = d->cutoff[t] >= 0 && p[t] >= d->cutoff[t];
        if (!on && !all) continue;
        if (count == cap) {
          cap = cap ? 2 * cap : 64;
          arc_head_mark* more = realloc(out, sizeof *out * (size_t)cap);
          if (!more) {
            h->ort->ReleaseValue(chance);
            arc_seterr_code(ARC_E_NOMEM, "arc_heads_listen: out of memory");
            goto fail;
          }
          out = more;
        }
        arc_head_mark* o = &out[count++];
        o->head = d->name;
        o->tag = d->tag[t];
        o->start = (float)at / HD_SR;
        o->end = (float)(at + m) / HD_SR;
        o->p = p[t];
        o->cutoff = d->cutoff[t];
        o->marked = on;
      }
      h->ort->ReleaseValue(chance);
    }
    arc_free(w);
    w = NULL;
  }
  *marks = out;
  *n_marks = count;
  return 0;
fail:
  arc_free(w);
  free(out);
  return -1;
}
#endif
