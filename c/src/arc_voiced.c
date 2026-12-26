/* arc_voiced_seconds: a model-free meter of voiced sound (arc.h) */
#include "arc.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "arc_base.h"

enum { STEP = 80, WIN = 240, LAG0 = 10, LAG1 = 67 };     /* at 4 kHz: 20 ms, 60 ms, 400 Hz .. 60 Hz */

static int cmp(const void* a, const void* b) { float x = *(const float*)a, y = *(const float*)b; return (x > y) - (x < y); }

float arc_voiced_seconds(const float* pcm, size_t n, unsigned char* marks) {
  size_t k = n / 320, m = k * STEP;
  if (marks && k) memset(marks, 0, k);
  if (k < 4) return 0;
  float* y = arc_calloc(sizeof(float) * (m + WIN));
  float* e = arc_malloc(2 * k * sizeof(float));
  if (!y || !e) { arc_free(y); arc_free(e); return -1; }
  for (size_t i = 0; i < m; ++i) {                        /* 16 -> 4 kHz with a short triangle filter */
    static const float h[7] = {1, 2, 3, 4, 3, 2, 1};
    float s = 0;
    for (int j = 0; j < 7; ++j) { ptrdiff_t q = (ptrdiff_t)(4 * i) + j - 3; if (q >= 0 && (size_t)q < n) s += h[j] * pcm[q]; }
    y[i] = s / 16;
  }
  for (size_t i = 0; i < k; ++i) { double s = 0; for (int j = 0; j < 320; ++j) s += (double)pcm[320 * i + j] * pcm[320 * i + j]; e[i] = (float)(s / 320); }
  memcpy(e + k, e, k * sizeof(float)); qsort(e + k, k, sizeof(float), cmp);
  double pos = .95 * (k - 1); size_t lo = (size_t)pos; float hi = e[k + (lo + 1 < k ? lo + 1 : lo)], top = e[k + lo] + (float)(pos - lo) * (hi - e[k + lo]);
  float thr = top * 1e-3f; if (thr < 3.1623e-6f) thr = 3.1623e-6f;
  size_t c = 0;
  for (size_t i = 0; i < k; ++i) {
    if (e[i] < thr) continue;
    float w[WIN], mean = 0, r0 = 0, best = 0;
    for (int j = 0; j < WIN; ++j) mean += y[i * STEP + j];
    mean /= WIN;
    for (int j = 0; j < WIN; ++j) { w[j] = y[i * STEP + j] - mean; r0 += w[j] * w[j]; }
    for (int l = LAG0; l < LAG1; ++l) { float s = 0; for (int j = 0; j + l < WIN; ++j) s += w[j] * w[j + l]; if (s > best) best = s; }
    if (best > .45f * r0 && r0 > 0) { ++c; if (marks) marks[i] = 1; }
  }
  arc_free(y); arc_free(e);
  return (float)c * .02f;
}
