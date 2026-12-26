/* arc_voiced_seconds: silence and noise give 0, a pitched sound its length, one mark per 20 ms step.
 *   build/test_voiced
 * Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "arc.h"

#define SR 16000
static int bad;
#define CHECK(c) do { if (!(c)) { printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); bad++; } } while (0)

int main(void) {
  size_t n = 6 * SR;
  float* x = calloc(n, sizeof(float));
  unsigned char* m = malloc(n / 320);
  CHECK(arc_voiced_seconds(x, n, m) == 0);
  CHECK(arc_voiced_seconds(x, 0, NULL) == 0 && arc_voiced_seconds(NULL, 0, NULL) == 0 && arc_voiced_seconds(x, 100, NULL) == 0);
  unsigned s = 1;
  for (int db = -70; db <= -10; db += 20) {
    for (size_t i = 0; i < n; ++i) s = s * 1664525u + 1013904223u, x[i] = powf(10, db / 20.0f) * (float)((s >> 8) / 8388608.0 - 1);
    CHECK(arc_voiced_seconds(x, n, NULL) < .1f);
  }
  for (size_t i = 0; i < n; ++i) {   /* a 140 Hz buzz from 2 s to 3 s, silence around it */
    double t = (double)i / SR, v = 0;
    for (int k = 1; k < 9; ++k) v += sin(2 * 3.14159265358979 * 140 * k * t) / k;
    x[i] = i >= 2 * SR && i < 3 * SR ? (float)(.1 * v) : 0;
  }
  float v = arc_voiced_seconds(x, n, m);
  CHECK(fabsf(v - 1) < .15f);
  int c = 0;
  for (size_t i = 0; i < n / 320; ++i) c += m[i];
  CHECK(fabsf(c * .02f - v) < 1e-3f);
  CHECK(m[110] == 1 && m[20] == 0 && m[250] == 0);
  for (size_t i = 0; i < n; ++i) x[i] *= .5f;
  CHECK(fabsf(arc_voiced_seconds(x, n, NULL) - v) < 1e-3f);   /* the level does not matter */
  free(x);
  free(m);
  printf("test_voiced: %s\n", bad ? "FAIL" : "ok");
  return bad != 0;
}
