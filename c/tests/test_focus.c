/* Unit tests (no weights) of the speaker-focus gate (src/arc_focus.c) on synthetic audio: a loud "main" talker (tone
 * bursts) with a quieter one in its gap. Offline and live: the quiet burst 24 dB under is attenuated by the floor, one
 * 8 dB under stays (inside the margin), the main talker's samples are untouched, apply = 0 leaves the audio as it is,
 * live output in odd chunk sizes adds up to the input (flush), and arc_focus_word reads a word's audio from 0.4 s
 * before its RNNT time.
 *   build/test_focus
 * Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "arc.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static int fails = 0, checks = 0;
#define CHECK(c)                                                                     \
  do {                                                                               \
    checks++;                                                                        \
    if (!(c)) fails++, fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
  } while (0)

#define SR 16000
#define N (5 * SR)

/* main: 0.5-1.5 s and 2.5-4.0 s at amplitude 0.3; the other talker: 1.8-2.3 s, quiet_db under the main */
static float* synth(float quiet_db) {
  float* x = calloc(N, sizeof(float));
  float q = 0.3f * powf(10.0f, -quiet_db / 20.0f);
  for (int i = 0; i < N; ++i) {
    double t = (double)i / SR;
    if ((t >= 0.5 && t < 1.5) || (t >= 2.5 && t < 4.0)) x[i] = 0.3f * (float)sin(2 * M_PI * 220 * t);
    if (t >= 1.8 && t < 2.3) x[i] = q * (float)sin(2 * M_PI * 330 * t);
  }
  return x;
}

static double rms(const float* x, double t0, double t1) {
  double s = 0;
  int a = (int)(t0 * SR), b = (int)(t1 * SR);
  for (int i = a; i < b; ++i) s += (double)x[i] * x[i];
  return sqrt(s / (b - a));
}

static double db(double r1, double r0) { return 20 * log10(r1 / r0); }

static void test_defaults(void) {
  arc_focus_config c;
  arc_focus_config_default(&c);
  CHECK(c.margin_db == 12.0f && c.floor_db == 30.0f && c.hold_s > 0.14f && c.hold_s < 0.16f && c.window_s == 5.0f);
  CHECK(arc_focus_share(NULL, 0, 1) < 0);
  arc_focus* f = arc_focus_new(NULL);
  CHECK(f && arc_focus_frames(f) == 0 && arc_focus_share(f, 0, 1) < 0);
  CHECK(arc_focus_push(f, NULL, 10, NULL, 1) == -1);
  arc_focus_free(f);
  arc_focus_free(NULL);
}

static void test_offline(void) {
  float* x = synth(24);
  float* y = malloc(N * sizeof(float));
  memcpy(y, x, N * sizeof(float));
  arc_focus* f = arc_focus_new(NULL);
  CHECK(arc_focus_offline(f, y, N, 1) == 0);
  CHECK(arc_focus_frames(f) == N / 160);
  CHECK(arc_focus_offline(f, y, N, 1) == -1);   /* not fresh */
  /* the quiet burst: attenuated by about the floor (its middle; the release takes 50 ms after the hold) */
  CHECK(db(rms(y, 1.95, 2.25), rms(x, 1.95, 2.25)) < -28);
  /* the main talker: untouched in its middle */
  CHECK(!memcmp(x + (int)(0.7 * SR), y + (int)(0.7 * SR), (size_t)(0.6 * SR) * sizeof(float)));
  CHECK(!memcmp(x + (int)(2.7 * SR), y + (int)(2.7 * SR), (size_t)(1.1 * SR) * sizeof(float)));
  CHECK(arc_focus_share(f, 0.6, 1.4) == 1.0f && arc_focus_share(f, 1.9, 2.2) == 0.0f);
  /* a word heard in the quiet burst is emitted ~0.3 s later */
  CHECK(arc_focus_word(f, 2.2f, 2.3f) == 0.0f && arc_focus_word(f, 1.2f, 1.3f) == 1.0f && arc_focus_word(f, 2.3f, 2.5f) > 0.0f);
  CHECK(arc_focus_share(f, 9.0, 9.5) >= 0);   /* past the audio: the last 0.1 s */
  arc_focus_free(f);
  /* apply = 0: measure only */
  memcpy(y, x, N * sizeof(float));
  f = arc_focus_new(NULL);
  CHECK(arc_focus_offline(f, y, N, 0) == 0 && !memcmp(x, y, N * sizeof(float)) && arc_focus_share(f, 1.9, 2.2) == 0.0f);
  arc_focus_free(f);
  /* 8 dB under: inside the margin, kept */
  float* z = synth(8);
  memcpy(y, z, N * sizeof(float));
  f = arc_focus_new(NULL);
  CHECK(arc_focus_offline(f, y, N, 1) == 0 && arc_focus_share(f, 1.9, 2.2) == 1.0f);
  CHECK(!memcmp(z + (int)(1.8 * SR), y + (int)(1.8 * SR), (size_t)(0.5 * SR) * sizeof(float)));
  arc_focus_free(f);
  /* a smaller margin gates the 8 dB one too */
  arc_focus_config c;
  arc_focus_config_default(&c);
  c.margin_db = 6;
  memcpy(y, z, N * sizeof(float));
  f = arc_focus_new(&c);
  CHECK(arc_focus_offline(f, y, N, 1) == 0 && arc_focus_share(f, 1.9, 2.2) == 0.0f && db(rms(y, 1.95, 2.25), rms(z, 1.95, 2.25)) < -28);
  arc_focus_free(f);
  free(x), free(y), free(z);
}

/* live: odd chunk sizes; output = input length after flush */
static void test_live(int apply) {
  float* x = synth(24);
  float* y = malloc((N + 160) * sizeof(float));
  arc_focus* f = arc_focus_new(NULL);
  long w = 0;
  size_t i = 0, step = 37;
  while (i < N) {
    size_t k = N - i < step ? N - i : step;
    long r = arc_focus_push(f, x + i, k, y + w, apply);
    CHECK(r >= 0 && r % 160 == 0);
    w += r;
    i += k;
    step = step * 7 % 4001 + 1;
  }
  w += arc_focus_flush(f, y + w, apply);
  CHECK(w == N);
  if (apply) {
    CHECK(db(rms(y, 1.95, 2.25), rms(x, 1.95, 2.25)) < -28);
    CHECK(!memcmp(x + (int)(2.7 * SR), y + (int)(2.7 * SR), (size_t)(1.1 * SR) * sizeof(float)));
  } else {
    CHECK(!memcmp(x, y, N * sizeof(float)));
  }
  CHECK(arc_focus_share(f, 1.9, 2.2) == 0.0f && arc_focus_share(f, 2.7, 3.8) == 1.0f);
  arc_focus_free(f);
  free(x), free(y);
}

int main(void) {
  test_defaults();
  test_offline();
  test_live(1);
  test_live(0);
  printf("test_focus: %d/%d checks passed\n", checks - fails, checks);
  return fails != 0;
}
