/* The live route reads the end of a clip exactly as the upload route does (1.8.5): encoder frames and early layers of
 * several cuts, pushed in uneven portions, against arc_at2_asr_run. Neither may hear the silence that is added for the words.
 *   test_at2_clip_end MODEL_DIR example_synth.wav */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "arc_at2_asr.h"
#include "wav.h"

/* does the model's asr/config.json name lookaheads? 1step Arc Mini's does not: its tags never heard any added silence */
static int has_lookahead(const char* dir) {
  char path[4200], buf[65536];
  snprintf(path, sizeof path, "%s/config.json", dir);
  FILE* f = fopen(path, "rb");
  if (!f) return 1;   /* let the opening report it */
  size_t n = fread(buf, 1, sizeof buf - 1, f);
  buf[n] = 0;
  fclose(f);
  return strstr(buf, "lookahead") != NULL;
}

int main(int argc, char** argv) {
  if (argc < 3) return puts("test_at2_clip_end: SKIP (no model given)"), 0;
  char dir[4096], err[1024] = "";
  snprintf(dir, sizeof dir, "%s/asr", argv[1]);
  if (!has_lookahead(dir)) return puts("test_at2_clip_end: SKIP (this model has no lookahead setting, and no silence is added to its clips)"), 0;
  size_t got = 0;
  int rate = 0;
  float* x = wav_read(argv[2], &got, &rate);
  int n_wav = (int)got;
  if (!x) return fprintf(stderr, "cannot read %s\n", argv[2]), 1;
  arc_at2_asr* a = arc_at2_asr_create(dir, NULL, 2, err, sizeof err);
  if (!a) return fprintf(stderr, "%s\n", err), 1;
  static const float cut[][2] = {{0, 2}, {2, 6.5f}, {6.5f, 14.03f}, {.3f, 1.45f}, {5, 9.371f}, {0, 1.05f}, {1, 3.2517f}, {3, 27.77f}};
  int bad = 0, n_cut = (int)(sizeof cut / sizeof *cut);
  for (int c = 0; c < n_cut; ++c) {
    int a0 = (int)(cut[c][0] * 16000), n = (int)(cut[c][1] * 16000) - a0;
    if (a0 + n > n_wav) n = n_wav - a0;
    arc_at2_hyp* h = arc_at2_asr_run(a, x + a0, (size_t)n);
    arc_at2_asr_stream* s = arc_at2_asr_stream_open(a);
    int rc = !h || !s;
    for (int i = 0, k = 313; !rc && i < n; i += k, k = (k * 7 + 11) % 5000 + 1)
      rc = arc_at2_asr_stream_push(s, x + a0 + i, (size_t)(k < n - i ? k : n - i));
    if (!rc) rc = arc_at2_asr_stream_finish(s);
    if (rc) return fprintf(stderr, "cut %d failed\n", c), 1;
    int T = arc_at2_asr_stream_audio_frames(s);
    double worst = 0;
    for (int t = 0; t < T && T == h->T_audio; ++t) {
      const float *u = arc_at2_asr_stream_H(s, t), *v = h->H + (size_t)t * (size_t)h->d_model;
      for (int j = 0; j < h->d_model; ++j) worst = fmax(worst, fabs((double)u[j] - v[j]));
      const float *p = arc_at2_asr_stream_E(s, t), *q = h->E ? h->E + (size_t)t * (size_t)(h->n_early * h->d_model) : NULL;
      for (int j = 0; p && q && j < h->n_early * h->d_model; ++j) worst = fmax(worst, fabs((double)p[j] - q[j]));
    }
    int ok = T == h->T_audio && worst < 1e-3;
    if (!ok) bad++;
    printf("%.2f-%.2f s: %d frames (upload %d), largest difference %.2g%s\n", cut[c][0], cut[c][1], T, h->T_audio, worst, ok ? "" : "  FAILED");
    arc_at2_asr_stream_close(s);
    arc_at2_hyp_free(h);
  }
  arc_at2_asr_destroy(a);
  free(x);
  printf("test_at2_clip_end: %d / %d cuts equal\n", n_cut - bad, n_cut);
  return bad != 0;
}
