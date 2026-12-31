/* Add-on heads: errors without a folder; with HEADS_DIR and a WAV file (make test HEADS=...), pieces, cutoffs and silence.
 * Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "arc.h"
#include "wav.h"

#define EXPECT(x) do { if (!(x)) { fprintf(stderr, "FAIL line %d: %s (%s)\n", __LINE__, #x, arc_last_error()); return 1; } } while (0)

int main(int argc, char** argv) {
  EXPECT(!arc_heads_open("/nonexistent-heads", 1));
  EXPECT(arc_last_error_code() == ARC_E_MODEL || arc_last_error_code() == ARC_E_UNSUPPORTED);
  arc_head_mark* m = NULL;
  int n = 7;
  EXPECT(arc_heads_listen(NULL, NULL, 0, 0, &m, &n) == -1 && !m && !n);
  arc_heads_close(NULL);
  if (argc < 3) {
    printf("test_heads: OK (no weights)\n");
    return 0;
  }
  arc_heads* h = arc_heads_open(argv[1], 1);
  EXPECT(h);
  static float quiet[16000 * 12];
  EXPECT(!arc_heads_listen(h, quiet, 16000 * 12, 1, &m, &n) && n == 0);
  free(m);
  EXPECT(!arc_heads_listen(h, NULL, 0, 1, &m, &n) && n == 0);
  free(m);
  size_t len = 0;
  int rate = 0, marked = 0;
  float* pcm = wav_read(argv[2], &len, &rate);
  EXPECT(pcm && rate == 16000 && len);
  EXPECT(!arc_heads_listen(h, pcm, len, 1, &m, &n) && n > 0);
  for (int i = 0; i < n; ++i) {
    EXPECT(m[i].p >= 0 && m[i].p <= 1 && m[i].end > m[i].start && m[i].end <= (float)len / 16000 + 0.01f);
    EXPECT(m[i].marked == (m[i].cutoff >= 0 && m[i].p >= m[i].cutoff));
    marked += m[i].marked;
  }
  int total = n;
  free(m);
  EXPECT(!arc_heads_listen(h, pcm, len, 0, &m, &n) && n == marked);
  free(m);
  free(pcm);
  arc_heads_close(h);
  printf("test_heads: OK (%d readings, %d marks)\n", total, marked);
  return 0;
}
