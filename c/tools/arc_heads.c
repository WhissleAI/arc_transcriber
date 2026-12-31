/* arc-heads: what the add-on heads hear in a WAV file (16 kHz), one JSON line per mark.
 *   build/nft2/arc-heads HEADS_DIR file.wav [more.wav ...] [--all] [--threads N]
 * Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "arc.h"
#include "../tests/wav.h"

int main(int argc, char** argv) {
  int all = 0, threads = 1, n = 0, rc = 0;
  const char* a[256];
  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "--all")) all = 1;
    else if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
    else if (n < 256) a[n++] = argv[i];
  }
  if (n < 2) {
    fprintf(stderr, "usage: %s HEADS_DIR file.wav [more.wav ...] [--all] [--threads N]\n", argv[0]);
    return 2;
  }
  arc_heads* h = arc_heads_open(a[0], threads);
  if (!h) {
    fprintf(stderr, "%s\n", arc_last_error());
    return 1;
  }
  for (int f = 1; f < n; ++f) {
    size_t len = 0;
    int rate = 0, m = 0;
    float* pcm = wav_read(a[f], &len, &rate);
    arc_head_mark* marks = NULL;
    if (!pcm || rate != 16000) {
      fprintf(stderr, "%s: not a 16 kHz WAV file\n", a[f]);
      rc = 1;
    } else if (arc_heads_listen(h, pcm, len, all, &marks, &m)) {
      fprintf(stderr, "%s: %s\n", a[f], arc_last_error());
      rc = 1;
    }
    for (int i = 0; i < m; ++i)
      printf("{\"file\": %d, \"head\": \"%s\", \"tag\": \"%s\", \"start\": %.2f, \"end\": %.2f, \"p\": %.4f, \"marked\": %s}\n", f - 1, marks[i].head,
             marks[i].tag, marks[i].start, marks[i].end, marks[i].p, marks[i].marked ? "true" : "false");
    free(marks);
    free(pcm);
  }
  arc_heads_close(h);
  return rc;
}
