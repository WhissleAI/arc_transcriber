/* Live transcript with tags from a 1step Arc model: reads raw 16 kHz mono 16-bit PCM on stdin, prints each utterance as
 * it ends. Built by `make -C c [ARC_ORT=...]` as at2-live-example.
 *
 *   macOS:  sox -q -d -t raw -r 16000 -c 1 -b 16 -e signed - | c/build/nft2/at2-live-example MODEL_DIR
 *   Linux:  arecord -q -f S16_LE -r 16000 -c 1 -t raw | c/build/nft2/at2-live-example MODEL_DIR
 *
 * MODEL_DIR: scripts/fetch_model.sh --dir at2-full prints it. Any further arguments are names to link to (1step Arc Full
 * and Large). Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0 with the Whissle terms; see LICENSE. */
#include <signal.h>
#include <stdio.h>
#include "arc.h"

#define MAX_NAMES 64

static void on_output(const arc_at2_stream_out* o, void* user) {   /* called from inside push / finish */
  (void)user;
  if (o->kind != ARC_AT2_OUT_FINAL) return;   /* PARTIAL: words so far; TAGS: provisional tags */
  printf("[%.1f-%.1f] %s\n", o->start, o->end, o->text);
  const arc_result* r = o->r;
  for (int i = 0; r && r->n_utts && i < r->utts[0].n_tags; i++)
    printf("    %s: %s\n", r->utts[0].tags[i].tag, r->utts[0].tags[i].text);
  for (int i = 0; r && i < r->n_names; i++)
    if (r->names[i].entity) printf("    linked: %s -> %s\n", r->names[i].heard, r->names[i].entity);
  fflush(stdout);
}

int main(int argc, char** argv) {
  signal(SIGINT, SIG_IGN);   /* Ctrl-C stops the recorder; its end of audio then lets the last utterance finish here */
  if (argc < 2) { fprintf(stderr, "usage: %s MODEL_DIR [name ...] < audio.raw\n", argv[0]); return 2; }
  char err[512];
  arc_at2* m = arc_at2_open(argv[1], NULL, err, sizeof err);
  if (!m) { fprintf(stderr, "%s\n", err); return 1; }

  arc_name_entry names[MAX_NAMES] = {{0}};
  int n_names = 0;
  for (int i = 2; i < argc && n_names < MAX_NAMES; i++) names[n_names++].name = argv[i];
  if (argc - 2 > MAX_NAMES) fprintf(stderr, "using the first %d names\n", MAX_NAMES);
  if (n_names && arc_at2_set_names(m, names, n_names) != 0) { fprintf(stderr, "%s\n", arc_last_error()); arc_at2_destroy(m); return 1; }

  arc_at2_stream_config c = {.on_output = on_output};
  arc_at2_stream* s = arc_at2_stream_open(m, &c);
  if (!s) { fprintf(stderr, "%s\n", arc_last_error()); arc_at2_destroy(m); return 1; }

  short in[1600];                             /* 100 ms; any size works */
  float pcm[1600];
  size_t n;
  int rc = 0;
  while (!rc && (n = fread(in, sizeof in[0], 1600, stdin)) > 0) {
    for (size_t i = 0; i < n; i++) pcm[i] = in[i] / 32768.0f;
    rc = arc_at2_stream_push(s, pcm, n);
  }
  if (!rc) rc = arc_at2_stream_finish(s);     /* the last utterance */
  if (rc) fprintf(stderr, "%s\n", arc_last_error());
  arc_at2_stream_close(s);
  arc_at2_destroy(m);
  return rc ? 1 : 0;
}
