/* Live Hindi in a stream (hindi = ARC_AT2_HINDI_LIVE), on a model with hindi/ (needs ONNX Runtime):
 *   build/nft2/test_at2_live_hindi V2_DIR audio.wav [--threads 2]
 * Checks: live records come while the utterance is open; hindi_stable is a prefix that only grows inside an utterance; the
 * other records are the same as with hindi = FINAL, and their words the same as with Hindi off; for 1step Arc Mini, unchanged
 * words are not translated again, and never sooner than one second after the last translation.
 * Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "arc.h"
#include "arc_base.h"
#include "wav.h"

typedef struct {
  char* log;             /* the partial and final records, one line each */
  size_t n, cap;
  int with_hindi, mini, n_live, n_final, bad;
  int id;                /* of the last live record */
  char* text;
  char* stable;
  double at;
} rec;

static char* dup(const char* s) {
  char* d = malloc(strlen(s) + 1);
  strcpy(d, s);
  return d;
}

static void add(rec* r, const char* s) {
  size_t l = strlen(s);
  if (r->n + l + 1 > r->cap) r->log = realloc(r->log, r->cap = 2 * (r->n + l + 1));
  memcpy(r->log + r->n, s, l + 1);
  r->n += l;
}

static void rec_free(rec* r) { free(r->log), free(r->text), free(r->stable); }

static void on(const arc_at2_stream_out* o, void* user) {
  rec* r = user;
  char b[256];
  if (o->kind == ARC_AT2_OUT_PARTIAL || o->kind == ARC_AT2_OUT_FINAL) {
    snprintf(b, sizeof b, "%d %d %.3f %.3f %.3f ", o->kind, o->id, o->start, o->end, o->audio_s);
    add(r, b);
    add(r, o->text);
    if (r->with_hindi && o->kind == ARC_AT2_OUT_FINAL) add(r, " | "), add(r, o->hindi ? o->hindi : "(none)");
    add(r, "\n");
    r->n_final += o->kind == ARC_AT2_OUT_FINAL;
  } else if (o->kind == ARC_AT2_OUT_LIVE) {
    const char* st = o->hindi_stable ? o->hindi_stable : "";
    int same = r->n_live && r->id == o->id;
    if (!o->hindi || !o->hindi_stable || !o->r) printf("live record without Hindi or result\n"), r->bad++;
    if (same && strncmp(st, r->stable, strlen(r->stable))) printf("stable part changed: '%s' -> '%s'\n", r->stable, st), r->bad++;
    if (!same && *st) printf("stable part on the first translation of an utterance\n"), r->bad++;
    if (r->mini && same && !strcmp(r->text, o->text)) printf("same words translated twice: '%s'\n", o->text), r->bad++;
    if (r->mini && same && o->audio_s < r->at + 0.999) printf("translated again after %.2f s\n", o->audio_s - r->at), r->bad++;
    free(r->text), free(r->stable);
    r->id = o->id, r->at = o->audio_s, r->text = dup(o->text), r->stable = dup(st);
    r->n_live++;
  }
}

static int stream(arc_at2* m, int mode, float every, const float* x, size_t n, rec* r, int turns) {
  arc_at2_stream_config c;
  memset(&c, 0, sizeof c);
  c.hindi = mode;
  c.live_every_s = every;
  c.on_output = on;
  c.user = r;
  c.tags_every_ms = -1;
  arc_at2_stream* s = arc_at2_stream_open(m, &c);
  if (!s) return -1;
  int rc = 0;
  for (size_t i = 0; i < n && !rc; i += 1600) {
    rc = arc_at2_stream_push(s, x + i, n - i < 1600 ? n - i : 1600);
    if (!rc && turns && (i / 1600) % 30 == 29) rc = arc_at2_stream_end_turn(s);
  }
  if (!rc) rc = arc_at2_stream_finish(s);
  arc_at2_stream_close(s);
  return rc;
}

int main(int argc, char** argv) {
  if (argc < 3) {
    fprintf(stderr, "usage: %s V2_DIR audio.wav [--threads N]\n", argv[0]);
    return 2;
  }
  char err[1024];
  size_t n = 0;
  int rate = 0;
  float* x = wav_read(argv[2], &n, &rate);
  if (!x || !n || rate != 16000) {
    fprintf(stderr, "%s: need a 16 kHz WAV\n", argv[2]);
    return 1;
  }
  if (n > 20 * 16000) n = 20 * 16000;
  arc_at2_config cfg;
  arc_at2_config_default(&cfg);
  cfg.components = ARC_AT2_ASR | ARC_AT2_TAGS | ARC_AT2_HINDI;
  cfg.threads = argc > 4 ? atoi(argv[4]) : 2;
  arc_at2* m = arc_at2_open(argv[1], &cfg, err, sizeof err);
  if (!m) {
    fprintf(stderr, "open: %s\n", err);
    return 1;
  }
  arc_at2_info info;
  int mini = !arc_at2_model_info(m, &info) && info.name && strstr(info.name, "Mini");
  int bad = 0;
  for (int turns = 0; turns < 2; ++turns)
    for (int fast = 0; fast < 2; ++fast) {
      float every = fast ? 0.4f : 0.0f;
      rec off = {0}, words = {0}, fin = {0}, live = {0};
      fin.with_hindi = live.with_hindi = 1;
      words.mini = live.mini = mini;
      if (stream(m, ARC_AT2_HINDI_OFF, every, x, n, &off, turns) || stream(m, ARC_AT2_HINDI_FINAL, every, x, n, &fin, turns) ||
          stream(m, ARC_AT2_HINDI_LIVE, every, x, n, &live, turns) || stream(m, ARC_AT2_HINDI_LIVE, every, x, n, &words, turns)) {
        fprintf(stderr, "stream: %s\n", arc_last_error());
        return 1;
      }
      int a = !fin.log || !live.log || strcmp(fin.log, live.log), b = !off.log || !words.log || strcmp(off.log, words.log);
      printf("every %.1f s, turns %d: %d live, %d final; against final-only %s, words against no Hindi %s\n", fast ? 0.4 : 1.0, turns,
             live.n_live, live.n_final, a ? "DIFFER" : "same", b ? "DIFFER" : "same");
      bad += live.bad + a + b + !live.n_live + !live.n_final + off.n_live + fin.n_live;
      rec_free(&off), rec_free(&words), rec_free(&fin), rec_free(&live);
    }
  arc_at2_destroy(m);
  free(x);
  printf("%s\n", bad ? "FAIL" : "PASS");
  return bad ? 1 : 0;
}
