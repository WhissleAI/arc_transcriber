/* Arc Transcriber v2 end to end through the public API (arc_at2_transcribe: streaming ASR, then tags, heads, names):
 *   build/nft2/arc-at2 V2_DIR file.wav [more.wav ...] [--threads 4] [--manifest set.jsonl] [--hindi [--int8] [--beam 4]] [--lookahead 70,6] [--uncalibrated]
 * --hindi: also the Hindi translation of each utterance (V2_DIR/hindi; arc_at2_set_hindi).
 * V2_DIR holds asr/ and tags/. --manifest: JSON lines with uid, wav (relative to the manifest), ref (reference text,
 * optional); prints each utterance's text, inline tags, intent and act, then the RTFx (audio seconds / wall seconds of
 * arc_at2_transcribe, the first clip of several not counted) and, with refs, the WER (lower case, letters / digits / apostrophes).
 * Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE. */
#define _XOPEN_SOURCE 700   /* realpath (arc_model_name.h) */
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "arc.h"
#include "arc_base.h"
#include "../tests/wav.h"
#include "arc_model_name.h"

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + t.tv_nsec * 1e-9;
}

static int norm_words(const char* s, char words[][64], int cap) {
  int n = 0, l = 0;
  for (const char* p = s;; ++p) {
    unsigned char c = (unsigned char)*p;
    if (c && (isalnum(c) || c == '\'' || c >= 128)) {
      if (l < 63 && n < cap) words[n][l++] = (char)tolower(c);
    } else {
      if (l && n < cap) words[n++][l] = 0;
      l = 0;
      if (!c) break;
    }
  }
  return n;
}

static char W1[4096][64], W2[4096][64];

static int edits(int na, int nb) {
  int* prev = malloc(sizeof(int) * (size_t)(nb + 1));
  int* cur = malloc(sizeof(int) * (size_t)(nb + 1));
  for (int j = 0; j <= nb; ++j) prev[j] = j;
  for (int i = 1; i <= na; ++i) {
    cur[0] = i;
    for (int j = 1; j <= nb; ++j) {
      int s = prev[j - 1] + (strcmp(W1[i - 1], W2[j - 1]) != 0), d = prev[j] + 1, in = cur[j - 1] + 1;
      cur[j] = s < d ? (s < in ? s : in) : (d < in ? d : in);
    }
    int* t = prev;
    prev = cur;
    cur = t;
  }
  int r = prev[nb];
  free(prev);
  free(cur);
  return r;
}

int main(int argc, char** argv) {
  if (argc < 3) {
    fprintf(stderr, "usage: %s V2_DIR|NAME file.wav [more.wav ...] [--threads N] [--manifest set.jsonl]\n", argv[0]);
    return 2;
  }
  int threads = 4, hindi = 0, hint8 = 0, beam = 4;
  int uncal = 0;
  const char* look = NULL;
  const char* manifest = NULL;
  const char* files[4096];
  const char* refs[4096];
  int nf = 0;
  char* man = NULL;
  for (int i = 2; i < argc; ++i) {
    if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--manifest") && i + 1 < argc) manifest = argv[++i];
    else if (!strcmp(argv[i], "--hindi")) hindi = 1;
    else if (!strcmp(argv[i], "--lookahead") && i + 1 < argc) look = argv[++i];
    else if (!strcmp(argv[i], "--int8")) hint8 = 1;
    else if (!strcmp(argv[i], "--uncalibrated")) uncal = 1;
    else if (!strcmp(argv[i], "--beam") && i + 1 < argc) beam = atoi(argv[++i]);
    else if (nf < 4096) {
      refs[nf] = NULL;
      files[nf++] = argv[i];
    }
  }
  static char paths[4096][2048];
  if (manifest) {
    size_t mn = 0;
    if (arc_read_file(manifest, &man, &mn)) {
      fprintf(stderr, "%s: %s\n", manifest, arc_geterr());
      return 1;
    }
    char root[1024];
    snprintf(root, sizeof root, "%s", manifest);
    char* sl = strrchr(root, '/');
    if (sl) *sl = 0;
    else snprintf(root, sizeof root, ".");
    for (char* line = man; line && *line && nf < 4096;) {
      char* e = strchr(line, '\n');
      if (e) *e = 0;
      arc_json* row = *line ? arc_json_parse(line, strlen(line)) : NULL;
      if (row) {
        snprintf(paths[nf], sizeof paths[nf], "%s/%s", root, arc_json_str(arc_json_get(row, "wav"), ""));
        const char* rf = arc_json_str(arc_json_get(row, "ref"), NULL);
        refs[nf] = rf ? arc_strdup(rf) : NULL;
        files[nf] = paths[nf];
        nf++;
        arc_json_free(row);
      }
      line = e ? e + 1 : NULL;
    }
  }
  char err[1024];
  double t0 = now();
  char model_dir[1024];   /* V2_DIR, or a registry name such as at2-v2-int8 (the model cache, scripts/fetch_model.sh) */
  if (arc_model_resolve(argv[1], argv[0], model_dir, sizeof model_dir)) return 1;
  arc_at2* m = arc_at2_create(model_dir, threads, err, sizeof err);
  if (!m) {
    fprintf(stderr, "create: %s\n", err);
    return 1;
  }
  if (uncal) arc_at2_set_calibration(m, 0);   /* --uncalibrated: the raw model even with a calibration.json */
  if (look) arc_at2_set_lookahead(m, look);
  if (hindi) {
    arc_at2_hindi_config hc;
    arc_at2_hindi_config_default(&hc);
    hc.threads = threads;
    hc.int8 = hint8;
    hc.beam = beam;
    if (arc_at2_set_hindi(m, 1, &hc, err, sizeof err)) {
      fprintf(stderr, "hindi: %s\n", err);
      return 1;
    }
  }
  printf("load %.2f s\n", now() - t0);
  double audio = 0, wall = 0;
  long ed = 0, nw = 0;
  for (int f = 0; f < nf; ++f) {
    size_t n = 0;
    int rate = 0;
    float* pcm = wav_read(files[f], &n, &rate);
    if (!pcm || rate != 16000) {
      fprintf(stderr, "%s: cannot read (16 kHz WAV expected)\n", files[f]);
      return 1;
    }
    double t1 = now();
    arc_result* r = arc_at2_transcribe(m, pcm, n, NULL);
    double dt = now() - t1;
    if (!r) {
      fprintf(stderr, "%s: %s\n", files[f], arc_last_error());
      return 1;
    }
    if (f > 0 || nf == 1) {   /* the first of several = warm-up (the ASR and Hindi sessions open on first use) */
      audio += n / 16000.0;
      wall += dt;
    }
    char hyp[16384];
    size_t hl = 0;
    hyp[0] = 0;
    printf("%s (%.2f s, rtfx %.2f)\n", files[f], n / 16000.0, (n / 16000.0) / dt);
    for (int u = 0; u < r->n_utts; ++u) {
      const arc_utt* ut = &r->utts[u];
      printf("  [%.2f-%.2f] %s\n", ut->start, ut->end, ut->text);
      hl += (size_t)snprintf(hyp + hl, sizeof hyp - hl, "%s ", ut->text ? ut->text : "");
      for (int t = 0; t < ut->n_tags; ++t) printf("    %s: %s\n", ut->tags[t].tag, ut->tags[t].text);
      if (ut->intent.label) printf("    intent %s %.2f\n", ut->intent.label, ut->intent.p);
      if (ut->act.label) printf("    act %s %.2f\n", ut->act.label, ut->act.p);
      if (arc_utt_hindi(r, u)) printf("    hindi: %s\n", arc_utt_hindi(r, u));
    }
    if (refs[f]) {
      int a = norm_words(refs[f], W1, 4096), b = norm_words(hyp, W2, 4096);
      ed += edits(a, b);
      nw += a;
    }
    arc_result_free(r);
    free(pcm);
  }
  printf("{\"clips\": %d, \"audio_s\": %.1f, \"threads\": %d, \"rtfx\": %.3f", nf, audio, threads, audio / (wall > 0 ? wall : 1));
  if (nw) printf(", \"wer\": %.4f", (double)ed / nw);
  printf("}\n");
  arc_at2_destroy(m);
  arc_free(man);
  return 0;
}
