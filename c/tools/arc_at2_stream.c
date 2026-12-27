/* Arc Transcriber v2 live streaming through the public API (arc_at2_stream_*): a WAV pushed in chunks as a live
 * source would, records printed as they come, then the real-time factor and the end-of-utterance delay.
 *   build/nft2/arc-at2-stream V2_DIR file.wav [--threads 4] [--lookahead 70,6|70,1] [--chunk-ms 100]
 *       [--hindi final|live|off] [--hindi-every 1.0] [--int8] [--names names.json|names.txt] [--endpoint-ms 640]
 *       [--check]
 * --check: also run arc_at2_transcribe on the clip and compare its words with one long-endpoint stream of the same
 * clip (the streamed ASR must give the same tokens). The --names file: one name per line, or a JSON array of strings.
 * Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE. */
#define _XOPEN_SOURCE 700   /* realpath (arc_model_name.h) */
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

typedef struct {
  int finals, lives, partials, tags, names_linked, hindi, tag_updates;
  double eou_sum, eou_max;   /* audio s between the last word's end and the FINAL, plus its compute */
  double fin_ms_sum;
  int quiet;
  char text[65536];
} stats;

static void on_out(const arc_at2_stream_out* o, void* user) {
  stats* s = user;
  if (o->kind == ARC_AT2_OUT_PARTIAL) {
    s->partials++;
    if (!s->quiet) printf("  partial %d [%.2f] %s\n", o->id, o->audio_s, o->text);
    return;
  }
  if (o->kind == ARC_AT2_OUT_LIVE) {
    s->lives++;
    if (!s->quiet) printf("  live    %d [%.2f] %.0f ms  hi: [%s] %s\n", o->id, o->audio_s, o->ms, o->hindi_stable ? o->hindi_stable : "", o->hindi ? o->hindi : "");
    return;
  }
  if (o->kind == ARC_AT2_OUT_TAGS) {   /* tags as it happens on the open utterance */
    s->tag_updates++;
    return;
  }
  s->finals++;
  double eou = (o->audio_s - o->end) + o->ms / 1000.0;
  s->eou_sum += eou;
  if (eou > s->eou_max) s->eou_max = eou;
  s->fin_ms_sum += o->ms;
  size_t l = strlen(s->text);
  snprintf(s->text + l, sizeof s->text - l, "%s%s", l ? " " : "", o->text);
  printf("FINAL %d [%.2f-%.2f] (at %.2f s audio, %.0f ms) %s\n", o->id, o->start, o->end, o->audio_s, o->ms, o->text);
  if (o->r && o->r->n_utts) {
    const arc_utt* u = &o->r->utts[0];
    for (int t = 0; t < u->n_tags; ++t) printf("    tag %s: %s\n", u->tags[t].tag, u->tags[t].text), s->tags++;
    if (u->intent.label) printf("    intent %s %.2f\n", u->intent.label, u->intent.p);
    if (u->act.label) printf("    act %s %.2f\n", u->act.label, u->act.p);
    const arc_head* h;
    int nh = arc_utt_heads(o->r, 0, &h);
    for (int k = 0; k < nh; ++k)
      if (!strcmp(h[k].head, "emo")) {
        int b = 0;
        for (int c = 1; c < h[k].n; ++c)
          if (h[k].p[c] > h[k].p[b]) b = c;
        printf("    emo %s %.2f\n", h[k].labels[b], h[k].p[b]);
      }
    for (int i = 0; i < o->r->n_names; ++i) {
      const arc_name* nm = &o->r->names[i];
      printf("    name \"%s\" -> %s (%s%s%s)\n", nm->heard, nm->entity ? nm->entity : "-", nm->state, nm->via ? " via " : "", nm->via ? nm->via : "");
      if (nm->entity) s->names_linked++;
    }
  }
  if (o->hindi && *o->hindi) printf("    hindi: %s\n", o->hindi), s->hindi++;
}

static char* read_all(const char* p) {
  char* t = NULL;
  size_t n = 0;
  return arc_read_file(p, &t, &n) ? NULL : t;
}

int main(int argc, char** argv) {
  if (argc < 3) {
    fprintf(stderr, "usage: %s V2_DIR|NAME file.wav [--threads N] [--lookahead 70,6] [--uncalibrated] [--chunk-ms 100] [--hindi final|live|off] "
                    "[--hindi-every 1] [--int8] [--names FILE] [--endpoint-ms 640] [--check]\n", argv[0]);
    return 2;
  }
  int threads = 4, chunk_ms = 100, hindi = -1, hint8 = 0, ep = 0, check = 0, quiet = 0;
  int uncal = 0;
  float every = 1.0f;
  const char *look = "70,6", *names = NULL;
  for (int i = 3; i < argc; ++i) {
    if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--lookahead") && i + 1 < argc) look = argv[++i];
    else if (!strcmp(argv[i], "--chunk-ms") && i + 1 < argc) chunk_ms = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--hindi") && i + 1 < argc) {
      const char* v = argv[++i];
      hindi = !strcmp(v, "off") ? ARC_AT2_HINDI_OFF : !strcmp(v, "live") ? ARC_AT2_HINDI_LIVE : ARC_AT2_HINDI_FINAL;
    } else if (!strcmp(argv[i], "--hindi-every") && i + 1 < argc) every = (float)atof(argv[++i]);
    else if (!strcmp(argv[i], "--int8")) hint8 = 1;
    else if (!strcmp(argv[i], "--uncalibrated")) uncal = 1;
    else if (!strcmp(argv[i], "--names") && i + 1 < argc) names = argv[++i];
    else if (!strcmp(argv[i], "--endpoint-ms") && i + 1 < argc) ep = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--check")) check = 1;
    else if (!strcmp(argv[i], "--quiet")) quiet = 1;
  }
  size_t n = 0;
  int rate = 0;
  float* pcm = wav_read(argv[2], &n, &rate);
  if (!pcm || rate != 16000) {
    fprintf(stderr, "%s: cannot read (16 kHz WAV expected)\n", argv[2]);
    return 1;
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
  if (hindi < 0) {   /* default: the Hindi line on final utterances when the folder ships hindi/ (1step Arc Full has none) */
    char hp[1200];
    snprintf(hp, sizeof hp, "%s/hindi/hindi_config.json", model_dir);
    FILE* hf = fopen(hp, "rb");
    hindi = hf && strcmp(arc_nft2_backend(), "none") ? ARC_AT2_HINDI_FINAL : ARC_AT2_HINDI_OFF;   /* and libarc has ONNX Runtime */
    if (hf) fclose(hf);
  }
  if (hindi != ARC_AT2_HINDI_OFF) {
    arc_at2_hindi_config hc;
    arc_at2_hindi_config_default(&hc);
    hc.threads = threads;
    hc.int8 = hint8;
    if (arc_at2_set_hindi(m, 1, &hc, err, sizeof err)) {
      fprintf(stderr, "hindi: %s\n", err);
      return 1;
    }
  }
  /* names: a JSON array of strings, or one per line */
  arc_name_entry kb[1024];
  char* nt = names ? read_all(names) : NULL;
  int nk = 0;
  if (nt) {
    char* p = nt;
    int json = 0;
    while (*p == ' ' || *p == '\n') p++;
    json = *p == '[';
    for (char* q = p; *q && nk < 1024;) {
      if (json) {
        char* a = strchr(q, '"');
        if (!a) break;
        char* b = strchr(a + 1, '"');
        if (!b) break;
        *b = 0;
        if (b > a + 1 && strcmp(a + 1, "name") && strcmp(a + 1, "kind")) kb[nk++] = (arc_name_entry){.name = a + 1};
        q = b + 1;
      } else {
        char* e = strchr(q, '\n');
        if (e) *e = 0;
        if (*q) kb[nk++] = (arc_name_entry){.name = q};
        if (!e) break;
        q = e + 1;
      }
    }
    arc_at2_set_names(m, kb, nk);
  }
  stats st;
  memset(&st, 0, sizeof st);
  st.quiet = quiet;
  arc_at2_stream_config c = {.lookahead = look, .endpoint_ms = ep, .hindi = hindi, .live_every_s = every,
                             .on_output = on_out, .user = &st};
  arc_at2_stream* s = arc_at2_stream_open(m, &c);   /* opens the ASR (load) */
  if (!s) {
    fprintf(stderr, "stream: %s\n", arc_last_error());
    return 1;
  }
  printf("load %.2f s (%d names)\n", now() - t0, nk);
  size_t step = (size_t)chunk_ms * 16;
  double t1 = now();
  for (size_t off = 0; off < n; off += step)
    if (arc_at2_stream_push(s, pcm + off, n - off < step ? n - off : step)) {
      fprintf(stderr, "push: %s\n", arc_last_error());
      return 1;
    }
  arc_at2_stream_finish(s);
  double wall = now() - t1, cs = 0, as = 0;
  arc_at2_stream_stats(s, &cs, &as);
  arc_at2_stream_close(s);
  printf("{\"audio_s\": %.2f, \"wall_s\": %.2f, \"rtf\": %.3f, \"rtfx\": %.2f, \"threads\": %d, \"lookahead\": \"%s\", "
         "\"finals\": %d, \"partials\": %d, \"lives\": %d, \"tag_updates\": %d, \"tags\": %d, \"names_linked\": %d, \"hindi\": %d, "
         "\"eou_mean_s\": %.3f, \"eou_max_s\": %.3f, \"final_ms_mean\": %.1f}\n",
         as, wall, wall / as, as / wall, threads, look, st.finals, st.partials, st.lives, st.tag_updates, st.tags, st.names_linked, st.hindi,
         st.finals ? st.eou_sum / st.finals : 0, st.eou_max, st.finals ? st.fin_ms_sum / st.finals : 0);
  int rc = 0;
  if (check) {   /* the same clip as one utterance both ways: identical words */
    arc_at2_set_hindi(m, 0, NULL, NULL, 0);
    stats one;
    memset(&one, 0, sizeof one);
    one.quiet = 1;
    arc_at2_stream_config c1 = {.lookahead = look, .endpoint_ms = 1000000, .max_utt_s = 1e6f, .on_output = on_out, .user = &one};
    s = arc_at2_stream_open(m, &c1);
    for (size_t off = 0; off < n; off += step) arc_at2_stream_push(s, pcm + off, n - off < step ? n - off : step);
    arc_at2_stream_finish(s);
    arc_at2_stream_close(s);
    arc_result* r = arc_at2_transcribe(m, pcm, n, NULL);
    const char* ref = r && r->n_utts ? r->utts[0].text : "";
    int same = !strcmp(ref, one.text);
    printf("check: stream (one utterance) vs arc_at2_transcribe: %s\n", same ? "IDENTICAL" : "DIFFERENT");
    if (!same) printf("  stream: %s\n  offline: %s\n", one.text, ref), rc = 1;
    arc_result_free(r);
  }
  arc_at2_destroy(m);
  free(pcm);
  arc_free(nt);
  return rc;
}
