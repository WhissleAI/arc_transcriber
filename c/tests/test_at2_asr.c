/* Arc Transcriber v2 ASR in libarc against the PyTorch (NeMo cache-aware streaming) reference:
 *   build/nft2/test_at2_asr ASR_DIR LOOKAHEAD MANIFEST.jsonl REF_DIR [--threads 4] [--wer-only]
 * ASR_DIR: the asr/ folder (tools/export_at2_asr.py); LOOKAHEAD: 70,1 or 70,6; MANIFEST: JSON lines with uid, wav
 * (relative to the manifest), ref; REF_DIR: tools/dump_at2_asr.py's output for that lookahead (asr_ref.jsonl,
 * <uid>.npz with mel and H). Per clip: log-mel and encoder output max abs diff and cosine, greedy pieces and transcript
 * identical or not; then WER of both against the manifest's ref (lower case, letters / digits / apostrophes), and the
 * RTFx of libarc (audio seconds / wall seconds of arc_at2_asr_run, the first clip not counted). Exit 0 when every clip's pieces are identical
 * (--wer-only: no reference dumps; just the transcripts, WER and RTFx).
 * Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE. */
#define _POSIX_C_SOURCE 200809L
#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "arc_at2_asr.h"
#include "arc_base.h"
#include "arc_nft2.h"
#include "wav.h"

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + t.tv_nsec * 1e-9;
}

/* lower-case words of letters, digits and apostrophes */
static int norm_words(const char* s, char words[][64], int cap) {
  int n = 0, l = 0;
  for (const char* p = s;; ++p) {
    unsigned char c = (unsigned char)*p;
    if (c && (isalnum(c) || c == '\'' || c >= 128)) {
      if (l < 63 && n < cap) words[n][l++] = (char)tolower(c);
    } else {
      if (l && n < cap) {
        words[n][l] = 0;
        n++;
      }
      l = 0;
      if (!c) break;
    }
  }
  return n;
}

static int edits(char a[][64], int na, char b[][64], int nb) {
  int* prev = malloc(sizeof(int) * (size_t)(nb + 1));
  int* cur = malloc(sizeof(int) * (size_t)(nb + 1));
  for (int j = 0; j <= nb; ++j) prev[j] = j;
  for (int i = 1; i <= na; ++i) {
    cur[0] = i;
    for (int j = 1; j <= nb; ++j) {
      int s = prev[j - 1] + (strcmp(a[i - 1], b[j - 1]) != 0);
      int d = prev[j] + 1, ins = cur[j - 1] + 1;
      cur[j] = s < d ? (s < ins ? s : ins) : (d < ins ? d : ins);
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

static char W1[4096][64], W2[4096][64];

static void wer_add(const char* ref, const char* hyp, long* e, long* n) {
  int nr = norm_words(ref, W1, 4096), nh = norm_words(hyp, W2, 4096);
  *e += edits(W1, nr, W2, nh);
  *n += nr;
}

static void cmp(const float* a, const float* b, long n, double* mx, double* cosv) {
  double m = 0, ab = 0, aa = 0, bb = 0;
  for (long i = 0; i < n; ++i) {
    double d = fabs((double)a[i] - b[i]);
    if (d > m) m = d;
    ab += (double)a[i] * b[i];
    aa += (double)a[i] * a[i];
    bb += (double)b[i] * b[i];
  }
  *mx = m;
  *cosv = aa > 0 && bb > 0 ? ab / sqrt(aa * bb) : 1.0;
}

int main(int argc, char** argv) {
  if (argc < 5) {
    fprintf(stderr, "usage: %s ASR_DIR LOOKAHEAD MANIFEST.jsonl REF_DIR [--threads N] [--wer-only]\n", argv[0]);
    return 2;
  }
  int threads = 4, wer_only = 0;
  for (int i = 5; i < argc; ++i) {
    if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--wer-only")) wer_only = 1;
  }
  char err[1024];
  double t0 = now();
  arc_at2_asr* a = arc_at2_asr_create(argv[1], argv[2], threads, err, sizeof err);
  if (!a) {
    fprintf(stderr, "create: %s\n", err);
    return 1;
  }
  double t_load = now() - t0;
  int D, nm;
  arc_at2_asr_geometry(a, NULL, NULL, NULL, &D, &nm);
  /* reference rows by uid */
  char path[2048];
  char* refs = NULL;
  size_t refs_n = 0;
  if (!wer_only) {
    snprintf(path, sizeof path, "%s/asr_ref.jsonl", argv[4]);
    if (arc_read_file(path, &refs, &refs_n)) {
      fprintf(stderr, "%s: %s\n", path, arc_geterr());
      return 1;
    }
  }
  char* man = NULL;
  size_t man_n = 0;
  if (arc_read_file(argv[3], &man, &man_n)) {
    fprintf(stderr, "%s: %s\n", argv[3], arc_geterr());
    return 1;
  }
  char root[1024];
  snprintf(root, sizeof root, "%s", argv[3]);
  char* sl = strrchr(root, '/');
  if (sl) *sl = 0;
  else snprintf(root, sizeof root, ".");
  int n_clip = 0, n_same = 0, n_text_same = 0, n_off_same = 0, n_taudio = 0;
  long e_c = 0, e_t = 0, e_o = 0, nw = 0;
  double audio_s = 0, run_s = 0, worst_mel = 0, worst_h = 0, worst_cos = 1;
  for (char* line = man; line && *line;) {
    char* e = strchr(line, '\n');
    if (e) *e = 0;
    if (!*line) {
      line = e ? e + 1 : NULL;
      continue;
    }
    arc_json* row = arc_json_parse(line, strlen(line));
    const char* uid = arc_json_str(arc_json_get(row, "uid"), "?");
    snprintf(path, sizeof path, "%s/%s", root, arc_json_str(arc_json_get(row, "wav"), ""));
    size_t n = 0;
    int rate = 0;
    float* pcm = wav_read(path, &n, &rate);
    if (!pcm || rate != 16000) {
      fprintf(stderr, "%s: cannot read (16 kHz WAV expected)\n", path);
      return 1;
    }
    double t1 = now();
    arc_at2_hyp* h = arc_at2_asr_run(a, pcm, n);
    double dt = now() - t1;
    if (!h) {
      fprintf(stderr, "%s: %s\n", uid, arc_geterr());
      return 1;
    }
    n_clip++;
    if (n_clip > 1) {   /* the first clip = warm-up (ONNX Runtime first-run costs), not in the RTFx */
      audio_s += n / 16000.0;
      run_s += dt;
    }
    const char* gold = arc_json_str(arc_json_get(row, "ref"), "");
    wer_add(gold, h->text, &e_c, &nw);
    if (wer_only) {
      printf("%s T=%d rtfx=%.2f | %s\n", uid, h->T, (n / 16000.0) / dt, h->text);
    } else {
      /* the reference row */
      arc_json* rr = NULL;
      char key[256];
      snprintf(key, sizeof key, "\"uid\": \"%s\"", uid);
      char* at = strstr(refs, key);
      if (at) {
        char* ls = at;
        while (ls > refs && ls[-1] != '\n') ls--;
        char* le = strchr(ls, '\n');
        rr = arc_json_parse(ls, le ? (size_t)(le - ls) : strlen(ls));
      }
      if (!rr) {
        fprintf(stderr, "%s: not in the reference\n", uid);
        return 1;
      }
      const char* rtext = arc_json_str(arc_json_get(rr, "text"), "");
      long n_dummy = 0;
      wer_add(gold, rtext, &e_t, &n_dummy);
      /* the full-sequence (offline) pass's transcript: the streamed one should lose no words against it */
      const char* otext = arc_json_str(arc_json_get(rr, "text_offline"), NULL);
      int osame = otext && !strcmp(otext, h->text);
      if (otext) wer_add(gold, otext, &e_o, &n_dummy);
      n_off_same += osame;
      n_taudio += (int)arc_json_num(arc_json_get(rr, "T_audio"), -1) == h->T_audio;
      const arc_json* ids = arc_json_get(rr, "ids");
      int same = 1, k = 0;
      for (; arc_json_at(ids, k); ++k)
        if (k >= h->n_tok || (int)arc_json_num(arc_json_at(ids, k), -1) != h->ids[k]) same = 0;
      if (k != h->n_tok) same = 0;
      const arc_json* frs = arc_json_get(rr, "frames");
      for (int q = 0; same && q < k; ++q)
        if ((int)arc_json_num(arc_json_at(frs, q), -1) != h->frames[q]) same = 0;
      int tsame = !strcmp(rtext, h->text);
      n_same += same;
      n_text_same += tsame;
      int rT = (int)arc_json_num(arc_json_get(rr, "T"), -1), rF = (int)arc_json_num(arc_json_get(rr, "F"), -1);
      snprintf(path, sizeof path, "%s/%s.npz", argv[4], uid);
      double mm = -1, mc = 0, hm = -1, hc = 0;
      if (rF == h->n_mel) {
        float* rm = malloc(sizeof(float) * (size_t)rF * nm);
        if (arc_npz_f32(path, "mel.npy", rm, rF * nm) == rF * nm) cmp(rm, h->mel, (long)rF * nm, &mm, &mc);
        free(rm);
      }
      if (rT == h->T && rT > 0) {
        float* rh = malloc(sizeof(float) * (size_t)rT * D);
        if (arc_npz_f32(path, "H.npy", rh, rT * D) == rT * D) cmp(rh, h->H, (long)rT * D, &hm, &hc);
        free(rh);
      }
      if (mm > worst_mel) worst_mel = mm;
      if (hm > worst_h) worst_h = hm;
      if (hc < worst_cos && hm >= 0) worst_cos = hc;
      printf("%s F=%d/%d T=%d/%d T_audio=%d mel_maxabs=%.2e H_maxabs=%.2e H_cos=%.7f pieces=%s text=%s offline=%s rtfx=%.2f\n",
             uid, h->n_mel, rF, h->T, rT, h->T_audio, mm, hm, hc, same ? "same" : "DIFF", tsame ? "same" : "DIFF",
             osame ? "same" : "DIFF", (n / 16000.0) / dt);
      if (!tsame) printf("   torch: %s\n   libarc: %s\n", rtext, h->text);
      if (otext && !osame) printf("   offline: %s\n   libarc:  %s\n", otext, h->text);
      arc_json_free(rr);
    }
    arc_at2_hyp_free(h);
    free(pcm);
    arc_json_free(row);
    line = e ? e + 1 : NULL;
  }
  printf("{\"lookahead\": \"%s\", \"clips\": %d, \"audio_s\": %.1f, \"threads\": %d, \"load_s\": %.2f, \"rtfx\": %.3f, "
         "\"wer_libarc\": %.4f",
         argv[2], n_clip, audio_s, threads, t_load, audio_s / run_s, nw ? (double)e_c / nw : 0.0);
  if (!wer_only)
    printf(", \"wer_torch\": %.4f, \"wer_offline\": %.4f, \"pieces_same\": %d, \"text_same\": %d, \"text_same_as_offline\": %d, "
           "\"T_audio_same\": %d, \"mel_maxabs\": %.3e, \"H_maxabs\": %.3e, \"H_cos_min\": %.7f",
           nw ? (double)e_t / nw : 0.0, nw ? (double)e_o / nw : 0.0, n_same, n_text_same, n_off_same, n_taudio, worst_mel,
           worst_h, worst_cos);
  printf("}\n");
  arc_at2_asr_destroy(a);
  arc_free(refs);
  arc_free(man);
  return wer_only || n_same == n_clip ? 0 : 1;
}
