/* The Hindi head through the public API (arc_at2_set_hindi + arc_at2_tag_text / arc_at2_tag_words -> arc_utt_hindi),
 * with and without number placeholders, against the PyTorch references (index jsonl: words, greedy, beam4, ph_greedy,
 * ph_beam4; text rows, or audio rows with "uid" whose streamed H comes from the ASR reference dumps):
 *   build/nft2/test_at2_hindi_api V2_DIR INDEX.jsonl [--asr-ref ASR_REF_DIR] [--threads 4] [--int8] [--max N]
 * V2_DIR holds tags/ and hindi/. Prints each mismatch; exit 0 when all four decodes (base / placeholders, greedy /
 * beam 4) equal the reference on every row.
 * Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "arc.h"
#include "arc_base.h"
#include "arc_nft2.h"

static int jlen(const arc_json* a) {
  int n = 0;
  while (arc_json_at(a, n)) n++;
  return n;
}

int main(int argc, char** argv) {
  if (argc < 3) {
    fprintf(stderr, "usage: %s V2_DIR INDEX.jsonl [--asr-ref DIR] [--threads N] [--int8] [--max N]\n", argv[0]);
    return 2;
  }
  const char* asr_ref = NULL;
  int threads = 4, int8 = 0, maxn = 1 << 30;
  for (int i = 3; i < argc; ++i) {
    if (!strcmp(argv[i], "--asr-ref") && i + 1 < argc) asr_ref = argv[++i];
    else if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--int8")) int8 = 1;
    else if (!strcmp(argv[i], "--max") && i + 1 < argc) maxn = atoi(argv[++i]);
  }
  char err[1024];
  arc_at2* m = arc_at2_create(argv[1], threads, err, sizeof err);
  if (!m) {
    fprintf(stderr, "create: %s\n", err);
    return 1;
  }
  arc_at2_set_calibration(m, 0);   /* the PyTorch reference is the raw model (a calibration.json in V2_DIR is ignored) */
  char* idx = NULL;
  size_t idx_n = 0;
  if (arc_read_file(argv[2], &idx, &idx_n)) {
    fprintf(stderr, "%s: %s\n", argv[2], arc_geterr());
    return 1;
  }
  /* the ASR reference rows (T_audio, T) by uid */
  char* asr = NULL;
  size_t asr_n = 0;
  if (asr_ref) {
    char p[2048];
    snprintf(p, sizeof p, "%s/asr_ref.jsonl", asr_ref);
    if (arc_read_file(p, &asr, &asr_n)) {
      fprintf(stderr, "%s: %s\n", p, arc_geterr());
      return 1;
    }
  }
  const char* keys[4] = {"greedy", "beam4", "ph_greedy", "ph_beam4"};
  int bad_total = 0;
  for (int c = 0; c < 4; ++c) {
    arc_at2_hindi_config hc;
    arc_at2_hindi_config_default(&hc);
    hc.threads = threads;
    hc.int8 = int8;
    hc.beam = c % 2 ? 4 : 1;
    hc.num_placeholders = c >= 2;
    if (arc_at2_set_hindi(m, 1, &hc, err, sizeof err)) {
      fprintf(stderr, "hindi: %s\n", err);
      return 1;
    }
    int rows = 0, same = 0;
    double t0 = arc_time_ms();
    char* buf = arc_strdup(idx);
    for (char* line = buf; line && *line && rows < maxn;) {
      char* e = strchr(line, '\n');
      if (e) *e = 0;
      arc_json* r = *line ? arc_json_parse(line, strlen(line)) : NULL;
      line = e ? e + 1 : NULL;
      if (!r) continue;
      const char* words = arc_json_str(arc_json_get(r, "words"), "");
      const char* want = arc_json_str(arc_json_get(r, keys[c]), "");
      const char* uid = arc_json_str(arc_json_get(r, "uid"), NULL);
      arc_result* res = NULL;
      if (uid && asr) {   /* audio row: streamed H[:T_audio] + the ASR words */
        char key[300];
        snprintf(key, sizeof key, "\"uid\": \"%s\"", uid);
        char* at = strstr(asr, key);
        if (!at) {
          fprintf(stderr, "%s: not in the ASR reference\n", uid);
          return 1;
        }
        char* ls = at;
        while (ls > asr && ls[-1] != '\n') ls--;
        char* le = strchr(ls, '\n');
        arc_json* ar = arc_json_parse(ls, le ? (size_t)(le - ls) : strlen(ls));
        int T = (int)arc_json_num(arc_json_get(ar, "T"), 0), Ta = (int)arc_json_num(arc_json_get(ar, "T_audio"), T);
        float* H = malloc(sizeof(float) * (size_t)(T > 0 ? T : 1) * 1024);
        char p[2048];
        snprintf(p, sizeof p, "%s/%s.npz", asr_ref, uid);
        if (arc_npz_f32(p, "H.npy", H, T * 1024) != T * 1024) {
          fprintf(stderr, "%s: no H\n", p);
          return 1;
        }
        const arc_json* ws = arc_json_get(ar, "words");
        int nw = jlen(ws);
        if (nw > 200) nw = 200;
        arc_ext_word* ew = malloc(sizeof(arc_ext_word) * (size_t)(nw + 1));
        for (int i = 0; i < nw; ++i) {
          const arc_json* w = arc_json_at(ws, i);
          ew[i] = (arc_ext_word){arc_json_str(arc_json_get(w, "text"), ""), (float)arc_json_num(arc_json_get(w, "start"), 0),
                                 (float)arc_json_num(arc_json_get(w, "end"), 0)};
        }
        res = arc_at2_tag_words(m, H, Ta < T ? Ta : T, ew, nw, NULL);
        free(ew);
        free(H);
        arc_json_free(ar);
      } else
        res = arc_at2_tag_text(m, words, NULL);
      const char* got = res ? arc_utt_hindi(res, 0) : NULL;
      int ok = got && !strcmp(got, want);
      same += ok;
      rows++;
      if (!ok)
        printf("  %s %s\n    torch : %s\n    libarc: %s\n", arc_json_str(arc_json_get(r, "key"), "?"), keys[c], want,
               got ? got : "(null)");
      arc_result_free(res);
      arc_json_free(r);
    }
    arc_free(buf);
    printf("%s: %d / %d identical, %.1f ms / row\n", keys[c], same, rows, (arc_time_ms() - t0) / (rows ? rows : 1));
    bad_total += rows - same;
  }
  arc_at2_destroy(m);
  arc_free(idx);
  arc_free(asr);
  printf("%s\n", bad_total ? "FAIL" : "PASS");
  return bad_total ? 1 : 0;
}
