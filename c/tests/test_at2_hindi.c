/* The Hindi head (arc_at2_hindi_*) vs PyTorch on reference fixtures (c/tools/dump_at2_hindi.py):
 *   build/nft2/test_at2_hindi <model>/hindi <fixture dir> [--int8 1] [--threads 4] [--beams 1,4] [--max N]
 * fp32: every row's greedy and beam-4 ids and text must equal PyTorch's (exit 1 otherwise); int8: reported only.
 * Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "arc.h"
#include "arc_base.h"
#include "npy.h"

static float* load(const char* dir, const char* key, const char* part, int* rows) {
  char p[4096];
  int nd = 0;
  long sh[4] = {0};
  snprintf(p, sizeof p, "%s/%s.%s.npy", dir, key, part);
  float* d = npy_load(p, &nd, sh);
  *rows = d ? (nd == 1 ? 1 : (int)sh[0]) : 0;
  return d;
}

static int* ints(const arc_json* a, int* n) {
  *n = a && a->type == ARC_JARR ? a->n : 0;
  int* o = malloc(sizeof(int) * (size_t)(*n + 1));
  for (int i = 0; i < *n; ++i) o[i] = (int)arc_json_num(arc_json_at(a, i), 0);
  return o;
}

int main(int argc, char** argv) {
  if (argc < 3) {
    fprintf(stderr, "usage: %s <model>/hindi <fixture dir> [--int8 1] [--threads N] [--beams 1,4] [--max N]\n", argv[0]);
    return 2;
  }
  arc_at2_hindi_config c;
  arc_at2_hindi_config_default(&c);
  const char* beams = "1,4";
  int maxn = 1 << 30;
  for (int i = 3; i + 1 < argc; i += 2) {
    if (!strcmp(argv[i], "--int8")) c.int8 = atoi(argv[i + 1]);
    else if (!strcmp(argv[i], "--threads")) c.threads = atoi(argv[i + 1]);
    else if (!strcmp(argv[i], "--beams")) beams = argv[i + 1];
    else if (!strcmp(argv[i], "--max")) maxn = atoi(argv[i + 1]);
  }
  char err[1024];
  double t0 = arc_time_ms();
  arc_at2_hindi* h = arc_at2_hindi_create(argv[1], &c, err, sizeof err);
  if (!h) {
    fprintf(stderr, "create: %s\n", err);
    return 1;
  }
  printf("loaded in %.0f ms (int8 %d, %d threads)\n", arc_time_ms() - t0, c.int8, c.threads);
  char path[4096];
  snprintf(path, sizeof path, "%s/hindi_ref.jsonl", argv[2]);
  FILE* f = fopen(path, "r");
  if (!f) {
    fprintf(stderr, "%s: cannot open\n", path);
    return 1;
  }
  int bl[8], nb = 0;
  for (const char* p = beams; *p && nb < 8;) {
    bl[nb++] = atoi(p);
    while (*p && *p != ',') p++;
    if (*p) p++;
  }
  int n_rows = 0, same_ids[8] = {0}, same_txt[8] = {0};
  double ms[8] = {0};
  static char line[1 << 20];
  int out[256];
  while (n_rows < maxn && fgets(line, sizeof line, f)) {
    arc_json* j = arc_json_parse(line, strlen(line));
    if (!j) continue;
    const char* key = arc_json_str(arc_json_get(j, "key"), "");
    int nc, nw = 0, na = 0, np_, npw;
    float* cls = load(argv[2], key, "cls", &nc);
    float* words = arc_json_num(arc_json_get(j, "words"), 0) ? load(argv[2], key, "words", &nw) : NULL;
    float* audio = arc_json_num(arc_json_get(j, "audio"), 0) ? load(argv[2], key, "audio", &na) : NULL;
    int* pieces = ints(arc_json_get(j, "pieces"), &np_);
    int* pw = ints(arc_json_get(j, "piece_word"), &npw);
    /* the dump's padding (piece_word -1) is not part of the input */
    int L = 0;
    while (L < np_ && pw[L] >= 0) L++;
    arc_at2_hindi_input in = {cls, words, (int)arc_json_num(arc_json_get(j, "n_words"), 0), pieces, pw, L, audio, na, NULL};
    if (!words) in.n_words = 0;
    for (int b = 0; b < nb; ++b) {
      const char* name = bl[b] == 1 ? "greedy" : "beam4";
      char tname[32];
      snprintf(tname, sizeof tname, "%s_text", name);
      int nref;
      int* ref = ints(arc_json_get(j, name), &nref);
      double t1 = arc_time_ms();
      int n = arc_at2_hindi_translate_ids(h, &in, bl[b], out, 256);
      ms[b] += arc_time_ms() - t1;
      int ok = n == nref && !memcmp(out, ref, sizeof(int) * (size_t)(n < 256 ? n : 256));
      char* txt = arc_at2_hindi_decode(h, out, n < 256 ? n : 256);
      int okt = txt && !strcmp(txt, arc_json_str(arc_json_get(j, tname), ""));
      same_ids[b] += ok;
      same_txt[b] += okt;
      if (!ok || !okt)
        printf("DIFF %s %s ids %s text %s\n  c:     %s\n  torch: %s\n", key, name, ok ? "ok" : "differ", okt ? "ok" : "differ",
               txt ? txt : "(null)", arc_json_str(arc_json_get(j, tname), ""));
      free(txt);
      free(ref);
    }
    n_rows++;
    free(cls);
    free(words);
    free(audio);
    free(pieces);
    free(pw);
    arc_json_free(j);
  }
  fclose(f);
  int fail = 0;
  for (int b = 0; b < nb; ++b) {
    printf("beam %d: %d rows, ids identical %d, text identical %d, %.1f ms / sentence\n", bl[b], n_rows, same_ids[b],
           same_txt[b], n_rows ? ms[b] / n_rows : 0.0);
    fail |= same_ids[b] != n_rows || same_txt[b] != n_rows;
  }
  arc_at2_hindi_free(h);
  if (c.int8) return 0;
  printf(fail ? "FAIL\n" : "PASS\n");
  return fail;
}
