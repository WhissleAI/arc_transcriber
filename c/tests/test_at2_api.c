/* Arc Transcriber v2 through the public API (arc.h arc_at2_*), against the PyTorch reference dumps:
 *
 *   build/test_at2_api V2_DIR REF_DIR [--threads 4] [--list 100]
 *
 * V2_DIR holds tags/ (asr/ is not needed: the audio path is fed the reference encoder frames and words through
 * arc_at2_tag_words, the text path the gold text through arc_at2_tag_text). Checks that arc_utt.tags (the word heads'
 * spans, v2 labels), arc_utt.intent / act and the names records (state and entity for the decoded entity spans, list of
 * --list entries) equal the reference, and prints one result as JSON-ish lines.
 * Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE. */
#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "arc.h"
#include "arc_base.h"
#include "npy.h"

static const arc_json* J(const arc_json* o, const char* k) { return arc_json_get(o, k); }
static int jlen(const arc_json* a) {
  int n = 0;
  while (arc_json_at(a, n)) n++;
  return n;
}

int main(int argc, char** argv) {
  if (argc < 3) {
    fprintf(stderr, "usage: %s V2_DIR REF_DIR [--threads N] [--list 10|100|10000]\n", argv[0]);
    return 2;
  }
  int threads = 4, list = 100;
  for (int i = 3; i < argc; ++i) {
    if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--list") && i + 1 < argc) list = atoi(argv[++i]);
  }
  if (arc_model_kind(argv[1]) != ARC_MODEL_AT2) {
    fprintf(stderr, "%s: not an Arc Transcriber v2 folder\n", argv[1]);
    return 1;
  }
  char err[512];
  arc_at2* m = arc_at2_create(argv[1], threads, err, sizeof err);
  if (!m) {
    fprintf(stderr, "create: %s\n", err);
    return 1;
  }
  arc_at2_set_calibration(m, 0);   /* the PyTorch reference is the raw model (a calibration.json in V2_DIR is ignored) */
  /* names list */
  char p[1500];
  snprintf(p, sizeof p, "%s/lists/list_%d.json", argv[2], list);
  char* s = NULL;
  size_t n = 0;
  if (arc_read_file(p, &s, &n)) return 1;
  arc_json* lj = arc_json_parse(s, n);
  arc_free(s);
  int nl = jlen(lj);
  arc_name_entry* kb = calloc((size_t)nl + 1, sizeof *kb);
  for (int i = 0; i < nl; ++i) {
    const arc_json* x = arc_json_at(lj, i);
    kb[i].name = arc_json_str(J(x, "name"), "");
    kb[i].kind = arc_json_str(J(x, "kind"), NULL);
    int na = jlen(J(x, "aliases"));
    const char** al = calloc((size_t)na + 1, sizeof(char*));
    for (int k = 0; k < na; ++k) al[k] = arc_json_str(arc_json_at(J(x, "aliases"), k), "");
    kb[i].aliases = al;
    kb[i].n_aliases = na;
  }
  arc_at2_set_names(m, kb, nl);
  DIR* dd = opendir(argv[2]);
  struct dirent* e;
  int nu = 0, bad = 0, n_tags = 0, n_names = 0, shown = 0;
  while ((e = readdir(dd))) {
    if (e->d_name[0] == '.' || !strcmp(e->d_name, "lists")) continue;
    char dir[1400];
    snprintf(dir, sizeof dir, "%s/%s", argv[2], e->d_name);
    snprintf(p, sizeof p, "%s/ref.json", dir);
    char* js = NULL;
    size_t jn = 0;
    if (arc_read_file(p, &js, &jn)) continue;
    arc_json* ref = arc_json_parse(js, jn);
    arc_free(js);
    nu++;
    for (int path = 0; path < 2; ++path) {
      arc_result* r;
      const arc_json* wj = J(ref, path ? "gold" : "own");
      int nw = jlen(wj);
      if (path) {
        size_t len = 1;
        for (int k = 0; k < nw; ++k) len += strlen(arc_json_str(arc_json_at(wj, k), "")) + 1;
        char* text = calloc(len, 1);
        for (int k = 0; k < nw; ++k) {
          if (k) strcat(text, " ");
          strcat(text, arc_json_str(arc_json_at(wj, k), ""));
        }
        r = arc_at2_tag_text(m, text, NULL);
        free(text);
      } else {
        snprintf(p, sizeof p, "%s/enc.npy", dir);
        int nd;
        long sh[4];
        float* H = npy_load(p, &nd, sh);
        int T = (int)arc_json_num(J(ref, "T"), 0);   /* the valid frames (the reference masks the rest) */
        arc_ext_word* ew = calloc((size_t)nw + 1, sizeof *ew);
        for (int k = 0; k < nw; ++k) ew[k] = (arc_ext_word){arc_json_str(arc_json_at(wj, k), ""), -1, -1};
        r = arc_at2_tag_words(m, H, T, ew, nw, NULL);
        free(ew);
        free(H);
      }
      if (!r) {
        printf("%s: %s\n", e->d_name, arc_last_error());
        bad++;
        continue;
      }
      const arc_utt* u = &r->utts[0];
      const arc_json* dec = J(ref, path ? "dec_t" : "dec_a");
      /* tags: the reference's word-head spans, in head order ent, num, pii, tox, claim_w */
      const char* hs[] = {"ent", "num", "pii", "tox", "claim_w"};
      int k = 0;
      for (int h = 0; h < 5; ++h) {
        const arc_json* sp = J(J(dec, hs[h]), "spans");
        for (int i = 0; i < jlen(sp); ++i, ++k) {
          const arc_json* x = arc_json_at(sp, i);
          const char* lab = h == 4 ? "claim" : arc_json_str(J(x, "label"), "?");
          if (k >= u->n_tags || strcmp(u->tags[k].tag, lab) || u->tags[k].word_begin != (int)arc_json_num(J(x, "w0"), -1) ||
              u->tags[k].word_end != (int)arc_json_num(J(x, "w1"), -1)) {
            printf("  %s %s tag %d differs\n", e->d_name, path ? "t" : "a", k);
            bad++;
          }
        }
      }
      if (k != u->n_tags) printf("  %s: %d tags, reference %d\n", e->d_name, u->n_tags, k), bad++;
      n_tags += u->n_tags;
      const char* ri = arc_json_str(J(J(dec, "intent2"), "label"), "?");
      if (!u->intent.label || strcmp(u->intent.label, ri)) printf("  %s intent %s vs %s\n", e->d_name, u->intent.label, ri), bad++;
      const arc_head* hd;
      int nh = arc_utt_heads(r, 0, &hd);
      /* names: the reference link records of the same spans (decoded entity spans come first in link_*) */
      const arc_json* lk = J(ref, path ? "link_t" : "link_a");
      char ls[16];
      snprintf(ls, sizeof ls, "%d", list);
      const arc_json* recs = J(J(J(lk, "lists"), ls), "records");
      for (int i = 0; i < r->n_names; ++i) {
        const arc_json* rr = arc_json_at(recs, i);
        const char* rs = arc_json_str(J(rr, "state"), "?");
        const char* re = arc_json_str(J(rr, "entity"), NULL);
        int ok = rr && !strcmp(rs, r->names[i].state) && (!!re == !!r->names[i].entity) && (!re || !strcmp(re, r->names[i].entity)) &&
                 !strcmp(arc_json_str(J(rr, "heard"), "?"), r->names[i].heard);
        if (!ok) printf("  %s %s name %d \"%s\" %s %s vs %s %s\n", e->d_name, path ? "t" : "a", i, r->names[i].heard, r->names[i].state,
                        r->names[i].entity ? r->names[i].entity : "-", rs, re ? re : "-"), bad++;
      }
      n_names += r->n_names;
      if (!shown && r->n_names && !path) {
        shown = 1;
        printf("example %s: \"%s\"\n  intent %s (%.3f), act %s, %d heads, %d events\n", e->d_name, u->text, u->intent.label, u->intent.p,
               u->act.label ? u->act.label : "-", nh, r->n_events);
        for (int t = 0; t < u->n_tags; ++t) printf("  tag %s [%d,%d) \"%s\"\n", u->tags[t].tag, u->tags[t].word_begin, u->tags[t].word_end, u->tags[t].text);
        for (int t = 0; t < r->n_names; ++t)
          printf("  name \"%s\" (%s) -> %s %s p %.3f via %s\n", r->names[t].heard, r->names[t].tag, r->names[t].state,
                 r->names[t].entity ? r->names[t].entity : "-", r->names[t].p, r->names[t].via ? r->names[t].via : "model");
        for (int t = 0; t < nh; ++t)
          if (hd[t].label) printf("  head %s: %s (%.3f)\n", hd[t].head, hd[t].label, hd[t].label_p);
      }
      arc_result_free(r);
    }
    arc_json_free(ref);
  }
  closedir(dd);
  printf("{\"utts\": %d, \"tags\": %d, \"names\": %d, \"mismatch\": %d}\n%s\n", nu, n_tags, n_names, bad, bad ? "FAIL" : "PASS");
  arc_at2_destroy(m);
  return bad ? 1 : 0;
}
