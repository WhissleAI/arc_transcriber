/* Number placeholders (arc_at2_hnum.h) against the reference rewrite: JSON lines {words, gate (null or per-word num
 * labels), out (rewritten words), restore (marker texts)}:
 *   build/test_at2_hnum FIXTURE.jsonl
 * Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "arc_at2_hnum.h"
#include "arc_base.h"

static int jlen(const arc_json* a) {
  int n = 0;
  while (arc_json_at(a, n)) n++;
  return n;
}

int main(int argc, char** argv) {
  if (argc < 2) {
    fprintf(stderr, "usage: %s FIXTURE.jsonl\n", argv[0]);
    return 2;
  }
  char* t = NULL;
  size_t tn = 0;
  if (arc_read_file(argv[1], &t, &tn)) {
    fprintf(stderr, "%s: %s\n", argv[1], arc_geterr());
    return 1;
  }
  int rows = 0, bad = 0;
  for (char* line = t; line && *line;) {
    char* e = strchr(line, '\n');
    if (e) *e = 0;
    arc_json* r = *line ? arc_json_parse(line, strlen(line)) : NULL;
    line = e ? e + 1 : NULL;
    if (!r) continue;
    const arc_json *jw = arc_json_get(r, "words"), *jg = arc_json_get(r, "gate"), *jo = arc_json_get(r, "out"),
                   *jr = arc_json_get(r, "restore");
    int n = jlen(jw), ng = jg && jg->type == ARC_JARR ? jlen(jg) : 0;
    const char** w = malloc(sizeof(char*) * (size_t)(n + 1));
    const char** g = malloc(sizeof(char*) * (size_t)(ng + 1));
    for (int i = 0; i < n; ++i) w[i] = arc_json_str(arc_json_at(jw, i), "");
    for (int i = 0; i < ng; ++i) g[i] = arc_json_str(arc_json_at(jg, i), "");
    char** o = NULL;
    char* rst[ARC_AT2_NUM_MARKERS];
    int no = 0;
    int nm = arc_at2_num_rewrite(w, n, ng || (jg && jg->type == ARC_JARR) ? g : NULL, ng, &o, &no, rst);
    int ok = no == jlen(jo) && nm == jlen(jr);
    for (int i = 0; ok && i < no; ++i) ok = !strcmp(o[i], arc_json_str(arc_json_at(jo, i), ""));
    for (int i = 0; ok && i < nm; ++i) ok = !strcmp(rst[i], arc_json_str(arc_json_at(jr, i), ""));
    if (!ok) {
      bad++;
      if (bad <= 20) {
        printf("row %d:\n  words:", rows);
        for (int i = 0; i < n; ++i) printf(" %s", w[i]);
        printf("\n  want:");
        for (int i = 0; i < jlen(jo); ++i) printf(" %s", arc_json_str(arc_json_at(jo, i), ""));
        for (int i = 0; i < jlen(jr); ++i) printf(" [%s]", arc_json_str(arc_json_at(jr, i), ""));
        printf("\n  got: ");
        for (int i = 0; i < no; ++i) printf(" %s", o[i]);
        for (int i = 0; i < nm; ++i) printf(" [%s]", rst[i]);
        printf("\n");
      }
    }
    for (int i = 0; i < nm; ++i) arc_free(rst[i]);
    arc_at2_words_free(o, no);
    free(w);
    free(g);
    arc_json_free(r);
    rows++;
  }
  arc_free(t);
  printf("test_at2_hnum: %d / %d rows identical\n", rows - bad, rows);
  return bad ? 1 : 0;
}
