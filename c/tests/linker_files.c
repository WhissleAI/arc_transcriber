/* linker_files PACKAGE COMPONENTS : opens, sets a list, tags a text with the search off and on; run by linker_files.py */
#include "arc.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(int c, char** v) {
  char e[1024] = "";
  arc_at2_config k;
  arc_at2_config_default(&k);
  k.components = c > 2 ? atoi(v[2]) : 0;
  k.threads = 1;
  arc_at2* m = arc_at2_open(v[1], &k, e, sizeof e);
  if (!m) return printf("open FAILED: %s\n", e), 0;
  arc_name_entry n[2];
  memset(n, 0, sizeof n);
  n[0].name = "Pantosec";
  n[1].name = "Karen Smith";
  int a = arc_at2_set_names(m, n, 2);
  printf("open ok | set_names %d %s\n", a, a ? arc_last_error() : "");
#ifndef OLD_LIBARC
  for (int s = 0; s < 3; ++s) {
    if (s) arc_at2_set_names_search(m, s == 1);
#else
  for (int s = 0; s < 1; ++s) {
#endif
    arc_result* r = arc_at2_tag_text(m, "please send pantosec to karen smith today", NULL);
    printf("%s:", s == 0 ? "package" : s == 1 ? "search" : "off");
    if (!r) printf(" %s", arc_last_error());
    for (int i = 0; r && i < r->n_names; ++i) printf(" %s=%s", r->names[i].state, r->names[i].entity ? r->names[i].entity : "-");
    printf("\n");
    arc_result_free(r);
  }
  arc_at2_destroy(m);
  return 0;
}
