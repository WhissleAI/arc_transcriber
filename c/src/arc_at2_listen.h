/* The sound check behind arc_at2_set_listen: the plain transcript stays; from the one decoded with the list only whole
 * listed names are taken over, and only where the plain words sound enough like them.
 * Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE. */
#ifndef ARC_AT2_LISTEN_H
#define ARC_AT2_LISTEN_H
#include "arc.h"

typedef struct {
  int s, e;      /* plain tokens [s, e) are replaced ... */
  int x, y;      /* ... by tokens [x, y) of the transcript decoded with the list */
  int key;       /* the listed name */
  double sim;    /* how alike they sound (0..1, less .01 a word) */
} arc_listen_take;

/* b, h: spoken tokens (arc_at2_spoken, split at spaces) without / with the list. Returns the count, *out malloc'd, in order of h. */
int arc_at2_listen_takes(char* const* b, int nb, char* const* h, int nh, char* const* keys, int nk, double th, arc_listen_take** out);
/* The merged words with times, one block (strings included; free with arc_free). names: the list as given. */
arc_ext_word* arc_at2_listen_merge(const arc_ext_word* b, int nb, const arc_ext_word* h, int nh, char* const* names, int n, double th, int* nw);
#endif
