/* The sound check behind arc_at2_set_listen: the plain transcript stays as it is; from a second one, decoded with
 * the list, whole listed names become links beside the plain words, only where these sound enough like them.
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

/* b, h: spoken tokens (arc_at2_spoken, split at spaces) without / with the list. Returns the count, *out malloc'd, in order
 * of h. same: also the listed names both transcripts hold (sim 1). */
int arc_at2_listen_takes(char* const* b, int nb, char* const* h, int nh, char* const* keys, int nk, double th, int same, arc_listen_take** out);

typedef struct {
  int a, b;      /* the plain words [a, b) that were heard */
  int name;      /* the listed name (index into names) */
  float sim;     /* how alike they sound */
  float second;  /* the closest other entry */
} arc_listen_link;
/* The same for words as written: whole words only. entry[i]: the list entry names[i] belongs to. *out malloc'd. */
int arc_at2_listen_links(const arc_ext_word* b, int nb, const arc_ext_word* h, int nh, char* const* names, const int* entry, int n,
                         double th, arc_listen_link** out);
#endif
