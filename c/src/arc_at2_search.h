/* Looking for the list in the words themselves: every run of 1 to 5 words that sounds like a list entry is offered to the
 * names linker, tagged as a name or not, and a strict rule decides (arc_at2_set_names_search).
 * Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE. */
#ifndef ARC_AT2_SEARCH_H
#define ARC_AT2_SEARCH_H
#include "arc_at2_link.h"

typedef struct {
  int a, b;     /* words [a, b) */
  int entry;    /* the list entry that sounds closest */
  float sim;    /* how close, 0..1 */
} arc_at2_offer;

/* The offers of one utterance in word order, none overlapping (closest first, then fewer words). *out malloc'd. */
int arc_at2_list_offers(const arc_at2_list* x, const char* const* words, int W, arc_at2_offer** out);

/* The sound score an offer needs with a list of n entries. */
float arc_at2_search_floor(int n);

typedef struct {
  int a, b, tagged;   /* the words; tagged: also a tagged name */
  float sim;          /* -1: a tagged name no entry sounds like */
  arc_at2_state state;
  int entry;          /* linked, or unsure: the best entry */
  float p;
} arc_at2_find;
/* spans: the offers then the tagged spans that are no offer ([S], sim -1); res: the linker's answer for each. The kept
 * finds (linked or unsure) in word order, none overlapping; returns the count, out[S]. */
int arc_at2_search_decide(const arc_at2_find* spans, const arc_at2_link_res* res, int S, int list_n, arc_at2_find* out);
#endif
