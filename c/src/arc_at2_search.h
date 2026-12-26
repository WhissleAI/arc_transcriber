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

/* 0..1, how alike two spoken forms sound to the search (arc_at2_sound_sim, faster) */
float arc_at2_search_sim(const char* key, const char* other);

/* The rule. A linker file may carry its own (metadata "names_rule", JSON with these names; what is missing stays at the
 * built-in value); metadata "names_search" = "1": the package was fitted for the search, so it is on unless turned off. */
typedef struct {
  float s50, slope, s_min, s_max;   /* the sound score an offer needs: s50 + slope log10(n / 50), within s_min .. s_max */
  float p_link, p_nil, lead;        /* link: confidence, "not in the list" below, lead over the second entry */
  float p_unsure;                   /* unsure from here */
  int tagged;                       /* 1: a tagged name no entry sounds like may still link */
  int short_n;                      /* lists up to this size ... */
  float short_lead;                 /* ... need this lead */
  int whole_n;                      /* lists above this size: the words must sound like the whole entry (or alias), ... */
  float whole_sim;                  /* ... at least this much; a part of it ("sugar" for "invert sugar") only suggests */
  int max_n;                        /* above this size nothing is linked, only unsure (not tested enough) */
  int on;
} arc_at2_rule;
arc_at2_rule arc_at2_rule_read(const char* json, const char* on);   /* either may be NULL */

/* The sound score an offer needs with a list of n entries. */
float arc_at2_search_floor(const arc_at2_rule* r, int n);

/* how much heard (spoken form) sounds like the entry's whole name or one of its aliases, 0..1 */
float arc_at2_list_whole(const arc_at2_list* x, int entry, const char* heard);

typedef struct {
  int a, b, tagged;   /* the words; tagged: also a tagged name */
  float sim;          /* -1: a tagged name no entry sounds like */
  arc_at2_state state;
  int entry;          /* linked, or unsure: the best entry */
  float p;
  float whole;        /* how much the words sound like the whole best entry (lists above whole_n) */
} arc_at2_find;
/* spans: the offers then the tagged spans that are no offer ([S], sim -1); res: the linker's answer for each. The kept
 * finds (linked or unsure) in word order, none overlapping; returns the count, out[S]. */
int arc_at2_search_decide(const arc_at2_rule* r, const arc_at2_find* spans, const arc_at2_link_res* res, int S, int list_n,
                          arc_at2_find* out);
#endif
