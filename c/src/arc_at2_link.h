/* Arc Transcriber v2 names-list linker in C: for each tagged mention (a word span), the matching entry of an app's names
 * list (up to 10k entries, name + kind + aliases), "not_in_list", or "abstain". A bi-encoder (hashed character /
 * phonetic n-gram bag over the spoken form + the trunk's word states over the span) scores the whole list in one pass,
 * a small reranker over the top 32 adds string and sound-alike features and a not-in-list logit; then the list check
 * (exact name / alias / unique partial name) and the string snap, as the runtime's names output does.
 * Weights: MODEL/tags/linker.safetensors (tools/export_at2_tags.py). Text rules: spoken form = lower case, digits
 * spoken, '-' as a space, apostrophes kept, a final possessive 's dropped, other characters dropped (exact for ASCII).
 * Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE. */
#ifndef ARC_AT2_LINK_H
#define ARC_AT2_LINK_H

#include "arc.h"
#include "arc_base.h"

typedef struct arc_at2_linker arc_at2_linker;
typedef struct arc_at2_list arc_at2_list;

arc_at2_linker* arc_at2_linker_load(const char* dir, const char* file);   /* MODEL/tags, file NULL: linker.safetensors; NULL + arc_seterr */
const char* arc_at2_linker_meta(const arc_at2_linker* l, const char* key);   /* a metadata value of linker.safetensors, or NULL */
void arc_at2_linker_free(arc_at2_linker* l);
void arc_at2_linker_thresholds(const arc_at2_linker* l, float* t_link, float* t_nil);

/* One names list, encoded once (keep it while the list is unchanged). Entries are copied. */
arc_at2_list* arc_at2_list_new(arc_at2_linker* l, arc_pool* pool, const arc_name_entry* names, int n);
void arc_at2_list_free(arc_at2_list* x);
int arc_at2_list_size(const arc_at2_list* x);
const char* arc_at2_list_name(const arc_at2_list* x, int i);
int arc_at2_list_rows(const arc_at2_list* x);
const char* arc_at2_list_key(const arc_at2_list* x, int row);   /* a name's or alias's spoken form */
int arc_at2_list_entry(const arc_at2_list* x, int row);
const float* arc_at2_list_emb(const arc_at2_list* x);   /* [rows, 256] the encoded names / aliases */

#define ARC_AT2_K 32
typedef struct {
  int n_cand;                   /* min(32, list size) */
  int cand[ARC_AT2_K];          /* entries, most likely first */
  float cand_p[ARC_AT2_K];
  float p_not_in_list;
  int n_bi;                     /* the bi-encoder's top 5 */
  int bi[5];
  float bi_score[5];
  float q[256];                 /* the mention vector, kind logits (for checks) */
  float kind_logits[16];
} arc_at2_link_res;

/* words [W, 512] the trunk's word states (arc_at2_tag_out rows 1 + T ..), spans [S][2] word ranges [w0, w1),
 * heard[S] the words joined. out[S]. 0 / -1. */
int arc_at2_link_spans(arc_at2_linker* l, arc_pool* pool, const arc_at2_list* x, const float* words, int W, const int (*spans)[2],
                       int S, const char* const* heard, arc_at2_link_res* out);

typedef enum { ARC_AT2_LINKED = 0, ARC_AT2_NOT_IN_LIST = 1, ARC_AT2_ABSTAIN = 2 } arc_at2_state;
const char* arc_at2_state_name(arc_at2_state s);

/* The names record of one mention (decide, then the list check, then the snap). */
typedef struct {
  arc_at2_state state;          /* final */
  int entry;                    /* list index when linked, else -1 */
  float p;                      /* the decision's probability */
  const char* via;              /* "model", "alias", "partial", "snap" */
  arc_at2_state linker_state;   /* the model's own decision */
  float p_not_in_list;
  int n_snap;                   /* string matches, best first */
  int snap[5];
  float snap_score[5];
  float snap_link_score;        /* via snap: the score, else -1 */
} arc_at2_name_rec;
/* snap: 1 to use the string snap (on in the runtime). t_link / t_nil < 0: the model's. */
int arc_at2_names_records(const arc_at2_list* x, const char* const* heard, const arc_at2_link_res* res, int S, float t_link,
                          float t_nil, int snap, arc_at2_name_rec* out);

/* text helpers (exposed for tests) */
char* arc_at2_spoken(const char* text);   /* malloc'd */
char* arc_at2_phon_key(const char* key);  /* malloc'd */
char* arc_at2_trim_key(const char* key);  /* command / function words off both ends; malloc'd */
int arc_at2_ngram_ids(const char* key, int** ids);   /* malloc'd, sorted; returns the count */
double arc_at2_sound_sim(const char* key, const char* other);   /* 0..1, how alike two spoken forms sound */
char* arc_at2_sound_key(const char* key);  /* malloc'd */
int arc_at2_only_function_words(const char* key);   /* every word is a function, command or number word */
void arc_at2_str_feats(const char* heard_key, const char* cand_key, float* out15);

#endif
