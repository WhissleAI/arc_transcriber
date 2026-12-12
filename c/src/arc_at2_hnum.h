/* Number placeholders for the Arc Transcriber v2 Hindi head (arc_at2_hindi_config.num_placeholders):
 *   1. spoken-number runs in the English words ("two thousand five hundred", "one point five billion", "eight thirty"
 *      tagged as a clock time), kept when the tag layer's num head marks one of their words, value >= 10 or decimal,
 *      not followed by an ordinal;
 *   2. each run (up to 4) becomes a marker word ($ £ € ¥, keeping the run's outer punctuation); the tag layer runs again
 *      on the rewritten words and the Hindi decoder must emit every marker exactly once (arc_at2_hindi_input.need);
 *   3. each marker in the output is replaced by the number as Hindi text: digits, lakh / crore for large scales.
 * Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE. */
#ifndef ARC_AT2_HNUM_H
#define ARC_AT2_HNUM_H

#define ARC_AT2_NUM_MARKERS 4

typedef struct {
  int i0, i1;      /* words [i0, i1) */
  char s[64];      /* the value as written ("2500", "1.5", "8:30") */
  double v;
  int big;         /* a thousand-or-larger scale word was spoken */
} arc_at2_numrun;

/* gate: per word the num head's label ("" / NULL = no number), n_gate entries; NULL = ungated. Returns the run count
 * (only cap written). */
int arc_at2_number_runs(const char* const* words, int n, const char* const* gate, int n_gate, arc_at2_numrun* out,
                        int cap);
/* the restore text of one run (arc_malloc'd) */
char* arc_at2_hindi_number(const char* s, double v, int big);
/* words -> *out (n_out words, arc_at2_words_free), restore[k] = marker k's text (arc_malloc'd) for k < return value */
int arc_at2_num_rewrite(const char* const* words, int n, const char* const* gate, int n_gate, char*** out, int* n_out,
                        char** restore);
void arc_at2_words_free(char** w, int n);

#endif
