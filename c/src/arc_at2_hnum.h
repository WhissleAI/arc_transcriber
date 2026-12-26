/* Numbers through the Arc Transcriber v2 Hindi head (arc_at2_hindi_config.num_placeholders):
 *   1. every number of the English words is found (arc_at2_number_spans, below);
 *   2. each (up to 4 per pass) becomes a marker word ($ £ € ¥, keeping the outer punctuation); the tag layer runs again on
 *      the rewritten words and the Hindi decoder must emit every marker exactly once (arc_at2_hindi_input.need);
 *   3. each marker in the output is replaced by the number: written digits as written, spoken ones as digits, lakh / crore
 *      for large scales;
 *   4. the numbers of both lines are compared (arc_at2_number_check); if they differ there is no Hindi.
 * arc_at2_number_runs / arc_at2_num_rewrite are the 1.8.3 rule: only runs that the tag layer's num head marks.
 * Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE. */
#ifndef ARC_AT2_HNUM_H
#define ARC_AT2_HNUM_H

#define ARC_AT2_NUM_MARKERS 4

typedef struct {
  int i0, i1;      /* words [i0, i1) */
  char s[64];      /* the value as written ("2500", "1.5", "8:30") */
  double v;
  int big;         /* a thousand-or-larger scale word was spoken */
  int parts;       /* numbers said one after another ("nineteen ninety five": 2; digit by digit: one each); -1: with a scale */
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

/* Every number of the English, digit for digit (hindi_final, 1.8.4): written digits as written ("555-015-2601", "$1,250",
 * "10:30"); three or more digits said one by one ("five five five, oh one double two": 555, 0122), whatever the num head
 * says; spoken numbers of 10 and more; all = 1: also those below 10 and ordinals from the third. "one" alone is no number. */
typedef struct {
  int i0, i1;         /* words [i0, i1) */
  int lead;           /* bytes of word i0 before the number, and what follows it in word i1 - 1: both stay outside the marker */
  const char* tail;
  char* text;         /* as it stands in the Hindi (arc_malloc'd) */
} arc_at2_numspan;
/* gate: as above, used for clock times only. The count (only cap written) */
int arc_at2_number_spans(const char* const* words, int n, const char* const* gate, int n_gate, int all, arc_at2_numspan* out, int cap);
/* the words with span k (< ARC_AT2_NUM_MARKERS) as marker k; arc_at2_words_free */
char** arc_at2_number_mark(const char* const* words, int n, const arc_at2_numspan* sp, int nsp, int* n_out);
/* any number, digit or number word at all */
int arc_at2_number_words(const char* const* words, int n);
/* the last word belongs to a number that may still go on */
int arc_at2_number_open(const char* const* words, int n);
/* hi: the Hindi with marker k as the two bytes 1, 'A' + k. 1: every marker is there once, every other number of the Hindi is
 * in the English, and every small number of the English that was not marked (2 to 9, third to tenth) is in the Hindi */
int arc_at2_number_check(const char* hi, const char* const* words, int n, const arc_at2_numspan* sp, int nsp);

#endif
