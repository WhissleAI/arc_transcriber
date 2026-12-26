/* Several threads that use the names linker's and the list search's tables for the first time at the same moment: all get the answers
 * of a single thread. Run it under -fsanitize=thread too: make tsan. No model needed: build/test_at2_threads
 * Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE. */
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <string.h>

#include "arc_at2_link.h"
#include "arc_at2_search.h"
#include "arc_base.h"

enum { THREADS = 8, WORDS = 12, VALS = WORDS * WORDS * 17 + WORDS * 2 };
static const char* const W[WORDS] = {"metformin", "met four men", "lisinopril", "listen a pill", "atorvastatin", "a tor vast a tin", "the", "call twenty",
                                     "gabapentin", "gab a pen tin", "omeprazole", "oh my prazole"};
static atomic_int waiting;
static double got[THREADS + 1][VALS];

static void* run(void* arg) {
  double* o = arg;
  atomic_fetch_sub(&waiting, 1);
  while (atomic_load(&waiting) > 0) {}
  int k = 0;
  char* key[WORDS];
  for (int i = 0; i < WORDS; ++i) key[i] = arc_at2_sound_key(W[i]);
  for (int i = 0; i < WORDS; ++i)
    for (int j = 0; j < WORDS; ++j) {
      float f[15];
      o[k++] = arc_at2_search_sim(W[i], W[j]);
      o[k++] = arc_at2_sound_sim(W[i], W[j]);
      arc_at2_str_feats(W[i], W[j], f);
      for (int q = 0; q < 15; ++q) o[k++] = f[q];
    }
  for (int i = 0; i < WORDS; ++i) {
    int* ids;
    int n = arc_at2_ngram_ids(W[i], &ids);
    double s = 0;
    for (int q = 0; q < n; ++q) s = s * 31 + ids[q], s -= (double)(long long)(s / 1e9) * 1e9;
    arc_free(ids);
    o[k++] = s;
    o[k++] = arc_at2_only_function_words(W[i]);
    arc_free(key[i]);
  }
  return NULL;
}

int main(void) {
  pthread_t t[THREADS];
  atomic_store(&waiting, THREADS);
  for (int i = 0; i < THREADS; ++i) pthread_create(&t[i], NULL, run, got[i]);
  for (int i = 0; i < THREADS; ++i) pthread_join(t[i], NULL);
  atomic_store(&waiting, 1);
  run(got[THREADS]);
  int bad = 0;
  for (int i = 0; i < THREADS; ++i) bad += memcmp(got[i], got[THREADS], sizeof got[0]) != 0;
  /* the tables are what they should be: a name sounds like itself, and like its misheard form more than like another */
  bad += arc_at2_search_sim(W[0], W[0]) != 1 || arc_at2_search_sim(W[0], W[1]) <= arc_at2_search_sim(W[0], W[2]);
  printf("test_at2_threads: %s\n", bad ? "FAILED" : "8 threads, same answers");
  return bad != 0;
}
