/* Unit tests (no weights) of the Arc Transcriber v2 calibration tables and live display policy (src/arc_at2_live.c):
 * calibration.json parsing per path and head, the thresholded word rule, word-tag hysteresis (threshold, margin, hold),
 * commit behind the live edge, a word whose text changes, and utterance-label gating and hysteresis.
 *   build/test_at2_live
 * Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE. */
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "arc_at2_live.h"

static int fails = 0, checks = 0;
#define CHECK(c)                                                    \
  do {                                                              \
    checks++;                                                       \
    if (!(c)) fails++, fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
  } while (0)
#define NEAR(a, b) (fabs((double)(a) - (double)(b)) < 1e-5)

static void test_parse(void) {
  const char* js =
      "{\"format\":\"arc-at2-calibration\",\"version\":1,"
      "\"stream\":{\"margin\":0.2,\"hold\":3,\"commit_s\":2.5,\"utt_min_words\":5,\"utt_pause_s\":0.6},"
      "\"paths\":{\"audio\":{\"heads\":{"
      "\"ent\":{\"T\":1.25,\"threshold\":0.4},"
      "\"tox\":{\"T\":1.0,\"threshold\":1.01,\"off\":true},"
      "\"safety\":{\"T\":0.5,\"thresholds\":[0.7,1.01]},"
      "\"intent2\":{\"T\":0.9,\"threshold\":0.3},"
      "\"dim\":{\"T\":3.0,\"threshold\":0.5},"
      "\"slurp\":{\"T\":1.0,\"uncalibrated\":true}}},"
      "\"text\":{\"heads\":{\"ent\":{\"T\":0.5}}}}}";
  arc_json* j = arc_json_parse(js, strlen(js));
  CHECK(j && arc_at2_cal_is(j));
  static const char* L3[] = {"<none>", "a", "b"};
  static const char* L2[] = {"x", "y"};
  arc_at2_head H[] = {{"ent", ARC_AT2_WORD, "word", 3, L3, NULL, NULL},   {"tox", ARC_AT2_WORD, "word", 3, L3, NULL, NULL},
                      {"safety", ARC_AT2_MBIN, "mbin", 2, L2, NULL, NULL}, {"intent2", ARC_AT2_CLS, "cls", 2, L2, NULL, NULL},
                      {"dim", ARC_AT2_REG, "reg", 2, L2, NULL, NULL},      {"slurp", ARC_AT2_CLS, "cls", 2, L2, NULL, NULL},
                      {"emo", ARC_AT2_SOFT, "soft", 2, L2, NULL, NULL}};
  int nh = (int)(sizeof H / sizeof *H);
  arc_at2_cal_head* a = arc_at2_cal_heads(j, "audio", H, nh);
  CHECK(NEAR(a[0].T, 1.25) && a[0].thr && NEAR(a[0].thr[1], 0.4) && NEAR(a[0].thr[2], 0.4) && !a[0].off);
  CHECK(a[1].off && a[1].thr && a[1].thr[1] > 1.0f && a[1].thr[2] > 1.0f);
  CHECK(NEAR(a[2].T, 0.5) && a[2].thr && NEAR(a[2].thr[0], 0.7) && a[2].thr[1] > 1.0f);
  CHECK(NEAR(a[3].T, 0.9) && a[3].thr && NEAR(a[3].thr[0], 0.3));
  CHECK(NEAR(a[4].T, 1.0) && !a[4].thr);   /* regression heads are never calibrated */
  CHECK(NEAR(a[5].T, 1.0) && !a[5].thr);   /* uncalibrated: no rule */
  CHECK(NEAR(a[6].T, 1.0) && !a[6].thr);   /* absent */
  arc_at2_cal_head* t = arc_at2_cal_heads(j, "text", H, nh);
  CHECK(NEAR(t[0].T, 0.5) && !t[0].thr && NEAR(t[3].T, 1.0));
  arc_at2_live_params p;
  arc_at2_live_defaults(&p);
  arc_at2_live_from_json(j, &p);
  CHECK(NEAR(p.margin, 0.2) && p.hold == 3 && NEAR(p.commit_s, 2.5) && p.utt_min_words == 5 && NEAR(p.utt_pause_s, 0.6));
  arc_at2_cal_heads_free(a, nh);
  arc_at2_cal_heads_free(t, nh);
  arc_json_free(j);
  const char* bad = "{\"format\":\"arc-at2-tags\"}";
  arc_json* b = arc_json_parse(bad, strlen(bad));
  CHECK(!arc_at2_cal_is(b));
  arc_json_free(b);
}

static void test_word_rule(void) {
  float thr[3] = {2.0f, 0.4f, 0.4f};
  float p1[3] = {0.5f, 0.45f, 0.05f};   /* argmax none, but class 1 clears 0.4 */
  float p2[3] = {0.4f, 0.35f, 0.25f};   /* best tag below threshold */
  float p3[3] = {0.1f, 0.3f, 0.6f};
  CHECK(arc_at2_cal_word_class(p1, 3, thr) == 1);
  CHECK(arc_at2_cal_word_class(p2, 3, thr) == 0);
  CHECK(arc_at2_cal_word_class(p3, 3, thr) == 2);
  CHECK(arc_at2_cal_word_class(p1, 3, NULL) == 0);   /* raw argmax */
  float off[3] = {2.0f, 2.0f, 2.0f};
  CHECK(arc_at2_cal_word_class(p3, 3, off) == 0);
}

/* one word, one head (head 0, classes none / place / org): drive updates with a given distribution */
static int step1(arc_at2_live* L, const char* text, float end, float edge, const float* p, const float* thr, unsigned char* st) {
  int cls = arc_at2_cal_word_class(p, 3, thr);
  arc_at2_live_cand c = {cls ? 0 : -1, cls, cls ? p[cls] : 0.0f};
  const float* prow[1] = {p};
  const float* th[1] = {thr};
  int oh, oc;
  const char* t[1] = {text};
  arc_at2_live_words(L, 1, t, &end, &c, prow, 1, th, edge, &oh, &oc, st);
  return oh < 0 ? 0 : oc;
}

static void test_hysteresis(void) {
  arc_at2_live_params P = {.margin = 0.15f, .hold = 2, .commit_s = 100.0f, .utt_min_words = 4, .utt_pause_s = 0.4f};
  arc_at2_live* L = arc_at2_live_new(&P);
  float thr[3] = {2.0f, 0.4f, 0.4f};
  float place[3] = {0.5f, 0.45f, 0.05f}, org[3] = {0.5f, 0.05f, 0.45f}, orgs[3] = {0.1f, 0.1f, 0.8f}, low[3] = {0.7f, 0.2f, 0.1f};
  float mid[3] = {0.62f, 0.3f, 0.08f};   /* place below threshold, but not by the margin */
  unsigned char st;
  /* a tag shows only after `hold` consecutive updates above threshold */
  CHECK(step1(L, "Harbor", 1.0f, 1.2f, place, thr, &st) == 0);
  CHECK(step1(L, "Harbor", 1.0f, 1.5f, place, thr, &st) == 1);
  /* place / org / place / org alternating every update never switches (never held twice in a row) */
  CHECK(step1(L, "Harbor", 1.0f, 1.8f, org, thr, &st) == 1);
  CHECK(step1(L, "Harbor", 1.0f, 2.1f, place, thr, &st) == 1);
  CHECK(step1(L, "Harbor", 1.0f, 2.2f, org, thr, &st) == 1);
  CHECK(step1(L, "Harbor", 1.0f, 2.4f, place, thr, &st) == 1);
  /* dipping just under threshold (inside the margin band) keeps the tag */
  CHECK(step1(L, "Harbor", 1.0f, 2.7f, mid, thr, &st) == 1);
  CHECK(step1(L, "Harbor", 1.0f, 3.0f, mid, thr, &st) == 1);
  /* a clearly better label held for 2 updates replaces it */
  CHECK(step1(L, "Harbor", 1.0f, 3.3f, orgs, thr, &st) == 1);
  CHECK(step1(L, "Harbor", 1.0f, 3.6f, orgs, thr, &st) == 2);
  /* settled after 2 updates with no challenger */
  CHECK(step1(L, "Harbor", 1.0f, 3.9f, orgs, thr, &st) == 2 && st == 1);
  /* falling well below threshold for 2 updates removes it */
  CHECK(step1(L, "Harbor", 1.0f, 4.2f, low, thr, &st) == 2 && st == 0);
  CHECK(step1(L, "Harbor", 1.0f, 4.5f, low, thr, &st) == 0);
  /* a word whose text changed starts over */
  CHECK(step1(L, "Harbour", 1.0f, 4.8f, orgs, thr, &st) == 0);
  arc_at2_live_free(L);
  /* first_show: a new word's first candidate shows at once, later changes still need the hold */
  P.first_show = 1;
  L = arc_at2_live_new(&P);
  CHECK(step1(L, "Harbor", 1.0f, 1.2f, place, thr, &st) == 1);
  CHECK(step1(L, "Harbor", 1.0f, 1.5f, orgs, thr, &st) == 1);
  CHECK(step1(L, "Harbor", 1.0f, 1.8f, orgs, thr, &st) == 2);
  CHECK(step1(L, "Harbor", 1.0f, 2.1f, orgs, thr, &st) == 2);
  arc_at2_live_free(L);
  L = arc_at2_live_new(&P);
  CHECK(step1(L, "Harbor", 1.0f, 1.2f, low, thr, &st) == 0);    /* below threshold: nothing to show first */
  CHECK(step1(L, "Harbor", 1.0f, 1.5f, place, thr, &st) == 0);  /* later: the hold applies */
  CHECK(step1(L, "Harbor", 1.0f, 1.8f, place, thr, &st) == 1);
  arc_at2_live_free(L);
}

static void test_commit(void) {
  arc_at2_live_params P = {.margin = 0.15f, .hold = 2, .commit_s = 1.0f, .utt_min_words = 4, .utt_pause_s = 0.4f};
  arc_at2_live* L = arc_at2_live_new(&P);
  float thr[3] = {2.0f, 0.4f, 0.4f};
  float place[3] = {0.2f, 0.75f, 0.05f}, orgs[3] = {0.05f, 0.05f, 0.9f};
  unsigned char st;
  CHECK(step1(L, "Paris", 1.0f, 1.3f, place, thr, &st) == 0);
  CHECK(step1(L, "Paris", 1.0f, 2.2f, place, thr, &st) == 1 && st == 1);   /* 1.2 s behind the edge: locked */
  CHECK(step1(L, "Paris", 1.0f, 2.5f, orgs, thr, &st) == 1);
  CHECK(step1(L, "Paris", 1.0f, 2.8f, orgs, thr, &st) == 1 && st == 1);    /* locked words never change */
  arc_at2_live_reset(L);
  CHECK(step1(L, "Paris", 1.0f, 2.8f, orgs, thr, &st) == 0);   /* a new utterance */
  arc_at2_live_free(L);
  /* hold 1, margin 0: shows the thresholded candidate at once */
  arc_at2_live_params Q = {.margin = 0.0f, .hold = 1, .commit_s = 100.0f, .utt_min_words = 0, .utt_pause_s = 0.0f};
  L = arc_at2_live_new(&Q);
  CHECK(step1(L, "Paris", 1.0f, 1.1f, place, thr, &st) == 1);
  CHECK(step1(L, "Paris", 1.0f, 1.2f, orgs, thr, &st) == 2);
  arc_at2_live_free(L);
}

static void test_words_multi(void) {
  /* two words, two heads (0: 3 classes, 1: 2 classes); candidates from different heads, the shown p read per head */
  arc_at2_live_params P = {.margin = 0.1f, .hold = 1, .commit_s = 100.0f, .utt_min_words = 4, .utt_pause_s = 0.4f};
  arc_at2_live* L = arc_at2_live_new(&P);
  float a0[3] = {0.1f, 0.8f, 0.1f}, b1[2] = {0.2f, 0.8f};
  float t0[3] = {2, 0.4f, 0.4f}, t1[2] = {2, 0.5f};
  const float* prow[4] = {a0, NULL, NULL, b1};
  const float* th[2] = {t0, t1};
  arc_at2_live_cand c[2] = {{0, 1, 0.8f}, {1, 1, 0.8f}};
  const char* t[2] = {"call", "five"};
  float end[2] = {0.5f, 1.0f};
  int oh[2], oc[2];
  unsigned char st[2];
  arc_at2_live_words(L, 2, t, end, c, prow, 2, th, 1.2f, oh, oc, st);
  CHECK(oh[0] == 0 && oc[0] == 1 && oh[1] == 1 && oc[1] == 1);
  /* the ASR drops the second word: one word left, state kept for the first */
  arc_at2_live_words(L, 1, t, end, c, prow, 2, th, 1.4f, oh, oc, st);
  CHECK(oh[0] == 0 && oc[0] == 1);
  arc_at2_live_free(L);
}

static void test_utt(void) {
  arc_at2_live_params P = {.margin = 0.15f, .hold = 2, .commit_s = 1.5f, .utt_min_words = 4, .utt_pause_s = 0.4f};
  arc_at2_live* L = arc_at2_live_new(&P);
  float q[3] = {0.7f, 0.2f, 0.1f}, r[3] = {0.35f, 0.4f, 0.25f}, s[3] = {0.1f, 0.8f, 0.1f}, lo[3] = {0.3f, 0.3f, 0.4f};
  CHECK(arc_at2_live_utt(L, 0, q, 3, 0.3f, 2, 1.0f, 1.1f) == -1);   /* 2 words, no pause: hidden */
  CHECK(arc_at2_live_utt(L, 0, q, 3, 0.3f, 3, 1.3f, 1.4f) == -1);
  CHECK(arc_at2_live_utt(L, 0, q, 3, 0.3f, 4, 1.6f, 1.7f) == 0);    /* 4 words: shown */
  CHECK(arc_at2_live_utt(L, 0, r, 3, 0.3f, 5, 1.9f, 2.0f) == 0);    /* class 1 leads but not by the margin */
  CHECK(arc_at2_live_utt(L, 0, s, 3, 0.3f, 6, 2.2f, 2.3f) == 0);    /* clearly better: 1st update */
  CHECK(arc_at2_live_utt(L, 0, s, 3, 0.3f, 6, 2.2f, 2.6f) == 1);    /* held 2 updates: switches */
  /* another slot: a pause opens the gate early; a low-confidence label stays hidden until it clears the threshold */
  CHECK(arc_at2_live_utt(L, 1, lo, 3, 0.5f, 2, 1.0f, 1.5f) == -1);
  CHECK(arc_at2_live_utt(L, 1, s, 3, 0.5f, 2, 1.0f, 1.6f) == 1);
  arc_at2_live_reset(L);
  CHECK(arc_at2_live_utt(L, 0, q, 3, 0.3f, 1, 1.0f, 1.1f) == -1);
  arc_at2_live_free(L);
}

int main(void) {
  test_parse();
  test_word_rule();
  test_hysteresis();
  test_commit();
  test_words_multi();
  test_utt();
  printf("test_at2_live: %d/%d checks\n", checks - fails, checks);
  return fails ? 1 : 0;
}
