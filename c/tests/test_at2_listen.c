/* Listening for the list (arc_at2_set_listen): a begun, unfinished phrase gives its bonus back; off = as before.
 * No model needed for the first part. With ARC_AT2_MINI=<bundle> and ARC_AT2_WAV16=<16 kHz mono s16 raw file>: the whole
 * path, finished clip and live reads, is identical with the switch never touched, set to 0, and set back to 0. */
#include "arc.h"
#include "../src/arc_moon.c"
#include "../src/arc_at2_listen.h"
#include "../src/arc_at2_search.h"

static int bad = 0;
#define CHECK(x, what) do { if (!(x)) { printf("FAIL %s\n", what); ++bad; } } while (0)
static int near_(float a, float b) { return fabsf(a - b) < 1e-4f; }

/* phrases: {2,3,4} and {2,5}; uniform scores */
static void row(const int* gen, int n, int refund, float* out) {
  static const int off[] = {0, 3, 5}, ids[] = {2, 3, 4, 2, 5};
  static const float w[] = {1, 1};
  arc_moon_bias b = {2, off, ids, w, 2.0f, 3.0f, 3, 1, refund};
  int seq[8] = {1};
  for (int i = 0; i < n; ++i) seq[i + 1] = gen[i];
  for (int i = 0; i < V; ++i) out[i] = 0;
  bias_row(&b, out, seq, n + 1);
}

static void unit(void) {
  const float u = -logf((float)V);
  static float a[V], r[V];
  int none[1] = {0}, one[] = {2}, two[] = {2, 3}, all[] = {2, 3, 4}, sh[] = {2, 5}, brk[] = {2, 3, 7};
  row(none, 0, 0, a); row(none, 0, 1, r);
  CHECK(!memcmp(a, r, sizeof a) && near_(r[2], u + 2) && near_(r[7], u), "start: same with and without");
  row(one, 1, 1, r);
  CHECK(near_(r[3], u + 3) && near_(r[5], u + 3) && near_(r[7], u - 2), "one token in: going on gains 3, leaving pays 2 back");
  row(two, 2, 1, r);
  CHECK(near_(r[4], u + 3) && near_(r[7], u - 5) && near_(r[2], u - 5 + 2), "two tokens in: leaving pays 5 back, also into a new phrase");
  row(two, 2, 0, a);
  CHECK(near_(a[4], u + 3) && near_(a[7], u), "switch off: leaving is free, as before");
  row(all, 3, 1, r); CHECK(near_(r[7], u), "finished long phrase keeps its bonus");
  row(sh, 2, 1, r); CHECK(near_(r[7], u), "finished short phrase keeps its bonus");
  row(brk, 3, 1, r); CHECK(near_(r[7], u), "after a break nothing is owed twice");
}

static void check_links(void) {
  char* names[] = {"Tricor", "Metformin", "Diltiazem CD", "Metformine"};
  int entry[] = {0, 1, 2, 3}, one[] = {0, 1, 2, 1};
  arc_ext_word b[] = {{"Take", 0, 1}, {"met", 1, 2}, {"foreman,", 2, 3}, {"please.", 3, 4}};
  arc_ext_word h[] = {{"Take", 0, 1}, {"Metformin", 1, 3}, {"Tricor.", 3, 4}};
  arc_listen_link* o;
  int n = arc_at2_listen_links(b, 4, h, 3, names, entry, 3, .65, &o);
  CHECK(n == 1 && o[0].a == 1 && o[0].b == 3 && o[0].name == 1 && o[0].second < o[0].sim - .05f, "the name that sounds right is linked, the other is not");
  arc_free(o);
  n = arc_at2_listen_links(b, 4, h, 3, names, entry, 4, .65, &o);
  CHECK(n == 1 && o[0].second > o[0].sim - .05f, "a second entry as close: unsure");
  arc_free(o);
  n = arc_at2_listen_links(b, 4, h, 3, names, one, 4, .65, &o);
  CHECK(n == 1 && o[0].second < o[0].sim - .05f, "its own alias is no second entry");
  arc_free(o);
  n = arc_at2_listen_links(b, 4, b, 4, names, entry, 4, .65, &o);
  CHECK(n == 0, "nothing listed: no link");
  arc_free(o);
}

typedef struct { char s[1 << 16]; int live; } rec;
static void on_out(const arc_at2_stream_out* o, void* u) {
  rec* r = u;
  if (o->kind != ARC_AT2_OUT_PARTIAL && o->kind != ARC_AT2_OUT_FINAL) return;
  if (r->live && o->kind != ARC_AT2_OUT_PARTIAL) return;
  size_t l = strlen(r->s);
  snprintf(r->s + l, sizeof r->s - l, "%d %s|", (int)o->kind, o->text ? o->text : "");
}
static rec* live_of(arc_at2* m, const float* y, size_t n, int live) {
  rec* r = calloc(1, sizeof *r);
  r->live = live;
  arc_at2_stream_config c;
  memset(&c, 0, sizeof c);
  c.on_output = on_out; c.user = r;
  arc_at2_stream* s = arc_at2_stream_open(m, &c);
  CHECK(s != NULL, "stream");
  if (!s) return r;
  for (size_t i = 0; i < n; i += 1600) arc_at2_stream_push(s, y + i, n - i < 1600 ? n - i : 1600);
  arc_at2_stream_finish(s);
  arc_at2_stream_close(s);
  return r;
}

static char* text_of(const arc_result* r) {
  size_t n = 1;
  for (int i = 0; r && i < r->n_utts; ++i) n += strlen(r->utts[i].text) + 1;
  char* s = calloc(n, 1);
  for (int i = 0; r && i < r->n_utts; ++i) { strcat(s, r->utts[i].text); strcat(s, "|"); }
  return s;
}

static void whole(const char* dir, const char* wav) {
  char err[512] = "";
  arc_at2* m = arc_at2_create(dir, 1, err, sizeof err);
  CHECK(m != NULL, err);
  FILE* f = fopen(wav, "rb");
  CHECK(f != NULL, "sound file");
  if (!m || !f) return;
  fseek(f, 0, SEEK_END);
  long n = ftell(f) / 2;
  rewind(f);
  short* s = malloc(2 * (size_t)n);
  float* y = malloc(4 * (size_t)n);
  CHECK(fread(s, 2, (size_t)n, f) == (size_t)n, "read");
  fclose(f);
  for (long i = 0; i < n; ++i) y[i] = s[i] / 32768.0f;
  arc_name_entry nm[2];
  memset(nm, 0, sizeof nm);
  nm[0].name = "Metformin"; nm[1].name = "Atorvastatin";
  char* t[4];
  rec *p0 = live_of(m, y, (size_t)n, 1), *a0 = live_of(m, y, (size_t)n, 0);
  t[0] = text_of(arc_at2_transcribe(m, y, (size_t)n, NULL));
  CHECK(!arc_at2_set_listen(m, 2, 3) && !arc_at2_set_names(m, nm, 2), "set");
  t[3] = text_of(arc_at2_transcribe(m, y, (size_t)n, NULL));
  CHECK(!strcmp(t[0], t[3]), "the transcript is the same while listening");
  rec* p1 = live_of(m, y, (size_t)n, 1);
  CHECK(p0->s[0] && !strcmp(p0->s, p1->s), "live, unfinished text is the same while listening");
  CHECK(!arc_at2_set_listen(m, 0, 0), "off");
  rec* a1 = live_of(m, y, (size_t)n, 0);
  CHECK(!strcmp(a0->s, a1->s), "live reads and finals: off again = never on");
  t[1] = text_of(arc_at2_transcribe(m, y, (size_t)n, NULL));
  CHECK(!arc_at2_set_listen(m, 2, 3) && !arc_at2_set_names(m, NULL, 0), "on, empty list");
  t[2] = text_of(arc_at2_transcribe(m, y, (size_t)n, NULL));
  CHECK(!strcmp(t[0], t[1]), "off again = never on");
  CHECK(!strcmp(t[0], t[2]), "on with an empty list = off");
  CHECK(arc_at2_set_listen(m, -1, 3) == -1 && arc_at2_set_listen(NULL, 2, 3) == -1, "bad arguments");
  printf("text: %s\n", t[0]);
  arc_at2_destroy(m);
}

int main(void) {
  unit();
  check_links();
  arc_at2_rule r = arc_at2_rule_read(NULL, NULL), q = arc_at2_rule_read("{\"s50\": 0.7, \"lead\": 0, \"tagged\": 1}", "1");
  CHECK(near_(arc_at2_search_floor(&r, 50), .82f) && near_(arc_at2_search_floor(&r, 200), .8802f) && arc_at2_search_floor(&r, 1000) == .9f && !r.on, "the search gets stricter with the list");
  CHECK(near_(q.s50, .7f) && q.lead == 0 && q.tagged == 1 && near_(q.p_link, .3f) && q.on, "a linker file brings its own cut-offs");
  arc_at2_find sp = {0, 1, 0, 1.f, ARC_AT2_ABSTAIN, -1, 0, .7f}, out[2];
  arc_at2_link_res res;
  memset(&res, 0, sizeof res);
  res.n_cand = 1, res.cand_p[0] = .99f;
  CHECK(arc_at2_search_decide(&r, &sp, &res, 1, 500, out) == 1 && out[0].state == ARC_AT2_LINKED, "500 entries link");
  CHECK(arc_at2_search_decide(&r, &sp, &res, 1, 501, out) == 1 && out[0].state == ARC_AT2_ABSTAIN, "above 500 a part of an entry only suggests");
  sp.whole = .9f;
  CHECK(arc_at2_search_decide(&r, &sp, &res, 1, 501, out) == 1 && out[0].state == ARC_AT2_LINKED, "above 500 a whole entry links");
  CHECK(arc_at2_search_decide(&r, &sp, &res, 1, 3001, out) == 1 && out[0].state == ARC_AT2_ABSTAIN, "above 3000 all is only suggested");
  const char *d = getenv("ARC_AT2_MINI"), *w = getenv("ARC_AT2_WAV16");
  if (d && w) whole(d, w); else printf("model part skipped (ARC_AT2_MINI, ARC_AT2_WAV16)\n");
  printf(bad ? "%d FAILED\n" : "test_at2_listen ok\n", bad);
  return bad != 0;
}
