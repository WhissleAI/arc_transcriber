/* see arc_at2_search.h */
#include "arc_at2_search.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "arc_once.h"
#include "arc_text.h"

/* ---- how alike two sound keys are (the linker's sound_sim, in float, with early exits) */
static const char AB[] = "AbdfgjklmnprstvwyzCSTxhiqueoc";
static unsigned char g_id[256];
static float g_sub[32][32], g_in[32];
static int g_grp[32];
static arc_once_flag g_once;

static void build_tables(void) {
  static const char* N[] = {"bp", "dtT", "gkCj", "fvw", "szSCj", "mn", "lr", "A"};
  static const char* G[] = {"A", "bpfvw", "dtTszSCjgkx", "mn", "lr", "y"};
  int n = (int)strlen(AB);
  for (int i = 0; i < 256; ++i) g_id[i] = (unsigned char)n;
  for (int i = 0; i < n; ++i) g_id[(unsigned char)AB[i]] = (unsigned char)i;
  for (int a = 0; a <= n; ++a) {
    char ca = a < n ? AB[a] : '?';
    g_in[a] = ca == 'A' || ca == 'y' || ca == 'w' ? .5f : 1.f;
    for (int b = 0; b <= n; ++b) {
      char cb = b < n ? AB[b] : '?';
      float v = a == b ? 0 : 1;
      for (int g = 0; a != b && g < 8; ++g)
        if (strchr(N[g], ca) && strchr(N[g], cb)) v = .4f;
      g_sub[a][b] = v;
    }
  }
  for (int i = 0; i < 32; ++i) g_grp[i] = 7;
  for (int g = 0; g < 6; ++g)
    for (const char* c = G[g]; *c; ++c) g_grp[g_id[(unsigned char)*c]] = g;
}
static void init(void) { arc_once(&g_once, build_tables); }

typedef struct {
  unsigned char s[65];
  int n;
  float w;
  short bag[8];
} skel;

static int skel_of(const char* key, skel* o) {
  char* k = arc_at2_sound_key(key);
  memset(o, 0, sizeof *o);
  o->n = (int)strlen(k);
  if (o->n >= 1 && o->n <= 64)
    for (int i = 0; i < o->n; ++i) {
      o->s[i] = g_id[(unsigned char)k[i]];
      o->w += g_in[o->s[i]];
      o->bag[g_grp[o->s[i]]]++;
    }
  arc_free(k);
  return o->n >= 1 && o->n <= 64;
}

static float dist(const skel* A, const skel* B, float mx) {
  float p[66], c[66];
  p[0] = 0;
  for (int j = 1; j <= B->n; ++j) p[j] = p[j - 1] + g_in[B->s[j - 1]];
  for (int i = 1; i <= A->n; ++i) {
    c[0] = p[0] + g_in[A->s[i - 1]];
    float lo = c[0];
    for (int j = 1; j <= B->n; ++j) {
      float x = p[j] + g_in[A->s[i - 1]], y = c[j - 1] + g_in[B->s[j - 1]], z = p[j - 1] + g_sub[A->s[i - 1]][B->s[j - 1]];
      if (y < x) x = y;
      if (z < x) x = z;
      c[j] = x;
      if (x < lo) lo = x;
    }
    if (lo > mx) return 99;
    memcpy(p, c, sizeof(float) * (size_t)(B->n + 1));
  }
  return p[B->n];
}

enum { K = 4 };
static void nearest(const skel* q, const skel* E, int n, int* oi, float* os) {
  for (int k = 0; k < K; ++k) oi[k] = -1, os[k] = 0;
  float th = .62f;
  for (int j = 0; j < n; ++j) {
    const skel* e = &E[j];
    if (e->n < 1 || e->n > 64) continue;
    float w = q->w > e->w ? q->w : e->w, df = fabsf(q->w - e->w), mx = (1 - th) * w + 1e-4f;
    if (df > mx) continue;
    float l1 = 0, l2 = 0;
    for (int g = 1; g < 8; ++g) {
      int d = q->bag[g] - e->bag[g];
      if (d > 0) l1 += g == 5 ? .5f : (float)d;
      else l2 += (g == 5 ? .5f : 1.f) * (float)-d;
    }
    if ((l1 > l2 ? l1 : l2) * .5f > mx) continue;
    float s = 1 - dist(q, e, mx) / w;
    if (s < th) continue;
    int k = K - 1;
    if (oi[k] >= 0 && s <= os[k]) continue;
    while (k > 0 && (oi[k - 1] < 0 || os[k - 1] < s)) oi[k] = oi[k - 1], os[k] = os[k - 1], --k;
    oi[k] = j;
    os[k] = s;
    if (oi[K - 1] >= 0 && os[K - 1] > th) th = os[K - 1];
  }
}

float arc_at2_search_sim(const char* key, const char* other) {
  init();
  skel a, b;
  if (!skel_of(key, &a) || !skel_of(other, &b)) return 0;
  float w = a.w > b.w ? a.w : b.w;
  return w > 0 ? 1 - dist(&a, &b, w) / w : 0;
}

static int n_words(const char* s) {
  int n = 0;
  for (; *s; ++s) n += *s != ' ' && (s[1] == ' ' || !s[1]);
  return n;
}

typedef struct {
  arc_at2_offer o;
  int r, i;   /* the score in thousandths; order of appearance */
} cand;
static int by_score(const void* a, const void* b) {
  const cand *x = a, *y = b;
  if (x->r != y->r) return y->r - x->r;
  int l = (x->o.b - x->o.a) - (y->o.b - y->o.a);
  return l ? l : x->i - y->i;
}
static int by_place(const void* a, const void* b) { return ((const arc_at2_offer*)a)->a - ((const arc_at2_offer*)b)->a; }

int arc_at2_list_offers(const arc_at2_list* x, const char* const* words, int W, arc_at2_offer** out) {
  init();
  *out = NULL;
  int R = arc_at2_list_rows(x);
  if (W <= 0 || R <= 0) return 0;
  skel* E = arc_malloc(sizeof(skel) * (size_t)R);
  int* nk = arc_malloc(sizeof(int) * (size_t)R);
  for (int r = 0; r < R; ++r) skel_of(arc_at2_list_key(x, r), &E[r]), nk[r] = n_words(arc_at2_list_key(x, r));
  char** s = arc_malloc(sizeof(char*) * (size_t)W);
  int* plain = arc_malloc(sizeof(int) * (size_t)W);   /* only function or number words */
  for (int i = 0; i < W; ++i) {
    s[i] = strlen(words[i]) < 40 ? arc_at2_spoken(words[i]) : arc_strdup("");
    plain[i] = arc_at2_only_function_words(s[i]);
  }
  cand* c = arc_malloc(sizeof(cand) * (size_t)(5 * W));
  int n = 0;
  for (int a = 0; a < W; ++a) {
    if (!s[a][0]) continue;
    size_t l = 1;
    for (int b = a; b < W && b < a + 5; ++b) l += strlen(s[b]) + 1;
    char* t = arc_malloc(l);
    t[0] = 0;
    int all = 1;
    for (int b = a + 1; b <= W && b <= a + 5; ++b) {
      if (!s[b - 1][0]) continue;
      if (t[0]) strcat(t, " ");
      strcat(t, s[b - 1]);
      all &= plain[b - 1];
      skel q;
      if (all || !skel_of(t, &q)) continue;
      int oi[K], nw = n_words(t);
      float os[K];
      nearest(&q, E, R, oi, os);
      for (int k = 0; k < K && oi[k] >= 0; ++k) {
        int m = E[oi[k]].n;
        if (os[k] >= (m <= 3 ? .86 : m <= 5 ? .74 : .62) && nw <= nk[oi[k]] + 3) {
          c[n] = (cand){{a, b, arc_at2_list_entry(x, oi[k]), os[k]}, (int)nearbyint((double)os[k] * 1000), n};
          ++n;
          break;
        }
      }
    }
    arc_free(t);
  }
  qsort(c, (size_t)n, sizeof *c, by_score);
  arc_at2_offer* o = arc_malloc(sizeof *o * (size_t)(n + 1));
  int m = 0;
  for (int i = 0; i < n; ++i) {
    int clash = 0;
    for (int j = 0; j < m; ++j) clash |= o[j].a < c[i].o.b && o[j].b > c[i].o.a;
    if (!clash) o[m++] = c[i].o;
  }
  qsort(o, (size_t)m, sizeof *o, by_place);
  for (int i = 0; i < W; ++i) arc_free(s[i]);
  arc_free(s);
  arc_free(plain);
  arc_free(c);
  arc_free(E);
  arc_free(nk);
  *out = o;
  return m;
}

/* ---- the rule: built-in values chosen on training-side clips, for lists of 10 to 500 */
arc_at2_rule arc_at2_rule_read(const char* json, const char* on) {
  arc_at2_rule r = {.82f, .1f, .82f, .9f, .3f, .5f, .6f, .2f, 0, 20, .9f, 500, .8f, 3000, on && !strcmp(on, "1")};
  arc_json* j = json ? arc_json_parse(json, strlen(json)) : NULL;
  /* a value that is no number or out of range: the built-in one stays */
#define V(k, lo, hi) { double x = arc_json_num(arc_json_get(j, #k), r.k); if (x >= lo && x <= hi) r.k = (float)x; }
#define I(k, hi) { double x = arc_json_num(arc_json_get(j, #k), r.k); if (x >= 0 && x <= hi) r.k = (int)x; }
  if (j) {
    V(s50, 0, 1) V(slope, 0, 1) V(s_min, 0, 1) V(s_max, 0, 1) V(p_link, 0, 1) V(p_nil, 0, 1) V(lead, 0, 1) V(p_unsure, 0, 1) V(short_lead, 0, 1)
    I(tagged, 1) I(short_n, 1e6) I(max_n, 1e6) I(whole_n, 1e6) V(whole_sim, 0, 1)
    arc_json_free(j);
  }
#undef V
#undef I
  return r;
}

float arc_at2_search_floor(const arc_at2_rule* r, int n) {
  float s = r->s50 + r->slope * log10f((float)(n < 1 ? 1 : n) / 50.f);
  return s < r->s_min ? r->s_min : s > r->s_max ? r->s_max : s;
}

float arc_at2_list_whole(const arc_at2_list* x, int entry, const char* heard) {
  char* h = arc_at2_spoken(heard);
  double best = 0;
  for (int r = 0; r < arc_at2_list_rows(x); ++r)
    if (arc_at2_list_entry(x, r) == entry) {
      double v = arc_at2_sound_sim(h, arc_at2_list_key(x, r));
      if (v > best) best = v;
    }
  arc_free(h);
  return (float)best;
}

typedef struct {
  arc_at2_find f;
  int i;
} pick;
static int by_p(const void* a, const void* b) {
  const pick *x = a, *y = b;
  int l = (x->f.state != ARC_AT2_LINKED) - (y->f.state != ARC_AT2_LINKED);
  if (l) return l;
  if (x->f.p != y->f.p) return x->f.p > y->f.p ? -1 : 1;
  return x->i - y->i;
}
static int find_place(const void* a, const void* b) { return ((const arc_at2_find*)a)->a - ((const arc_at2_find*)b)->a; }

int arc_at2_search_decide(const arc_at2_rule* r, const arc_at2_find* sp, const arc_at2_link_res* res, int S, int list_n, arc_at2_find* out) {
  float fl = arc_at2_search_floor(r, list_n), lead = list_n <= r->short_n ? r->short_lead : r->lead;
  pick* c = arc_malloc(sizeof *c * (size_t)(S + 1));
  int n = 0, m = 0;
  for (int i = 0; i < S; ++i) {
    if (sp[i].sim < 0 ? !r->tagged : !sp[i].tagged && sp[i].sim < fl) continue;
    if (!res[i].n_cand) continue;
    float p = res[i].cand_p[0], p2 = res[i].n_cand > 1 ? res[i].cand_p[1] : 0;
    if (!isfinite(p) || !isfinite(p2)) continue;
    arc_at2_find f = sp[i];
    f.p = p;
    f.entry = res[i].cand[0];
    if (p >= r->p_link && res[i].p_not_in_list < r->p_nil && p - p2 >= lead && list_n <= r->max_n && (list_n <= r->whole_n || f.whole >= r->whole_sim)) f.state = ARC_AT2_LINKED;
    else if (p >= r->p_unsure) f.state = ARC_AT2_ABSTAIN;
    else continue;
    c[n] = (pick){f, n};
    ++n;
  }
  qsort(c, (size_t)n, sizeof *c, by_p);
  for (int i = 0; i < n; ++i) {
    int clash = 0;
    for (int j = 0; j < m; ++j) clash |= out[j].a < c[i].f.b && out[j].b > c[i].f.a;
    if (!clash) out[m++] = c[i].f;
  }
  qsort(out, (size_t)m, sizeof *out, find_place);
  arc_free(c);
  return m;
}
