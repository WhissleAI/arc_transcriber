/* see arc_at2_listen.h */
#include "arc_at2_listen.h"

#include <stdlib.h>
#include <string.h>

#include "arc_at2_link.h"
#include "arc_text.h"

/* a name's variant key: titles and articles off, plural s off, no spaces or apostrophes */
static char* vkey(char* const* w, int n) {
  static const char* T[] = {"the", "a", "an", "mr", "mrs", "ms", "dr", "sir", "st"};
  size_t l = 1;
  for (int i = 0; i < n; ++i) l += strlen(w[i]);
  char *o = arc_malloc(l), *p = o;
  for (int i = 0; i < n; ++i) {
    char* q = p;
    for (const char* c = w[i]; *c; ++c)
      if (*c != '\'') *p++ = *c;
    *p = 0;
    for (size_t t = 0; t < sizeof T / sizeof *T; ++t)
      if (!strcmp(q, T[t])) p = q;
    if (p - q > 3 && p[-1] == 's') --p;
  }
  *p = 0;
  return o;
}

/* matching blocks as Python's difflib finds them: longest first (earliest in a, then in b), then left and right of it */
static void blocks(char* const* a, int alo, int ahi, char* const* b, int blo, int bhi, int* mp, int* run) {
  if (alo >= ahi || blo >= bhi) return;
  int bi = alo, bj = blo, bk = 0, w = bhi - blo;
  memset(run, 0, sizeof(int) * (size_t)(w + 1));
  for (int i = alo; i < ahi; ++i)
    for (int j = w; j >= 1; --j) {   /* run[j]: common run ending at a[i], b[blo + j - 1] */
      run[j] = strcmp(a[i], b[blo + j - 1]) ? 0 : run[j - 1] + 1;
      int k = run[j], s = i - k + 1, t = blo + j - k;
      if (k > bk || (k && k == bk && s == bi && t < bj)) bi = s, bj = t, bk = k;
    }
  if (!bk) return;
  for (int q = 0; q < bk; ++q) mp[bi + q] = bj + q;
  blocks(a, alo, bi, b, blo, bj, mp, run);
  blocks(a, bi + bk, ahi, b, bj + bk, bhi, mp, run);
}

static char* join(char* const* w, int a, int b) {
  size_t l = 1;
  for (int i = a; i < b; ++i) l += strlen(w[i]) + 1;
  char* o = arc_malloc(l);
  o[0] = 0;
  for (int i = a; i < b; ++i) {
    if (i > a) strcat(o, " ");
    strcat(o, w[i]);
  }
  return o;
}

int arc_at2_listen_takes(char* const* b, int nb, char* const* h, int nh, char* const* keys, int nk, double th, arc_listen_take** out) {
  int mx = 0, n = 0;
  char** kv = arc_malloc(sizeof(char*) * (size_t)(nk + 1));
  int* kn = arc_malloc(sizeof(int) * (size_t)(nk + 1));
  for (int k = 0; k < nk; ++k) {
    char** w;
    kn[k] = arc_split_words(keys[k], &w);
    kv[k] = vkey(w, kn[k]);
    arc_free_words(w, kn[k]);
    if (kn[k] > mx) mx = kn[k];
  }
  mx += 2;
  arc_listen_take* o = arc_malloc(sizeof *o * (size_t)(nh + 1));
  for (int i = 0; i < nh;) {
    int got = 0;
    for (int l = mx < nh - i ? mx : nh - i; l > 0 && !got; --l) {
      char* v = vkey(h + i, l);
      for (int k = nk - 1; k >= 0 && v[0] && !got; --k)
        if (!strcmp(kv[k], v)) o[n++] = (arc_listen_take){0, 0, i, i + l, k, 0}, got = l;
      arc_free(v);
    }
    i += got ? got : 1;
  }
  int m = 0;
  if (n && nb) {
    char **vb = arc_malloc(sizeof(char*) * (size_t)nb), **vh = arc_malloc(sizeof(char*) * (size_t)nh);
    int *mp = arc_malloc(sizeof(int) * (size_t)(nh + 1)), *run = arc_malloc(sizeof(int) * (size_t)(nb + 1));
    for (int i = 0; i < nb; ++i) vb[i] = vkey(b + i, 1);
    for (int i = 0; i < nh; ++i) vh[i] = vkey(h + i, 1), mp[i] = -1;
    blocks(vh, 0, nh, vb, 0, nb, mp, run);
    for (int t = 0; t < n; ++t) {
      arc_listen_take c = o[t];
      int same = 1, lo = 0, hi = nb;
      for (int q = c.x; q < c.y; ++q) same &= mp[q] >= 0;
      if (same) continue;
      for (int q = 0; q < c.x; ++q)
        if (mp[q] + 1 > lo) lo = mp[q] + 1;
      for (int q = c.y; q < nh; ++q)
        if (mp[q] >= 0 && mp[q] < hi) hi = mp[q];
      double best = -1;
      for (int s = lo > 0 ? lo - 1 : 0; s <= hi; ++s) {
        int top = nb;
        if (hi + 1 < top) top = hi + 1;
        if (s + kn[c.key] + 4 < top) top = s + kn[c.key] + 4;
        for (int e = s + 1; e <= top; ++e) {
          char* x = join(b, s, e);
          double v = arc_at2_sound_sim(x, keys[c.key]) - .01 * (e - s);
          arc_free(x);
          if (v > best) best = v, c.s = s, c.e = e;
        }
      }
      int clash = 0;
      for (int q = 0; q < m; ++q) clash |= o[q].s < c.e && o[q].e > c.s;
      c.sim = best;
      if (best >= th && !clash) o[m++] = c;
    }
    for (int i = 0; i < nb; ++i) arc_free(vb[i]);
    for (int i = 0; i < nh; ++i) arc_free(vh[i]);
    arc_free(vb);
    arc_free(vh);
    arc_free(mp);
    arc_free(run);
  }
  for (int k = 0; k < nk; ++k) arc_free(kv[k]);
  arc_free(kv);
  arc_free(kn);
  *out = o;
  return m;
}

/* the spoken tokens of words; own[t] = the word of token t */
static char** tokens(const arc_ext_word* w, int n, int** own, int* nt) {
  int k = 0, cap = 1;
  for (int i = 0; i < n; ++i) {
    char* s = arc_at2_spoken(w[i].text);
    cap += (int)strlen(s) / 2 + 1;
    arc_free(s);
  }
  char** o = arc_malloc(sizeof(char*) * (size_t)cap);
  int* ow = arc_malloc(sizeof(int) * (size_t)cap);
  for (int i = 0; i < n; ++i) {
    char *s = arc_at2_spoken(w[i].text), **t;
    int m = arc_split_words(s, &t);
    for (int j = 0; j < m; ++j) o[k] = arc_strdup(t[j]), ow[k++] = i;
    arc_free_words(t, m);
    arc_free(s);
  }
  *own = ow;
  *nt = k;
  return o;
}
static void drop(char** t, int n) {
  for (int i = 0; i < n; ++i) arc_free(t[i]);
  arc_free(t);
}
static size_t tail(const char* s) {   /* where the closing punctuation starts */
  size_t l = strlen(s);
  while (l && strchr(".,?!;:", s[l - 1])) --l;
  return l;
}

arc_ext_word* arc_at2_listen_merge(const arc_ext_word* b, int nb, const arc_ext_word* h, int nh, char* const* names, int n, double th, int* nw) {
  int *ob, *oh, tb, thn;
  char **B = tokens(b, nb, &ob, &tb), **H = tokens(h, nh, &oh, &thn), **K = arc_malloc(sizeof(char*) * (size_t)(n + 1));
  for (int i = 0; i < n; ++i) K[i] = arc_at2_spoken(names[i]);
  arc_listen_take* t;
  int m = arc_at2_listen_takes(B, tb, H, thn, K, n, th, &t);
  size_t bytes = 1;
  for (int i = 0; i < nb; ++i) bytes += strlen(b[i].text) + 1;
  for (int i = 0; i < nh; ++i) bytes += strlen(h[i].text) + 8;
  for (int i = 0; i < nb; ++i) bytes += strlen(b[i].text);
  arc_ext_word* o = arc_malloc(sizeof *o * (size_t)(nb + nh + 1) + bytes);
  char* p = (char*)(o + nb + nh + 1);
  int k = 0;
  for (int i = 0; i < nb;) {
    const arc_listen_take* c = NULL;
    for (int q = 0; q < m && !c; ++q) {   /* whole written words only, on both sides */
      const arc_listen_take* z = &t[q];
      if (ob[z->s] == i && (!z->s || ob[z->s - 1] != i) && (z->e == tb || ob[z->e] != ob[z->e - 1]) &&
          (!z->x || oh[z->x - 1] != oh[z->x]) && (z->y == thn || oh[z->y] != oh[z->y - 1]))
        c = z;
    }
    if (!c) {
      strcpy(p, b[i].text);
      o[k++] = (arc_ext_word){p, b[i].start, b[i].end};
      p += strlen(p) + 1;
      ++i;
      continue;
    }
    int last = ob[c->e - 1], h0 = oh[c->x], h1 = oh[c->y - 1], cnt = h1 - h0 + 1;
    float t0 = b[i].start, d = (b[last].end - t0) / (float)cnt;
    for (int q = h0; q <= h1; ++q) {
      strcpy(p, h[q].text);
      if (q == h1) strcpy(p + tail(p), b[last].text + tail(b[last].text));
      o[k++] = t0 < 0 ? (arc_ext_word){p, -1, -1} : (arc_ext_word){p, t0 + d * (float)(q - h0), t0 + d * (float)(q - h0 + 1)};
      p += strlen(p) + 1;
    }
    i = last + 1;
  }
  *nw = k;
  arc_free(t);
  drop(B, tb);
  drop(H, thn);
  drop(K, n);
  arc_free(ob);
  arc_free(oh);
  return o;
}
