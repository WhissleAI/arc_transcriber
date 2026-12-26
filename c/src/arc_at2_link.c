/* Arc Transcriber v2 names-list linker (see arc_at2_link.h). Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0;
 * see LICENSE. */
#include "arc_at2_link.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "arc_ntext.h"
#include "arc_once.h"

#define NF 15
#define DT 512   /* trunk width */

/* ================================================================== small string buffer */
typedef struct {
  char* s;
  size_t n, cap;
} sb;
static void sb_put(sb* b, const char* s, size_t n) {
  if (b->n + n + 1 > b->cap) {
    size_t nc = b->cap ? 2 * b->cap : 64;
    while (nc < b->n + n + 1) nc *= 2;
    char* t = arc_malloc(nc);
    if (b->n) memcpy(t, b->s, b->n);
    arc_free(b->s);
    b->s = t;
    b->cap = nc;
  }
  memcpy(b->s + b->n, s, n);
  b->n += n;
  b->s[b->n] = 0;
}
static void sb_puts(sb* b, const char* s) { sb_put(b, s, strlen(s)); }
static char* sb_done(sb* b) {
  if (!b->s) return arc_strdup("");
  return b->s;
}

/* words of a space-separated string (copies into one buffer) */
typedef struct {
  char* buf;
  char** w;
  int n;
} words_t;
static void split(const char* s, words_t* o) {
  size_t l = strlen(s);
  o->buf = arc_malloc(l + 1);
  memcpy(o->buf, s, l + 1);
  o->w = arc_malloc(sizeof(char*) * (l / 2 + 2));
  o->n = 0;
  char* p = o->buf;
  while (*p) {
    while (*p == ' ') *p++ = 0;
    if (!*p) break;
    o->w[o->n++] = p;
    while (*p && *p != ' ') p++;
  }
}
static void words_free(words_t* o) {
  arc_free(o->buf);
  arc_free(o->w);
}

/* ================================================================== spoken form */
static const char* ONES[] = {"zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
                             "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"};
static const char* TENS[] = {"twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"};

static void num_words(long n, sb* o) {
  char t[64];
  if (n < 20) {
    sb_puts(o, ONES[n]);
  } else if (n < 100) {
    sb_puts(o, TENS[n / 10 - 2]);
    if (n % 10) sb_puts(o, " "), sb_puts(o, ONES[n % 10]);
  } else if (n < 1000) {
    sb_puts(o, ONES[n / 100]);
    sb_puts(o, " hundred");
    if (n % 100) sb_puts(o, " "), num_words(n % 100, o);
  } else if ((n < 10000 && n % 1000 && 1100 <= n && n < 2000) || (2010 <= n && n < 2100)) {
    num_words(n / 100, o);
    sb_puts(o, " ");
    long r = n % 100;
    if (r >= 10) num_words(r, o);
    else if (r) sb_puts(o, "oh "), sb_puts(o, ONES[r]);
    else sb_puts(o, "hundred");
  } else if (n < 1000000) {
    num_words(n / 1000, o);
    sb_puts(o, " thousand");
    if (n % 1000) sb_puts(o, " "), num_words(n % 1000, o);
  } else {
    snprintf(t, sizeof t, "%ld", n);
    for (char* p = t; *p; ++p) {
      if (p != t) sb_puts(o, " ");
      sb_puts(o, ONES[*p - '0']);
    }
  }
}

char* arc_at2_spoken(const char* text) {
  if (!text) text = "";
  /* lower, ’ -> ', - -> space, digit runs -> " words ", then [^a-z' ]+ -> space */
  sb a = {0};
  const unsigned char* p = (const unsigned char*)text;
  while (*p) {
    if (p[0] == 0xE2 && p[1] == 0x80 && p[2] == 0x99) {
      sb_put(&a, "'", 1);
      p += 3;
    } else if (*p >= '0' && *p <= '9') {
      const unsigned char* q = p;
      while (*q >= '0' && *q <= '9') q++;
      const unsigned char* z = p;
      while (z < q - 1 && *z == '0') z++;   /* int(): leading zeros off */
      sb_put(&a, " ", 1);
      if (q - z > 7) {
        for (const unsigned char* c = z; c < q; ++c) {
          if (c != z) sb_put(&a, " ", 1);
          sb_puts(&a, ONES[*c - '0']);
        }
      } else {
        long n = 0;
        for (const unsigned char* c = z; c < q; ++c) n = n * 10 + (*c - '0');
        num_words(n, &a);
      }
      sb_put(&a, " ", 1);
      p = q;
    } else {
      char c = (char)*p;
      if (c >= 'A' && c <= 'Z') c = (char)(c + 32);
      if (c == '-') c = ' ';
      if (!((c >= 'a' && c <= 'z') || c == '\'' || c == ' ')) c = ' ';
      if (*p >= 0x80) {   /* a non-ASCII code point: dropped (one space) */
        int l = *p >= 0xF0 ? 4 : *p >= 0xE0 ? 3 : *p >= 0xC0 ? 2 : 1;
        for (int k = 1; k < l && p[k]; ++k) (void)0;
        while (l-- > 0 && *p) p++;
        sb_put(&a, " ", 1);
        continue;
      }
      sb_put(&a, &c, 1);
      p++;
    }
  }
  char* s = sb_done(&a);
  words_t w;
  split(s, &w);
  sb o = {0};
  for (int i = 0; i < w.n; ++i) {
    char* x = w.w[i];
    size_t l = strlen(x);
    if (l >= 2 && x[l - 2] == '\'' && x[l - 1] == 's') x[l -= 2] = 0;   /* re.sub("'s$", "") */
    while (l && x[l - 1] == '\'') x[--l] = 0;
    while (*x == '\'') x++, l--;
    if (!l) continue;
    if (o.n) sb_put(&o, " ", 1);
    sb_put(&o, x, l);
  }
  words_free(&w);
  arc_free(s);
  return sb_done(&o);
}

/* ================================================================== phonetic keys */
static void repl_all(char* s, const char* a, const char* b) {
  size_t la = strlen(a), lb = strlen(b);   /* lb <= la except x -> ks, qu -> kw (same) */
  size_t n = strlen(s);
  char* t = arc_malloc(2 * n + 1);
  size_t k = 0;
  for (size_t i = 0; i < n;) {
    if (!strncmp(s + i, a, la)) {
      memcpy(t + k, b, lb);
      k += lb;
      i += la;
    } else
      t[k++] = s[i++];
  }
  t[k] = 0;
  memcpy(s, t, k + 1);
  arc_free(t);
}

/* linker.phon of one token; out has room for 2 * strlen(t) + 2 */
static void phon(const char* t, char* out) {
  size_t n = strlen(t);
  char* s = arc_malloc(2 * n + 2);
  size_t k = 0;
  for (size_t i = 0; i < n; ++i)
    if (t[i] != '\'') s[k++] = t[i];
  s[k] = 0;
  static const char* R[][2] = {{"tch", "ch"}, {"sch", "sk"}, {"ph", "f"}, {"ck", "k"}, {"dg", "j"}, {"gh", ""}, {"qu", "kw"},
                               {"wr", "r"},   {"x", "ks"},   {"q", "k"},  {"z", "s"},  {"v", "f"},  {"sh", "x"}, {"ch", "x"},
                               {"th", "0"}};
  for (size_t r = 0; r < sizeof R / sizeof *R; ++r) repl_all(s, R[r][0], R[r][1]);
  if (!strncmp(s, "kn", 2) || !strncmp(s, "gn", 2) || !strncmp(s, "pn", 2)) memmove(s, s + 1, strlen(s));
  n = strlen(s);
  for (size_t i = 0; i < n; ++i)
    if (s[i] == 'c') s[i] = (i + 1 < n && (s[i + 1] == 'e' || s[i + 1] == 'i' || s[i + 1] == 'y')) ? 's' : 'k';
  if (!n) {
    out[0] = 0;
    arc_free(s);
    return;
  }
  /* rest: vowels out, then h out, then w not followed by a vowel out */
  char* r = arc_malloc(n + 1);
  size_t m = 0;
  for (size_t i = 1; i < n; ++i)
    if (!strchr("aeiouy", s[i])) r[m++] = s[i];
  r[m] = 0;
  size_t m2 = 0;
  for (size_t i = 0; i < m; ++i)
    if (r[i] != 'h') r[m2++] = r[i];
  r[m2] = 0;
  size_t m3 = 0;
  for (size_t i = 0; i < m2; ++i)
    if (!(r[i] == 'w' && !(i + 1 < m2 && strchr("aeiou", r[i + 1])))) r[m3++] = r[i];
  r[m3] = 0;
  char head = s[0];
  if (strchr("aeiouy", head)) head = 'a';
  char* full = arc_malloc(m3 + 2);
  full[0] = head;
  memcpy(full + 1, r, m3 + 1);
  size_t o = 0;
  for (size_t i = 0; full[i]; ++i)
    if (!o || out[o - 1] != full[i]) out[o++] = full[i];
  out[o] = 0;
  arc_free(full);
  arc_free(r);
  arc_free(s);
}

char* arc_at2_phon_key(const char* key) {
  words_t w;
  split(key, &w);
  sb o = {0};
  char* buf = arc_malloc(2 * strlen(key) + 4);
  for (int i = 0; i < w.n; ++i) {
    phon(w.w[i], buf);
    if (i) sb_put(&o, " ", 1);
    sb_puts(&o, buf);
  }
  if (!o.s) sb_put(&o, "", 0);
  arc_free(buf);
  words_free(&w);
  return sb_done(&o);
}

/* ================================================================== word sets */
static const char* IGN_TXT =
    "read reading play playing open show start stop pause resume continue call text send set turn find search look listen "
    "watch launch close skip next previous mute unmute message tell ask remind add remove delete go take put give get buy order book books save "
    "share queue shuffle repeat rewind forward louder quieter volume up down please hey ok okay can could would you me my i want need like let "
    "let's lets some something by from about called named "
    "a an the of to in on at for and or with is it be this that these those his her their our your its every all any one no not "
    "so as into over after before again now then there here what who which when where how why uh um er ah oh yes yeah just do does did have has "
    "had will shall more most some very too also";
static const char* NUMW_TXT =
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen "
    "twenty thirty forty fifty sixty seventy eighty ninety hundred thousand oh";
static words_t g_ign, g_numw;
static arc_once_flag g_sets_once;
static void build_sets(void) {
  split(IGN_TXT, &g_ign);
  split(NUMW_TXT, &g_numw);
}
static void init_sets(void) { arc_once(&g_sets_once, build_sets); }
static int in_set(const words_t* s, const char* w) {
  for (int i = 0; i < s->n; ++i)
    if (!strcmp(s->w[i], w)) return 1;
  return 0;
}
static int is_ign(const char* w) { return in_set(&g_ign, w); }
static int is_num(const char* w) { return in_set(&g_numw, w); }

static char* join(char** w, int a, int b, const char* sep) {
  sb o = {0};
  for (int i = a; i < b; ++i) {
    if (i > a) sb_puts(&o, sep);
    sb_puts(&o, w[i]);
  }
  return sb_done(&o);
}

static char* trim_key(const char* key) {
  init_sets();
  words_t w;
  split(key, &w);
  int i = 0, j = w.n;
  while (i < j && is_ign(w.w[i])) i++;
  while (j > i && is_ign(w.w[j - 1])) j--;
  char* r = join(w.w, i, j, " ");
  words_free(&w);
  return r;
}

char* arc_at2_trim_key(const char* key) { return trim_key(key); }

/* ================================================================== hashed n-gram ids */
static uint32_t crc_tab[256];
static arc_once_flag g_crc_once;
static void build_crc(void) {
  for (uint32_t i = 0; i < 256; ++i) {
    uint32_t c = i;
    for (int k = 0; k < 8; ++k) c = c & 1 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
    crc_tab[i] = c;
  }
}
static void crc_init(void) { arc_once(&g_crc_once, build_crc); }
static uint32_t crc32s(const char* s, size_t n) {
  uint32_t c = 0xFFFFFFFFu;
  for (size_t i = 0; i < n; ++i) c = crc_tab[(c ^ (unsigned char)s[i]) & 255] ^ (c >> 8);
  return c ^ 0xFFFFFFFFu;
}

typedef struct {
  char** s;
  int n, cap;
} strset;
static void ss_add(strset* v, char pre, const char* s, size_t n) {
  if (v->n == v->cap) {
    int nc = v->cap ? 2 * v->cap : 64;
    char** t = arc_malloc(sizeof(char*) * (size_t)nc);
    if (v->n) memcpy(t, v->s, sizeof(char*) * (size_t)v->n);
    arc_free(v->s);
    v->s = t;
    v->cap = nc;
  }
  char* x = arc_malloc(n + 2);
  x[0] = pre;
  memcpy(x + 1, s, n);
  x[n + 1] = 0;
  v->s[v->n++] = x;
}
static int cmp_str(const void* a, const void* b) { return strcmp(*(char* const*)a, *(char* const*)b); }
static int cmp_int(const void* a, const void* b) {
  int x = *(const int*)a, y = *(const int*)b;
  return x < y ? -1 : x > y;
}

#define N_BUCKETS (1 << 18)

int arc_at2_ngram_ids(const char* key, int** ids) {
  crc_init();
  if (!key[0]) {
    *ids = arc_malloc(sizeof(int));
    (*ids)[0] = 0;
    return 1;
  }
  strset f = {0};
  size_t kl = strlen(key);
  char* p = arc_malloc(kl + 3);
  p[0] = ' ';
  memcpy(p + 1, key, kl);
  p[kl + 1] = ' ';
  p[kl + 2] = 0;
  size_t pl = kl + 2;
  for (size_t i = 0; i + 3 <= pl; ++i) ss_add(&f, 'c', p + i, 3);
  for (size_t i = 0; i + 4 <= pl; ++i) ss_add(&f, 'd', p + i, 4);
  char* pk0 = arc_at2_phon_key(key);
  size_t ql = strlen(pk0);
  char* pk = arc_malloc(ql + 3);
  pk[0] = ' ';
  memcpy(pk + 1, pk0, ql);
  pk[ql + 1] = ' ';
  pk[ql + 2] = 0;
  ql += 2;
  for (size_t i = 0; i + 2 <= ql; ++i) ss_add(&f, 'p', pk + i, 2);
  for (size_t i = 0; i + 3 <= ql; ++i) ss_add(&f, 'q', pk + i, 3);
  words_t w;
  split(key, &w);
  for (int i = 0; i < w.n; ++i) ss_add(&f, 'w', w.w[i], strlen(w.w[i]));
  words_free(&w);
  char* ns = arc_malloc(kl + 1);
  size_t k = 0;
  for (size_t i = 0; i < kl; ++i)
    if (key[i] != ' ') ns[k++] = key[i];
  ss_add(&f, 'k', ns, k);
  arc_free(ns);
  qsort(f.s, (size_t)f.n, sizeof(char*), cmp_str);
  int* o = arc_malloc(sizeof(int) * (size_t)f.n);
  int m = 0;
  for (int i = 0; i < f.n; ++i)
    if (!i || strcmp(f.s[i], f.s[i - 1])) o[m++] = (int)(crc32s(f.s[i], strlen(f.s[i])) % N_BUCKETS);
  qsort(o, (size_t)m, sizeof(int), cmp_int);
  for (int i = 0; i < f.n; ++i) arc_free(f.s[i]);
  arc_free(f.s);
  arc_free(p);
  arc_free(pk0);
  arc_free(pk);
  *ids = o;
  return m;
}

/* ================================================================== string features */
typedef struct {
  char g[64][2];
  int n;
} bigrams;   /* sets of 2-char strings of " s " (n <= 63 for keys under 62 chars; longer keys use the heap version) */

static int bg_set(const char* s, char (**out)[2]) {
  size_t l = strlen(s);
  char* p = arc_malloc(l + 3);
  p[0] = ' ';
  memcpy(p + 1, s, l);
  p[l + 1] = ' ';
  p[l + 2] = 0;
  char(*g)[2] = arc_malloc(2 * (l + 2));
  int n = 0;
  for (size_t i = 0; i + 2 <= l + 2; ++i) {
    int dup = 0;
    for (int k = 0; k < n && !dup; ++k) dup = g[k][0] == p[i] && g[k][1] == p[i + 1];
    if (!dup) g[n][0] = p[i], g[n][1] = p[i + 1], n++;
  }
  arc_free(p);
  *out = g;
  return n;
}
static double dice(const char* a, const char* b) {
  char(*ga)[2], (*gb)[2];
  int na = bg_set(a, &ga), nb = bg_set(b, &gb), c = 0;
  for (int i = 0; i < na; ++i)
    for (int j = 0; j < nb; ++j)
      if (ga[i][0] == gb[j][0] && ga[i][1] == gb[j][1]) {
        c++;
        break;
      }
  arc_free(ga);
  arc_free(gb);
  int d = na + nb;
  return 2.0 * c / (d > 1 ? d : 1);
}

/* sound-alike key (skey) */
static char* skey(const char* key) {
  size_t l = strlen(key);
  char* s = arc_malloc(2 * l + 2);
  size_t k = 0;
  for (size_t i = 0; i < l; ++i)
    if (key[i] >= 'a' && key[i] <= 'z') s[k++] = key[i];
  s[k] = 0;
  if (!k) return s;
  static const char* R[][2] = {{"tch", "C"}, {"sch", "sk"}, {"ph", "f"}, {"gh", "g"}, {"ck", "k"}, {"qu", "kw"}, {"wh", "w"}, {"sh", "S"},
                               {"ch", "C"},  {"th", "T"},   {"dg", "j"}, {"kn", "n"}, {"wr", "r"}, {"x", "ks"},  {"q", "k"}};
  for (size_t r = 0; r < sizeof R / sizeof *R; ++r) repl_all(s, R[r][0], R[r][1]);
  size_t n = strlen(s);
  char* o = arc_malloc(n + 1);
  size_t m = 0;
  for (size_t i = 0; i < n; ++i) {
    char c = s[i], nx = i + 1 < n ? s[i + 1] : 0;
    if (c == 'c') c = (nx == 'e' || nx == 'i' || nx == 'y') ? 's' : 'k';
    else if (c == 'g' && (nx == 'e' || nx == 'i' || nx == 'y') && i > 0) c = 'j';
    else if (c == 'h') continue;
    else if (c == 'e' && i == n - 1 && n > 3) continue;
    else if (c == 'y' && i == 0) c = 'y';
    else if (strchr("aeiouy", c)) c = 'A';
    if (m && o[m - 1] == c) continue;
    o[m++] = c;
  }
  o[m] = 0;
  arc_free(s);
  return o;
}
static double psub(char a, char b) {
  if (a == b) return 0.0;
  static const char* G[] = {"bp", "dtT", "gkCj", "fvw", "szSCj", "mn", "lr", "A"};
  for (int g = 0; g < 8; ++g)
    if (strchr(G[g], a) && strchr(G[g], b)) return 0.4;
  return 1.0;
}
static double pindel(char c) { return strchr("Ayw", c) ? 0.5 : 1.0; }
static double sound_sim(const char* x, const char* y) {
  char *a = skey(x), *b = skey(y);
  double r = 0.0;
  int n = (int)strlen(a), m = (int)strlen(b);
  if (n && m) {
    double* prev = arc_malloc(sizeof(double) * (size_t)(m + 1));
    double* cur = arc_malloc(sizeof(double) * (size_t)(m + 1));
    prev[0] = 0.0;
    for (int j = 1; j <= m; ++j) prev[j] = prev[j - 1] + pindel(b[j - 1]);
    for (int i = 1; i <= n; ++i) {
      cur[0] = prev[0] + pindel(a[i - 1]);
      for (int j = 1; j <= m; ++j) {
        double d1 = prev[j] + pindel(a[i - 1]), d2 = cur[j - 1] + pindel(b[j - 1]), d3 = prev[j - 1] + psub(a[i - 1], b[j - 1]);
        double v = d1 < d2 ? d1 : d2;
        cur[j] = v < d3 ? v : d3;
      }
      double* t = prev;
      prev = cur;
      cur = t;
    }
    double wa = 0, wb = 0;
    for (int i = 0; i < n; ++i) wa += pindel(a[i]);
    for (int j = 0; j < m; ++j) wb += pindel(b[j]);
    double w = wa > wb ? wa : wb;
    r = 1.0 - prev[m] / w;
    if (r < 0) r = 0.0;
    arc_free(prev);
    arc_free(cur);
  }
  arc_free(a);
  arc_free(b);
  return r;
}

char* arc_at2_sound_key(const char* key) { return skey(key); }
int arc_at2_only_function_words(const char* key) {
  init_sets();
  words_t w;
  split(key, &w);
  int r = 1;
  for (int i = 0; i < w.n && r; ++i) r = is_ign(w.w[i]) || is_num(w.w[i]);
  words_free(&w);
  return r;
}
double arc_at2_sound_sim(const char* x, const char* y) { return sound_sim(x, y); }

void arc_at2_str_feats(const char* heard, const char* cand, float* f) {
  init_sets();
  char* h = trim_key(heard);
  if (!h[0]) {
    arc_free(h);
    h = arc_strdup(heard);
  }
  for (int i = 0; i < NF; ++i) f[i] = 0.0f;
  if (!h[0] || !cand[0]) {
    arc_free(h);
    return;
  }
  words_t hw, cw;
  split(h, &hw);
  split(cand, &cw);
  double s_full = dice(h, cand);
  char *hp = arc_at2_phon_key(h), *cp = arc_at2_phon_key(cand);
  double s_phon = dice(hp, cp);
  int nh = hw.n, nc = cw.n;
  double* tb = arc_malloc(sizeof(double) * (size_t)(nh * nc + 1));
  double s_tok = -1, cov_h = 0, cov_c = 0;
  for (int i = 0; i < nh; ++i) {
    double rm = -1;
    for (int j = 0; j < nc; ++j) {
      double v = tb[i * nc + j] = dice(hw.w[i], cw.w[j]);
      if (v > rm) rm = v;
    }
    if (rm > s_tok) s_tok = rm;
    cov_h += rm;
  }
  cov_h /= nh;
  for (int j = 0; j < nc; ++j) {
    double cm = -1;
    for (int i = 0; i < nh; ++i)
      if (tb[i * nc + j] > cm) cm = tb[i * nc + j];
    cov_c += cm;
  }
  cov_c /= nc;
  char* buf = arc_malloc(2 * (strlen(h) + strlen(cand)) + 4);
  char** cph = arc_malloc(sizeof(char*) * (size_t)nc);
  for (int j = 0; j < nc; ++j) {
    phon(cw.w[j], buf);
    cph[j] = arc_strdup(buf);
  }
  int eq = 0;
  for (int i = 0; i < nh; ++i) {
    phon(hw.w[i], buf);
    if (!buf[0]) continue;
    for (int j = 0; j < nc; ++j)
      if (!strcmp(buf, cph[j])) {
        eq++;
        break;
      }
  }
  double ph_eq = (double)eq / nh;
  double ratio = arc_nt_seqratio(h, cand);
  double exact = !strcmp(h, cand);
  size_t hl = strlen(h), cl = strlen(cand);
  char *h2 = arc_malloc(hl + 1), *c2 = arc_malloc(cl + 1);
  size_t k = 0;
  for (size_t i = 0; i < hl; ++i)
    if (h[i] != ' ' && h[i] != '\'') h2[k++] = h[i];
  h2[k] = 0;
  k = 0;
  for (size_t i = 0; i < cl; ++i)
    if (cand[i] != ' ' && cand[i] != '\'') c2[k++] = cand[i];
  c2[k] = 0;
  double nospace = !strcmp(h2, c2);
  double partial = 0;
  if (nh < nc)
    for (int i = 0; i + nh <= nc && !partial; ++i) {
      int ok = 1;
      for (int j = 0; j < nh && ok; ++j) ok = !strcmp(cw.w[i + j], hw.w[j]);
      partial = ok;
    }
  /* number words: tuples compared in order */
  int nhn = 0, ncn = 0, same = 1;
  for (int i = 0; i < nh; ++i) nhn += is_num(hw.w[i]);
  for (int j = 0; j < nc; ++j) ncn += is_num(cw.w[j]);
  if (nhn != ncn) same = 0;
  else {
    int i = 0, j = 0;
    while (same && i < nh && j < nc) {
      while (i < nh && !is_num(hw.w[i])) i++;
      while (j < nc && !is_num(cw.w[j])) j++;
      if (i < nh && j < nc) same = !strcmp(hw.w[i], cw.w[j]), i++, j++;
    }
  }
  double num_conf = nhn && ncn && !same;
  double first = !strcmp(hw.w[0], cw.w[0]), last = !strcmp(hw.w[nh - 1], cw.w[nc - 1]);
  double lr = (double)(hl < cl ? hl : cl) / (double)(hl > cl ? hl : cl);
  long dl = (long)hl - (long)cl;
  double snd = (s_phon >= 0.3 || s_full >= 0.3) && labs(dl) < 24 ? sound_sim(h, cand) : 0.0;
  double v[NF] = {s_full, s_phon, s_tok, cov_h, cov_c, ph_eq, ratio, exact, nospace, partial, num_conf, first, last, lr, snd};
  for (int i = 0; i < NF; ++i) f[i] = (float)v[i];
  for (int j = 0; j < nc; ++j) arc_free(cph[j]);
  arc_free(cph);
  arc_free(buf);
  arc_free(h2);
  arc_free(c2);
  arc_free(tb);
  arc_free(hp);
  arc_free(cp);
  words_free(&hw);
  words_free(&cw);
  arc_free(h);
}

/* ================================================================== model */
static const char* KINDS[] = {"other", "person", "organization", "place", "team", "product", "event", "law", "work",
                              "lunar_feature", "spacecraft", "celestial", "mission"};
#define NK 13

static int kind_ix(const char* kind) {
  char k[64];
  snprintf(k, sizeof k, "%s", kind && kind[0] ? kind : "other");
  for (char* p = k; *p; ++p)
    if (*p >= 'A' && *p <= 'Z') *p = (char)(*p + 32);
  static const char* AL[][2] = {{"crew", "person"}, {"vehicle", "spacecraft"}, {"site", "lunar_feature"}, {"org", "organization"},
                                {"work_product", "work"}};
  const char* q = k;
  for (int i = 0; i < 5; ++i)
    if (!strcmp(k, AL[i][0])) q = AL[i][1];
  for (int i = 0; i < NK; ++i)
    if (!strcmp(q, KINDS[i])) return i;
  return 0;
}

struct arc_at2_linker {
  arc_weights* w;
  arc_file* bagf;
  const arc_tensor* bag;   /* [262144, 192] F32, F16 or I8, or [262144, 96] U8 (two 4-bit values, low first, minus 8), in the mapping */
  const float* bag_s;      /* I8, U8: names.bag.scale [262144] */
  int d, d_bag, K;
  float tau, t_link, t_nil;
  const float *mlp_ln_w, *mlp_ln_b, *mlp1_b, *mlp3_b, *kind_emb, *ctx_ln_w, *ctx_ln_b, *ctx_b, *fuse_b, *kh_b, *nb0_b, *nb2_b,
      *nb2_w, *rr0_b, *rr2_b, *rr4_w, *rr4_b, *rn0_b, *rn2_w, *rn2_b;
  const arc_mat *mlp1, *mlp3, *ctx, *fuse, *kh, *nb0, *rr0, *rr2, *rn0;
};

const char* arc_at2_linker_meta(const arc_at2_linker* l, const char* key) { return arc_file_metadata(l->bagf, key); }

static int finite_all(const float* x, int64_t n, const char* path, const char* name) {
  for (int64_t i = 0; i < n; ++i)
    if (!isfinite(x[i])) {
      arc_seterr("%s: %s holds a value that is no number", path, name);
      return 0;
    }
  return 1;
}

arc_at2_linker* arc_at2_linker_load(const char* dir, const char* file) {
  char path[1200];
  arc_at2_linker* l = arc_calloc(sizeof *l);
  snprintf(path, sizeof path, "%s/%s", dir, file ? file : "linker.safetensors");
  if (!(l->w = arc_weights_open(path)) || !(l->bagf = arc_file_open(path))) goto fail;
  l->bag = arc_file_find(l->bagf, "names.bag.weight");
  if (!l->bag || l->bag->ndim != 2 || l->bag->shape[0] != N_BUCKETS || (l->bag->dtype != ARC_F32 && l->bag->dtype != ARC_F16 && l->bag->dtype != ARC_I8 && l->bag->dtype != ARC_U8)) {
    arc_seterr("%s: names.bag.weight missing or not [%d, d]", path, N_BUCKETS);
    goto fail;
  }
  l->d_bag = (int)l->bag->shape[1] * (l->bag->dtype == ARC_U8 ? 2 : 1);
  arc_weights* w = l->w;
  if ((l->bag->dtype == ARC_I8 || l->bag->dtype == ARC_U8) && (!(l->bag_s = arc_weights_f32(w, "names.bag.scale", N_BUCKETS)) || !finite_all(l->bag_s, N_BUCKETS, path, "names.bag.scale"))) goto fail;
  for (int i = 0; l->bag_s && i < N_BUCKETS; ++i)
    if (l->bag_s[i] <= 0) {
      arc_seterr("%s: names.bag.scale holds a value of zero or below", path);
      goto fail;
    }
  int64_t sh[8];
  if (arc_weights_shape(w, "kind_emb.weight", sh) != 2 || sh[0] != NK) {
    arc_seterr("%s: kind_emb.weight", path);
    goto fail;
  }
  l->d = (int)sh[1];
  l->K = ARC_AT2_K;
  int d = l->d, db = l->d_bag;
  const float* lt = arc_weights_f32(w, "log_tau", 1);
  if (!lt || !finite_all(lt, 1, path, "log_tau")) goto fail;
  l->tau = expf(lt[0]);
  if (l->tau > 100.0f) l->tau = 100.0f;
  l->t_link = l->t_nil = 0.5f;
  char tj[1200];
  snprintf(tj, sizeof tj, "%s/tags.json", dir);
  char* js = NULL;
  size_t jn = 0;
  if (!arc_read_file(tj, &js, &jn)) {
    arc_json* j = arc_json_parse(js, jn);
    const arc_json* lc = arc_json_get(j, "linker");
    l->t_link = (float)arc_json_num(arc_json_get(lc, "t_link"), 0.5);
    l->t_nil = (float)arc_json_num(arc_json_get(lc, "t_nil"), 0.5);
    arc_json_free(j);
    arc_free(js);
  }
/* every value must be a number; the name table is left out (it stays on disk until used), its rows are checked in use */
#define F(f, nm, n) if (!(l->f = arc_weights_f32(w, nm, n)) || !finite_all(l->f, n, path, nm)) goto fail
#define M(f, nm, o, k) if (!(l->f = arc_weights_mat(w, nm, o, k)) || (l->f->w && !finite_all(l->f->w, (int64_t)(o) * (k), path, nm))) goto fail
  F(mlp_ln_w, "names.mlp.0.weight", db);
  F(mlp_ln_b, "names.mlp.0.bias", db);
  M(mlp1, "names.mlp.1.weight", d, db);
  F(mlp1_b, "names.mlp.1.bias", d);
  M(mlp3, "names.mlp.3.weight", d, d);
  F(mlp3_b, "names.mlp.3.bias", d);
  F(kind_emb, "kind_emb.weight", NK * d);
  F(ctx_ln_w, "ctx.0.weight", 2 * DT);
  F(ctx_ln_b, "ctx.0.bias", 2 * DT);
  M(ctx, "ctx.1.weight", d, 2 * DT);
  F(ctx_b, "ctx.1.bias", d);
  M(fuse, "fuse.weight", d, 2 * d);
  F(fuse_b, "fuse.bias", d);
  M(kh, "kind_head.weight", NK, d);
  F(kh_b, "kind_head.bias", NK);
  M(nb0, "nil_bi.0.weight", 64, d + 1);
  F(nb0_b, "nil_bi.0.bias", 64);
  F(nb2_w, "nil_bi.2.weight", 64);
  F(nb2_b, "nil_bi.2.bias", 1);
  M(rr0, "rr.0.weight", 64, NF + 3);
  F(rr0_b, "rr.0.bias", 64);
  M(rr2, "rr.2.weight", 64, 64);
  F(rr2_b, "rr.2.bias", 64);
  F(rr4_w, "rr.4.weight", 64);
  F(rr4_b, "rr.4.bias", 1);
  M(rn0, "rr_nil.0.weight", 64, 4 + NF);
  F(rn0_b, "rr_nil.0.bias", 64);
  F(rn2_w, "rr_nil.2.weight", 64);
  F(rn2_b, "rr_nil.2.bias", 1);
#undef F
#undef M
  return l;
fail:
  arc_at2_linker_free(l);
  return NULL;
}

void arc_at2_linker_free(arc_at2_linker* l) {
  if (!l) return;
  arc_weights_close(l->w);
  arc_file_close(l->bagf);
  arc_free(l);
}

void arc_at2_linker_thresholds(const arc_at2_linker* l, float* t_link, float* t_nil) {
  *t_link = l->t_link;
  *t_nil = l->t_nil;
}

/* NameEncoder over n bags: out [n, d] */
static void names_enc(const arc_at2_linker* l, arc_pool* pool, int* const* ids, const int* nids, int n, float* out) {
  int db = l->d_bag, d = l->d;
  float* b = arc_calloc(sizeof(float) * (size_t)n * db);
  for (int i = 0; i < n; ++i) {
    float* r = b + (size_t)i * db;
    for (int k = 0; k < nids[i]; ++k) {
      size_t row = (size_t)ids[i][k] * db;
      if (l->bag->dtype == ARC_F32) {
        const float* e = (const float*)l->bag->data + row;
        for (int c = 0; c < db; ++c) r[c] += e[c];
      } else if (l->bag->dtype == ARC_I8) {
        const int8_t* e = (const int8_t*)l->bag->data + row;
        float q = l->bag_s[ids[i][k]];
        for (int c = 0; c < db; ++c) r[c] += q * e[c];
      } else if (l->bag->dtype == ARC_U8) {
        const uint8_t* e = (const uint8_t*)l->bag->data + row / 2;
        float q = l->bag_s[ids[i][k]];
        for (int c = 0; c < db; c += 2) r[c] += q * ((e[c / 2] & 15) - 8), r[c + 1] += q * ((e[c / 2] >> 4) - 8);
      } else {
        const uint16_t* e = (const uint16_t*)l->bag->data + row;
        for (int c = 0; c < db; ++c) r[c] += arc_half_to_float(e[c]);
      }
    }
    if (nids[i])
      for (int c = 0; c < db; ++c) r[c] /= (float)nids[i];
  }
  arc_layernorm(b, n, db, db, l->mlp_ln_w, l->mlp_ln_b, 1e-5f);
  float* h = arc_malloc(sizeof(float) * (size_t)n * d);
  arc_linear(pool, b, n, db, l->mlp1, l->mlp1_b, h, d, 0);
  arc_gelu(h, (size_t)n * d);
  arc_linear(pool, h, n, d, l->mlp3, l->mlp3_b, out, d, 0);
  arc_free(h);
  arc_free(b);
}

static void l2norm(float* x, int d) {
  float s = 0;
  for (int c = 0; c < d; ++c) s += x[c] * x[c];
  float nn = sqrtf(s);
  if (nn < 1e-12f) nn = 1e-12f;
  for (int c = 0; c < d; ++c) x[c] /= nn;
}

/* ================================================================== lists */
typedef struct {
  char* key;
  int row;     /* first entry */
  int multi;   /* more than one entry */
} kent;
typedef struct {
  kent* e;
  int n, cap;
} kmap;   /* small open hash of keys -> entry set summary */

static uint64_t fnv(const char* s) {
  uint64_t h = 1469598103934665603ULL;
  for (; *s; ++s) h = (h ^ (unsigned char)*s) * 1099511628211ULL;
  return h;
}
static kent* km_find(const kmap* m, const char* k) {
  if (!m->cap) return NULL;
  size_t h = (size_t)(fnv(k) & (uint64_t)(m->cap - 1));
  while (m->e[h].key) {
    if (!strcmp(m->e[h].key, k)) return &m->e[h];
    h = (h + 1) & (size_t)(m->cap - 1);
  }
  return NULL;
}
static void km_add(kmap* m, const char* k, int row) {
  if (2 * (m->n + 1) > m->cap) {
    int nc = m->cap ? 2 * m->cap : 64;
    kent* ne = arc_calloc(sizeof(kent) * (size_t)nc);
    for (int i = 0; i < m->cap; ++i)
      if (m->e[i].key) {
        size_t h = (size_t)(fnv(m->e[i].key) & (uint64_t)(nc - 1));
        while (ne[h].key) h = (h + 1) & (size_t)(nc - 1);
        ne[h] = m->e[i];
      }
    arc_free(m->e);
    m->e = ne;
    m->cap = nc;
  }
  kent* f = km_find(m, k);
  if (f) {
    if (f->row != row) f->multi = 1;
    return;
  }
  size_t h = (size_t)(fnv(k) & (uint64_t)(m->cap - 1));
  while (m->e[h].key) h = (h + 1) & (size_t)(m->cap - 1);
  m->e[h].key = arc_strdup(k);
  m->e[h].row = row;
  m->e[h].multi = 0;
  m->n++;
}
static void km_free(kmap* m) {
  for (int i = 0; i < m->cap; ++i) arc_free(m->e[i].key);
  arc_free(m->e);
}

struct arc_at2_list {
  int n, rows, d;
  char** names;
  char** keys;      /* per row: spoken form */
  char** pkeys;     /* per row: phonetic key */
  unsigned char (*hist)[28];   /* per row: counts of a-z, ', space (snap: difflib quick_ratio bound) */
  int* klen;
  int* row_e;
  int* kind_e;      /* per entry */
  float* E;         /* [rows, d] */
  kmap full, part;  /* AliasIndex */
};

static void hist28(const char* k, unsigned char* h) {
  memset(h, 0, 28);
  for (; *k; ++k) {
    int c = *k >= 'a' && *k <= 'z' ? *k - 'a' : *k == '\'' ? 26 : 27;
    if (h[c] < 255) h[c]++;
  }
}

static char* nospace(const char* s) {
  size_t l = strlen(s);
  char* o = arc_malloc(l + 1);
  size_t k = 0;
  for (size_t i = 0; i < l; ++i)
    if (s[i] != ' ') o[k++] = s[i];
  o[k] = 0;
  return o;
}

arc_at2_list* arc_at2_list_new(arc_at2_linker* l, arc_pool* pool, const arc_name_entry* names, int n) {
  init_sets();
  arc_at2_list* x = arc_calloc(sizeof *x);
  x->n = n;
  x->d = l->d;
  x->names = arc_calloc(sizeof(char*) * (size_t)(n + 1));
  x->kind_e = arc_calloc(sizeof(int) * (size_t)(n + 1));
  int cap = 0;
  for (int i = 0; i < n; ++i) cap += 1 + (names[i].n_aliases > 0 ? names[i].n_aliases : 0);
  x->keys = arc_calloc(sizeof(char*) * (size_t)(cap + 1));
  x->pkeys = arc_calloc(sizeof(char*) * (size_t)(cap + 1));
  x->row_e = arc_calloc(sizeof(int) * (size_t)(cap + 1));
  x->hist = arc_calloc(28 * (size_t)(cap + 1));
  x->klen = arc_calloc(sizeof(int) * (size_t)(cap + 1));
  int** ids = arc_calloc(sizeof(int*) * (size_t)(cap + 1));
  int* nids = arc_calloc(sizeof(int) * (size_t)(cap + 1));
  for (int i = 0; i < n; ++i) {
    x->names[i] = arc_strdup(names[i].name ? names[i].name : "");
    x->kind_e[i] = kind_ix(names[i].kind);
    int r0 = x->rows;
    for (int f = -1; f < names[i].n_aliases; ++f) {
      const char* form = f < 0 ? names[i].name : names[i].aliases[f];
      char* k = arc_at2_spoken(form ? form : "");
      int seen = !k[0];
      for (int r = r0; r < x->rows && !seen; ++r) seen = !strcmp(x->keys[r], k);
      if (seen) {
        arc_free(k);
        continue;
      }
      x->keys[x->rows] = k;
      x->pkeys[x->rows] = arc_at2_phon_key(k);
      x->row_e[x->rows] = i;
      x->klen[x->rows] = (int)strlen(k);
      hist28(k, x->hist[x->rows]);
      nids[x->rows] = arc_at2_ngram_ids(k, &ids[x->rows]);
      x->rows++;
      /* AliasIndex.full: the key and the key without spaces */
      km_add(&x->full, k, i);
      char* ns = nospace(k);
      km_add(&x->full, ns, i);
      arc_free(ns);
    }
    /* AliasIndex.part: sub-phrases of the name's words, not all ignorable / short */
    char* nk = arc_at2_spoken(names[i].name ? names[i].name : "");
    words_t t;
    split(nk, &t);
    for (int len = 1; len < t.n; ++len)
      for (int a = 0; a + len <= t.n; ++a) {
        int all = 1;
        for (int b = a; b < a + len && all; ++b) all = is_ign(t.w[b]) || strlen(t.w[b]) < 3;
        if (all) continue;
        char* k = join(t.w, a, a + len, " ");
        km_add(&x->part, k, i);
        char* ns = nospace(k);
        km_add(&x->part, ns, i);
        arc_free(ns);
        arc_free(k);
      }
    words_free(&t);
    arc_free(nk);
  }
  int R = x->rows, d = l->d;
  x->E = arc_malloc(sizeof(float) * (size_t)(R ? R : 1) * d);
  if (R) names_enc(l, pool, ids, nids, R, x->E);
  for (int r = 0; r < R; ++r) {
    const float* ke = l->kind_emb + (size_t)x->kind_e[x->row_e[r]] * d;
    float* e = x->E + (size_t)r * d;
    for (int c = 0; c < d; ++c) e[c] += ke[c];
    l2norm(e, d);
    arc_free(ids[r]);
  }
  arc_free(ids);
  arc_free(nids);
  for (int64_t c = 0; c < (int64_t)R * d; ++c)
    if (!isfinite(x->E[c])) {
      arc_seterr("the names linker's name table is damaged (a value that is no number): download the linker file again");
      arc_at2_list_free(x);
      return NULL;
    }
  return x;
}

void arc_at2_list_free(arc_at2_list* x) {
  if (!x) return;
  for (int i = 0; i < x->n; ++i) arc_free(x->names[i]);
  for (int r = 0; r < x->rows; ++r) arc_free(x->keys[r]), arc_free(x->pkeys[r]);
  arc_free(x->names);
  arc_free(x->keys);
  arc_free(x->pkeys);
  arc_free(x->row_e);
  arc_free(x->hist);
  arc_free(x->klen);
  arc_free(x->kind_e);
  arc_free(x->E);
  km_free(&x->full);
  km_free(&x->part);
  arc_free(x);
}
int arc_at2_list_size(const arc_at2_list* x) { return x ? x->n : 0; }
const char* arc_at2_list_name(const arc_at2_list* x, int i) { return x && i >= 0 && i < x->n ? x->names[i] : NULL; }
int arc_at2_list_rows(const arc_at2_list* x) { return x ? x->rows : 0; }
const char* arc_at2_list_key(const arc_at2_list* x, int row) { return x->keys[row]; }
int arc_at2_list_entry(const arc_at2_list* x, int row) { return x->row_e[row]; }
const float* arc_at2_list_emb(const arc_at2_list* x) { return x ? x->E : NULL; }

/* ================================================================== linking */
static float gelu1(float x) { return 0.5f * x * (1.0f + erff(x * 0.70710678118654752f)); }

int arc_at2_link_spans(arc_at2_linker* l, arc_pool* pool, const arc_at2_list* x, const float* words, int W, const int (*spans)[2],
                       int S, const char* const* heard, arc_at2_link_res* out) {
  if (S <= 0) return 0;
  int d = l->d, K = l->K;
  float logn = log1pf((float)x->n) / 10.0f;
  float* in = arc_malloc(sizeof(float) * (size_t)S * 2 * DT);
  float* ctx = arc_malloc(sizeof(float) * (size_t)S * d);
  char** hk = arc_malloc(sizeof(char*) * (size_t)S);
  int** ids = arc_malloc(sizeof(int*) * (size_t)S);
  int* nids = arc_malloc(sizeof(int) * (size_t)S);
  for (int s = 0; s < S; ++s) {
    float* mean = in + (size_t)s * 2 * DT;
    float* mx = mean + DT;
    int w0 = spans[s][0], w1 = spans[s][1], cnt = 0;
    for (int c = 0; c < DT; ++c) mean[c] = 0, mx[c] = -1e4f;
    for (int j = 0; j < 8; ++j) {
      int p = w0 + j;
      if (!(p < w1 && p < W)) continue;
      cnt++;
      const float* r = words + (size_t)p * DT;
      for (int c = 0; c < DT; ++c) {
        mean[c] += r[c];
        if (r[c] > mx[c]) mx[c] = r[c];
      }
    }
    for (int c = 0; c < DT; ++c) {
      mean[c] /= (float)(cnt > 1 ? cnt : 1);
      if (!cnt) mx[c] = 0;
    }
    hk[s] = arc_at2_spoken(heard[s]);
    char* tk = trim_key(hk[s]);
    nids[s] = arc_at2_ngram_ids(tk[0] ? tk : hk[s], &ids[s]);
    arc_free(tk);
  }
  arc_layernorm(in, S, 2 * DT, 2 * DT, l->ctx_ln_w, l->ctx_ln_b, 1e-5f);
  arc_linear(pool, in, S, 2 * DT, l->ctx, l->ctx_b, ctx, d, 0);
  arc_gelu(ctx, (size_t)S * d);
  float* kl = arc_malloc(sizeof(float) * (size_t)S * NK);
  arc_linear(pool, ctx, S, d, l->kh, l->kh_b, kl, NK, 0);
  float* hn = arc_malloc(sizeof(float) * (size_t)S * d);
  names_enc(l, pool, ids, nids, S, hn);
  float* cat = arc_malloc(sizeof(float) * (size_t)S * 2 * d);
  for (int s = 0; s < S; ++s) {
    memcpy(cat + (size_t)s * 2 * d, ctx + (size_t)s * d, sizeof(float) * (size_t)d);
    memcpy(cat + (size_t)s * 2 * d + d, hn + (size_t)s * d, sizeof(float) * (size_t)d);
  }
  float* q = arc_malloc(sizeof(float) * (size_t)S * d);
  arc_linear(pool, cat, S, 2 * d, l->fuse, l->fuse_b, q, d, 0);
  /* nil_bi(ctx, logn) */
  float* nbin = arc_malloc(sizeof(float) * (size_t)S * (d + 1));
  for (int s = 0; s < S; ++s) {
    memcpy(nbin + (size_t)s * (d + 1), ctx + (size_t)s * d, sizeof(float) * (size_t)d);
    nbin[(size_t)s * (d + 1) + d] = logn;
  }
  float* nbh = arc_malloc(sizeof(float) * (size_t)S * 64);
  arc_linear(pool, nbin, S, d + 1, l->nb0, l->nb0_b, nbh, 64, 0);
  arc_gelu(nbh, (size_t)S * 64);
  int R = x->rows, n = x->n;
  float* sr = arc_malloc(sizeof(float) * (size_t)(R ? R : 1));
  float* se = arc_malloc(sizeof(float) * (size_t)(n ? n : 1));
  int* br = arc_malloc(sizeof(int) * (size_t)(n ? n : 1));
  int* ord = arc_malloc(sizeof(int) * (size_t)(n ? n : 1));
  for (int s = 0; s < S; ++s) {
    arc_at2_link_res* o = &out[s];
    memset(o, 0, sizeof *o);
    float* qs = q + (size_t)s * d;
    float* kls = kl + (size_t)s * NK;
    /* + softmax(kind logits) @ kind_emb, normalise */
    float km = kls[0];
    for (int c = 1; c < NK; ++c) km = kls[c] > km ? kls[c] : km;
    float ks[NK], ksum = 0;
    for (int c = 0; c < NK; ++c) ksum += ks[c] = expf(kls[c] - km);
    for (int c = 0; c < NK; ++c) ks[c] /= ksum;
    for (int c = 0; c < d; ++c) {
      float a = 0;
      for (int k = 0; k < NK; ++k) a += ks[k] * l->kind_emb[(size_t)k * d + c];
      qs[c] += a;
    }
    l2norm(qs, d);
    memcpy(o->q, qs, sizeof(float) * (size_t)(d < 256 ? d : 256));
    memcpy(o->kind_logits, kls, sizeof(float) * NK);
    float nb = l->nb2_b[0];
    for (int c = 0; c < 64; ++c) nb += nbh[(size_t)s * 64 + c] * l->nb2_w[c];
    if (!n) {
      o->p_not_in_list = 1.0f;
      continue;
    }
    /* bi-encoder over the rows, best row per entry */
    arc_gemm_nt(pool, 1, R, d, qs, d, x->E, d, sr, R, NULL, 0);
    for (int r = 0; r < R; ++r) sr[r] *= l->tau;
    for (int e = 0; e < n; ++e) se[e] = -1e4f, br[e] = -1;
    for (int r = 0; r < R; ++r)
      if (sr[r] > se[x->row_e[r]]) se[x->row_e[r]] = sr[r];
    for (int r = 0; r < R; ++r)
      if (sr[r] >= se[x->row_e[r]] - 1e-6f && r > br[x->row_e[r]]) br[x->row_e[r]] = r;
    int broken = 0;   /* damaged weights: no row scored as a number */
    for (int e = 0; e < n; ++e) broken |= br[e] < 0;
    if (broken) {
      o->p_not_in_list = 1.0f;
      continue;
    }
    int k = n < K ? n : K;
    /* top k: partial selection, descending; exact ties (the same spoken form in two entries) to the higher index, as
     * torch.topk returned them on the reference set */
    for (int e = 0; e < n; ++e) ord[e] = e;
    for (int i = 0; i < k; ++i) {
      int b = i;
      for (int e = i + 1; e < n; ++e)
        if (se[ord[e]] > se[ord[b]] || (se[ord[e]] == se[ord[b]] && ord[e] > ord[b])) b = e;
      int t = ord[i];
      ord[i] = ord[b];
      ord[b] = t;
    }
    float maxbi = se[ord[0]];
    float lsm[NK];
    for (int c = 0; c < NK; ++c) lsm[c] = kls[c] - km - logf(ksum);
    float feats[ARC_AT2_K][NF], lg[ARC_AT2_K + 1], fmax[NF];
    for (int c = 0; c < NF; ++c) fmax[c] = 0.0f;
    for (int j = 0; j < K; ++j) {
      float xin[NF + 3];
      float bi = j < k ? se[ord[j]] : -1e4f;
      xin[0] = bi / 20.0f;
      xin[1] = (bi - maxbi) / 5.0f;
      xin[2] = j < k ? expf(lsm[x->kind_e[ord[j]]]) : 0.0f;
      if (j < k) arc_at2_str_feats(hk[s], x->keys[br[ord[j]]], feats[j]);
      else
        for (int c = 0; c < NF; ++c) feats[j][c] = 0;
      for (int c = 0; c < NF; ++c) {
        xin[3 + c] = feats[j][c];
        if (j < k && feats[j][c] > fmax[c]) fmax[c] = feats[j][c];
      }
      if (j >= k) {
        lg[j] = -1e4f;
        continue;
      }
      float h1[64], h2[64];
      arc_linear(NULL, xin, 1, NF + 3, l->rr0, l->rr0_b, h1, 64, 0);
      for (int c = 0; c < 64; ++c) h1[c] = gelu1(h1[c]);
      arc_linear(NULL, h1, 1, 64, l->rr2, l->rr2_b, h2, 64, 0);
      float v = l->rr4_b[0];
      for (int c = 0; c < 64; ++c) v += gelu1(h2[c]) * l->rr4_w[c];
      lg[j] = v;
    }
    float nin[4 + NF], nh1[64];
    nin[0] = nb / 20.0f;
    nin[1] = logn;
    nin[2] = maxbi / 20.0f;
    nin[3] = 1.0f;
    for (int c = 0; c < NF; ++c) nin[4 + c] = fmax[c];
    arc_linear(NULL, nin, 1, 4 + NF, l->rn0, l->rn0_b, nh1, 64, 0);
    float nv = l->rn2_b[0];
    for (int c = 0; c < 64; ++c) nv += gelu1(nh1[c]) * l->rn2_w[c];
    lg[K] = nv;
    float m = lg[0];
    for (int j = 1; j <= K; ++j) m = lg[j] > m ? lg[j] : m;
    float sum = 0;   /* float accumulation, as torch's softmax: two tied candidates read exactly 0.5 */
    float p[ARC_AT2_K + 1];
    for (int j = 0; j <= K; ++j) sum += p[j] = expf(lg[j] - m);
    for (int j = 0; j <= K; ++j) p[j] = p[j] / sum;
    /* candidates by p, stable */
    int ci[ARC_AT2_K];
    for (int j = 0; j < k; ++j) ci[j] = j;
    for (int i = 1; i < k; ++i) {
      int v = ci[i], j = i - 1;
      while (j >= 0 && p[ci[j]] < p[v]) ci[j + 1] = ci[j], j--;
      ci[j + 1] = v;
    }
    o->n_cand = k;
    for (int j = 0; j < k; ++j) o->cand[j] = ord[ci[j]], o->cand_p[j] = p[ci[j]];
    o->p_not_in_list = p[K];
    if (!isfinite(sum)) o->n_cand = k = 0, o->p_not_in_list = 1.0f;   /* damaged weights: no answer, never a link */
    o->n_bi = k < 5 ? k : 5;
    for (int j = 0; j < o->n_bi; ++j) o->bi[j] = ord[j], o->bi_score[j] = se[ord[j]];
  }
  for (int s = 0; s < S; ++s) arc_free(hk[s]), arc_free(ids[s]);
  arc_free(hk);
  arc_free(ids);
  arc_free(nids);
  arc_free(in);
  arc_free(ctx);
  arc_free(kl);
  arc_free(hn);
  arc_free(cat);
  arc_free(q);
  arc_free(nbin);
  arc_free(nbh);
  arc_free(sr);
  arc_free(se);
  arc_free(br);
  arc_free(ord);
  return 0;
}

const char* arc_at2_state_name(arc_at2_state s) {
  return s == ARC_AT2_LINKED ? "linked" : s == ARC_AT2_NOT_IN_LIST ? "not_in_list" : "abstain";
}

/* AliasIndex.lookup: entry or -1, *via "alias" / "partial" */
static int alias_lookup(const arc_at2_list* x, const char* heard, const char** via) {
  char* sp = arc_at2_spoken(heard);
  char* t = trim_key(sp);
  arc_free(sp);
  int r = -1;
  if (!t[0]) {
    arc_free(t);
    return -1;
  }
  char* ns = nospace(t);
  const char* ks[2] = {t, ns};
  for (int i = 0; i < 2; ++i) {
    kent* f = km_find(&x->full, ks[i]);
    if (f) {
      r = f->multi ? -2 : f->row;
      *via = "alias";
      break;
    }
  }
  if (r == -1)
    for (int i = 0; i < 2; ++i) {
      kent* f = km_find(&x->part, ks[i]);
      if (f && !f->multi && !km_find(&x->full, ks[i])) {
        r = f->row;
        *via = "partial";
        break;
      }
    }
  arc_free(ns);
  arc_free(t);
  return r < 0 ? -1 : r;
}

/* snap_candidates: (entry, score) best first, at most 5 */
static int snap_cands(const arc_at2_list* x, const char* heard, int* ent, float* sc, double* top) {
  char* sp = arc_at2_spoken(heard);
  char* h = trim_key(sp);
  arc_free(sp);
  if (!h[0]) {
    arc_free(h);
    return 0;
  }
  char* mh = arc_at2_phon_key(h);
  double* best = arc_calloc(sizeof(double) * (size_t)(x->n + 1));
  int* first = arc_malloc(sizeof(int) * (size_t)(x->n + 1));   /* insertion order */
  int* order = arc_malloc(sizeof(int) * (size_t)(x->n + 1));
  int no = 0;
  for (int e = 0; e < x->n; ++e) first[e] = -1;
  /* exact top 5 without scoring every row: a row's ratio is at most difflib's quick_ratio (character multiset
   * overlap); it is positive iff the two share a character (then its entry joins the order, as the dict does); a row
   * whose bound is below the current 5th best entry cannot reach the top 5 and is not scored */
  unsigned char hh[28];
  hist28(h, hh);
  int hl = (int)strlen(h);
  int te[5];
  double ts[5];
  int nt = 0;   /* the 5 best entries so far (scores only grow) */
  for (int r = 0; r < x->rows; ++r) {
    int inter = 0;
    for (int c = 0; c < 28; ++c) inter += hh[c] < x->hist[r][c] ? hh[c] : x->hist[r][c];
    int peq = mh[0] && !strcmp(x->pkeys[r], mh);
    if (!inter && !peq) continue;
    int e = x->row_e[r];
    double bound = 2.0 * inter / (double)(hl + x->klen[r]);
    if (peq && bound < 0.9) bound = 0.9;
    if (first[e] < 0) first[e] = no, order[no++] = e;
    double mn = nt == 5 ? ts[0] : -1;
    for (int i = 1; i < nt; ++i) mn = ts[i] < mn ? ts[i] : mn;
    if (nt == 5 && bound < mn) {
      if (best[e] <= 0) best[e] = 1e-300;   /* positive (in the order), below anything shown */
      continue;
    }
    double sc2 = arc_nt_seqratio(h, x->keys[r]);
    if (peq && sc2 < 0.9) sc2 = 0.9;
    if (sc2 > best[e]) {
      best[e] = sc2;
      int i = 0;
      while (i < nt && te[i] != e) i++;
      if (i < nt) ts[i] = sc2;
      else if (nt < 5) te[nt] = e, ts[nt++] = sc2;
      else {
        int m = 0;
        for (int k = 1; k < 5; ++k)
          if (ts[k] < ts[m]) m = k;
        if (sc2 > ts[m]) te[m] = e, ts[m] = sc2;
      }
    }
  }
  /* sorted by -score, stable in insertion order: pick the top 5 */
  int m = 0;
  unsigned char* used = arc_calloc((size_t)no + 1);
  for (; m < 5 && m < no; ++m) {
    int b = -1;
    for (int i = 0; i < no; ++i)
      if (!used[i] && (b < 0 || best[order[i]] > best[order[b]])) b = i;
    used[b] = 1;
    ent[m] = order[b];
    sc[m] = (float)best[order[b]];
  }
  *top = m ? best[order[0]] : 0.0;
  for (int i = 0; m && i < no; ++i)
    if (best[order[i]] > *top) *top = best[order[i]];
  arc_free(used);
  arc_free(best);
  arc_free(first);
  arc_free(order);
  arc_free(mh);
  arc_free(h);
  return m;
}

int arc_at2_names_records(const arc_at2_list* x, const char* const* heard, const arc_at2_link_res* res, int S, float t_link,
                          float t_nil, int snap, arc_at2_name_rec* out) {
  for (int s = 0; s < S; ++s) {
    const arc_at2_link_res* r = &res[s];
    arc_at2_name_rec* o = &out[s];
    memset(o, 0, sizeof *o);
    o->entry = -1;
    o->snap_link_score = -1;
    o->via = "model";
    o->p_not_in_list = r->p_not_in_list;
    if (r->p_not_in_list >= t_nil || !r->n_cand) {
      o->state = ARC_AT2_NOT_IN_LIST;
      o->p = r->p_not_in_list;
    } else if (r->cand_p[0] >= t_link) {
      o->state = ARC_AT2_LINKED;
      o->entry = r->cand[0];
      o->p = r->cand_p[0];
    } else {
      o->state = ARC_AT2_ABSTAIN;
      o->p = r->cand_p[0];
    }
    o->linker_state = o->state;
    if (o->state != ARC_AT2_LINKED) {
      const char* via = NULL;
      int e = alias_lookup(x, heard[s], &via);
      if (e >= 0) o->state = ARC_AT2_LINKED, o->entry = e, o->via = via;
    }
    if (snap) {
      double top = 0;
      o->n_snap = snap_cands(x, heard[s], o->snap, o->snap_score, &top);
      if (o->state != ARC_AT2_LINKED && o->n_snap && top >= 0.85 && !(o->linker_state == ARC_AT2_NOT_IN_LIST && top < 0.97)) {
        o->state = ARC_AT2_LINKED;
        o->entry = o->snap[0];
        o->via = "snap";
        o->snap_link_score = o->snap_score[0];
      }
    }
  }
  return 0;
}
