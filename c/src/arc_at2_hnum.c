/* Spoken English numbers for the Arc Transcriber v2 Hindi head (number placeholders): find the spoken-number runs in
 * the English words (gated by the tag layer's num head), replace each by a placeholder marker the Hindi decoder copies
 * through, and restore every marker afterwards as a Hindi-style number (digits; lakh / crore for large scales).
 * See arc_at2_hnum.h. Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE. */
#define _POSIX_C_SOURCE 200809L
#include "arc_at2_hnum.h"

#include "arc_ctype.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "arc_base.h"

static const char* UNITS[] = {"zero",    "one",     "two",       "three",    "four",    "five",   "six",
                              "seven",   "eight",   "nine",      "ten",      "eleven",  "twelve", "thirteen",
                              "fourteen", "fifteen", "sixteen",  "seventeen", "eighteen", "nineteen"};
static const char* TENS[] = {"twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"};
static const char* SCALE_W[] = {"hundred", "thousand", "million", "billion", "trillion"};
static const double SCALE_V[] = {100, 1e3, 1e6, 1e9, 1e12};
static const char* ORDINALS[] = {"first",      "second",     "third",      "fourth",     "fifth",       "sixth",
                                 "seventh",    "eighth",     "ninth",      "tenth",      "eleventh",    "twelfth",
                                 "thirteenth", "fourteenth", "fifteenth",  "sixteenth",  "seventeenth", "eighteenth",
                                 "nineteenth", "twentieth",  "thirtieth",  "fortieth",   "fiftieth",    "sixtieth",
                                 "seventieth", "eightieth",  "ninetieth",  "hundredth",  "thousandth",  "millionth",
                                 "billionth"};

static int unit_of(const char* w) {
  for (int i = 0; i < 20; ++i)
    if (!strcmp(w, UNITS[i])) return i;
  return -1;
}
static int tens_of(const char* w) {
  for (int i = 0; i < 8; ++i)
    if (!strcmp(w, TENS[i])) return 10 * (i + 2);
  return -1;
}
static double scale_of(const char* w) {
  for (int i = 0; i < 5; ++i)
    if (!strcmp(w, SCALE_W[i])) return SCALE_V[i];
  return 0;
}
static int is_ordinal(const char* w) {
  for (size_t i = 0; i < sizeof ORDINALS / sizeof *ORDINALS; ++i)
    if (!strcmp(w, ORDINALS[i])) return 1;
  return 0;
}

/* Python's \w on the bytes we see: ASCII letters, digits, '_', and any non-ASCII byte (letters of other scripts) */
static int is_w(unsigned char c) { return arc_isalnum(c) || c == '_' || c >= 0x80; }

/* _core: (lead non-word chars, core, tail non-word chars); the core keeps inner punctuation */
static void core_of(const char* w, size_t* lead, size_t* core, size_t* tail) {
  size_t n = strlen(w), a = 0, b = n;
  while (a < n && !is_w((unsigned char)w[a])) a++;
  while (b > a && !is_w((unsigned char)w[b - 1])) b--;
  *lead = a;
  *core = b - a;
  *tail = n - b;
}

static char* lower_dup(const char* s, size_t n) {
  char* o = arc_malloc(n + 1);
  for (size_t i = 0; i < n; ++i) o[i] = (char)arc_tolower((unsigned char)s[i]);
  o[n] = 0;
  return o;
}

static int is_numword(const char* c) {
  if (unit_of(c) >= 0 || tens_of(c) >= 0 || scale_of(c) > 0) return 1;
  if (strchr(c, '-')) {
    char buf[128];
    snprintf(buf, sizeof buf, "%s", c);
    char* save = NULL;
    int any = 0;
    /* Python's split('-') keeps empty parts, which are not number words */
    for (char *p = buf, *q; p; p = q) {
      q = strchr(p, '-');
      if (q) *q++ = 0;
      if (!(unit_of(p) >= 0 || tens_of(p) >= 0)) return 0;
      any = 1;
    }
    (void)save;
    return any;
  }
  return 0;
}

/* ------------------------------------------------------------------------------------------- one additive number */
enum { L_NONE, L_UNIT, L_TEEN, L_TENS, L_HUNDRED, L_SCALE };
typedef struct {
  double total, cur, top;
  int last;
} chunk;

static int chunk_add(chunk* c, const char* w) {
  int u = unit_of(w);
  if (u >= 0) {
    int kind = u < 10 ? L_UNIT : L_TEEN, ok;
    if (kind == L_UNIT && u > 0) ok = c->last == L_NONE || c->last == L_HUNDRED || c->last == L_SCALE || c->last == L_TENS;
    else ok = c->last == L_NONE || c->last == L_HUNDRED || c->last == L_SCALE;
    if (!ok) return 0;
    if (u == 0 && c->last != L_NONE) return 0;
    c->cur += u;
    c->last = kind;
    return 1;
  }
  int t = tens_of(w);
  if (t >= 0) {
    if (!(c->last == L_NONE || c->last == L_HUNDRED || c->last == L_SCALE)) return 0;
    c->cur += t;
    c->last = L_TENS;
    return 1;
  }
  if (!strcmp(w, "hundred")) {
    if (((c->last == L_UNIT || c->last == L_TEEN) && c->cur > 0 && c->cur < 100) ||
        (c->last == L_TENS && fmod(c->cur, 100) >= 20)) {
      c->cur *= 100;
      c->last = L_HUNDRED;
      return 1;
    }
    return 0;
  }
  double sc = scale_of(w);
  if (sc > 0) {
    if (c->cur == 0 && c->total == 0) return 0;
    if (c->last == L_SCALE) return 0;
    if (c->total != 0 && sc > c->top) c->total = (c->total + c->cur) * sc;
    else c->total += (c->cur > 1 ? c->cur : 1) * sc;
    if (sc > c->top) c->top = sc;
    c->cur = 0;
    c->last = L_SCALE;
    return 1;
  }
  return 0;
}

static void int_str(double v, char* out, size_t cap) { snprintf(out, cap, "%.0f", v); }

/* parse_run: lower-cased run words -> s (value string), v, big, parts (the chunks' digit strings, *np of them; -1: none) */
static int parse_run(char** cores, int nc, char* s, size_t scap, double* v, int* big, char parts[][64], int* np) {
  char* toks[256];
  char* store[64];
  int nt = 0, ns = 0;
  for (int i = 0; i < nc && ns < 64; ++i) {
    char* d = arc_strdup(cores[i]);
    store[ns++] = d;
    if (strchr(d, '-')) {
      for (char *p = d, *q; p && nt < 256; p = q) {
        q = strchr(p, '-');
        if (q) *q++ = 0;
        toks[nt++] = p;
      }
    } else if (nt < 256)
      toks[nt++] = d;
  }
  chunk ch[64];
  int nch = 0, rc = 0, have_dec = 0;
  char dec[64] = "";
  chunk cur = {0};
  *big = 0;
  *np = -1;
  for (int i = 0; i < nt;) {
    const char* w = toks[i];
    if (!strcmp(w, "and")) {
      i++;
      continue;
    }
    if (!strcmp(w, "point")) {
      have_dec = 1;
      dec[0] = 0;
      i++;
      while (i < nt && unit_of(toks[i]) >= 0 && unit_of(toks[i]) < 10 && strlen(dec) < 60) {
        size_t l = strlen(dec);
        dec[l] = (char)('0' + unit_of(toks[i]));
        dec[l + 1] = 0;
        i++;
      }
      if (i < nt && scale_of(toks[i]) >= 1e6 && dec[0]) {
        char b[160];
        snprintf(b, sizeof b, "%.0f.%s", cur.cur, dec);
        double base = strtod(b, NULL) * scale_of(toks[i]) + cur.total;
        *big = 1;
        if (base == floor(base)) int_str(nearbyint(base), s, scap);
        else snprintf(s, scap, "%g", base);
        *v = base;
        rc = 1;
        goto out;
      }
      break;
    }
    double sc = scale_of(w);
    if (sc >= 1000) *big = 1;
    if (sc >= 1000 && (cur.total + cur.cur) == 0 && nch) goto out;
    if (!chunk_add(&cur, w)) {
      if (cur.last == L_NONE) goto out;
      if (nch < 64) ch[nch++] = cur;
      memset(&cur, 0, sizeof cur);
      if (!chunk_add(&cur, w)) goto out;
    }
    i++;
  }
  if (cur.last != L_NONE && nch < 64) ch[nch++] = cur;
  if (!nch) goto out;
  if (nch > 1)
    for (int k = 0; k < nch; ++k)
      if (ch[k].total != 0) goto out;
  {
    size_t k = 0;
    s[0] = 0;
    for (int c = 0; c < nch; ++c) {
      char d[64];
      int_str(ch[c].total + ch[c].cur, d, sizeof d);
      if (c < 64) snprintf(parts[c], 64, "%s", d);
      k += (size_t)snprintf(s + k, k < scap ? scap - k : 0, "%s", d);
    }
    *np = nch;
    if (have_dec && dec[0]) {
      if (nch > 1) goto out;
      k += (size_t)snprintf(s + k, k < scap ? scap - k : 0, ".%s", dec);
    }
    *v = strtod(s, NULL);
    rc = 1;
  }
out:
  for (int i = 0; i < ns; ++i) arc_free(store[i]);
  return rc;
}

static int clockish(const char* g) {
  if (!g || !*g) return 0;
  char* l = lower_dup(g, strlen(g));
  int r = strstr(l, "clock") || strstr(l, "time");
  arc_free(l);
  return r;
}

int arc_at2_number_runs(const char* const* words, int n, const char* const* gate, int n_gate, arc_at2_numrun* out,
                        int cap) {
  int no = 0;
  for (int i = 0; i < n;) {
    size_t a, c, t;
    core_of(words[i], &a, &c, &t);
    char* c0 = lower_dup(words[i] + a, c);
    if (!is_numword(c0)) {
      arc_free(c0);
      i++;
      continue;
    }
    char* cores[256];
    int nc = 0, j = i;
    cores[nc++] = c0;
    size_t last_tail = t;
    const char* last_tail_s = words[i] + a + c;
    while (j + 1 < n && nc < 255) {
      /* last_tail.strip(" ") must be empty: only spaces after the core */
      int clean = 1;
      for (size_t q = 0; q < last_tail; ++q)
        if (last_tail_s[q] != ' ') clean = 0;
      if (!clean) break;
      size_t a2, c2, t2;
      core_of(words[j + 1], &a2, &c2, &t2);
      char* l2 = lower_dup(words[j + 1] + a2, c2);
      int take = is_numword(l2);
      if (!take && (!strcmp(l2, "and") || !strcmp(l2, "point")) && j + 2 < n) {
        size_t a3, c3, t3;
        core_of(words[j + 2], &a3, &c3, &t3);
        /* is_numword(_core(words[j + 2])[1]): the core as written (is_numword lower-cases) */
        char* l3 = lower_dup(words[j + 2] + a3, c3);
        take = is_numword(l3);
        arc_free(l3);
      }
      if (!take) {
        arc_free(l2);
        break;
      }
      cores[nc++] = l2;
      j++;
      last_tail = t2;
      last_tail_s = words[j] + a2 + c2;
    }
    char* nxt = NULL;
    if (j + 1 < n) {
      size_t a4, c4, t4;
      core_of(words[j + 1], &a4, &c4, &t4);
      nxt = lower_dup(words[j + 1] + a4, c4);
    } else
      nxt = arc_strdup("");
    const char* last_part = strrchr(nxt, '-') ? strrchr(nxt, '-') + 1 : nxt;
    if (is_ordinal(nxt) || is_ordinal(last_part)) {
      arc_free(nxt);
      for (int k = 0; k < nc; ++k) arc_free(cores[k]);
      i = j + 2;
      continue;
    }
    arc_free(nxt);
    char s[160], parts[64][64];
    double v = 0;
    int big = 0, np = -1;
    if (parse_run(cores, nc, s, sizeof s, &v, &big, parts, &np)) {
      int keep = v >= 10 || strchr(s, '.');
      int gated = !gate;
      for (int k = i; gate && k <= j; ++k)
        if (k < n_gate && gate[k] && gate[k][0]) gated = 1;
      if (keep && gated) {
        int cl = 0;
        for (int k = i; gate && k <= j; ++k)
          if (k < n_gate && clockish(gate[k])) cl = 1;
        if (cl && np == 2 && strlen(parts[1]) == 2 && atoi(parts[1]) < 60 && atoi(parts[0]) <= 24) {
          snprintf(s, sizeof s, "%s:%s", parts[0], parts[1]);
          big = 0;
        }
        if (no < cap) {
          out[no].i0 = i;
          out[no].i1 = j + 1;
          snprintf(out[no].s, sizeof out[no].s, "%s", s);
          out[no].v = v;
          out[no].big = big;
        }
        no++;
      }
    }
    for (int k = 0; k < nc; ++k) arc_free(cores[k]);
    i = j + 1;
  }
  return no;
}

/* f"{x:.4f}".rstrip("0").rstrip(".") */
static void f4(double x, char* o, size_t cap) {
  snprintf(o, cap, "%.4f", x);
  size_t l = strlen(o);
  while (l && o[l - 1] == '0') o[--l] = 0;
  while (l && o[l - 1] == '.') o[--l] = 0;
}

char* arc_at2_hindi_number(const char* s, double v, int big) {
  char b[200];
  if ((strchr(s, '.') || strchr(s, ':')) && !big) return arc_strdup(s);
  if (big && v >= 1e5) {
    char x[100];
    if (v >= 1e12) {
      f4(v / 1e12, x, sizeof x);
      snprintf(b, sizeof b, "%s \xE0\xA4\xB2\xE0\xA4\xBE\xE0\xA4\x96 \xE0\xA4\x95\xE0\xA4\xB0\xE0\xA5\x8B\xE0\xA4\xA1\xE0\xA4\xBC", x);
      return arc_strdup(b);
    }
    if (v >= 1e7) {
      f4(v / 1e7, x, sizeof x);
      snprintf(b, sizeof b, "%s \xE0\xA4\x95\xE0\xA4\xB0\xE0\xA5\x8B\xE0\xA4\xA1\xE0\xA4\xBC", x);
      return arc_strdup(b);
    }
    f4(v / 1e5, x, sizeof x);
    snprintf(b, sizeof b, "%s \xE0\xA4\xB2\xE0\xA4\xBE\xE0\xA4\x96", x);
    return arc_strdup(b);
  }
  if (v == floor(v)) {
    int_str(v, b, sizeof b);
    return arc_strdup(b);
  }
  return arc_strdup(s);
}

static const char* NUM_MARK[ARC_AT2_NUM_MARKERS] = {"$", "\xC2\xA3", "\xE2\x82\xAC", "\xC2\xA5"};   /* $ £ € ¥ */

int arc_at2_num_rewrite(const char* const* words, int n, const char* const* gate, int n_gate, char*** out, int* n_out,
                        char** restore) {
  arc_at2_numrun runs[64];
  int nr = arc_at2_number_runs(words, n, gate, n_gate, runs, 64);
  if (nr > 64) nr = 64;
  char** o = arc_calloc(sizeof(char*) * (size_t)(n + 1));
  int k = 0, no = 0, nn = 0;
  for (int m = 0; m < ARC_AT2_NUM_MARKERS; ++m) restore[m] = NULL;
  for (int r = 0; r < nr; ++r) {
    for (; k < runs[r].i0; ++k) o[no++] = arc_strdup(words[k]);
    size_t a0, c0, t0, a1, c1, t1;
    core_of(words[runs[r].i0], &a0, &c0, &t0);
    core_of(words[runs[r].i1 - 1], &a1, &c1, &t1);
    const char* tail = words[runs[r].i1 - 1] + a1 + c1;
    const char* mid;
    char* restored = NULL;
    if (nn < ARC_AT2_NUM_MARKERS) {
      mid = NUM_MARK[nn];
      restored = arc_at2_hindi_number(runs[r].s, runs[r].v, runs[r].big);
    } else
      mid = runs[r].s;
    size_t len = a0 + strlen(mid) + t1 + 1;
    char* w = arc_malloc(len);
    memcpy(w, words[runs[r].i0], a0);
    memcpy(w + a0, mid, strlen(mid));
    memcpy(w + a0 + strlen(mid), tail, t1);
    w[len - 1] = 0;
    o[no++] = w;
    if (restored) restore[nn++] = restored;
    k = runs[r].i1;
  }
  for (; k < n; ++k) o[no++] = arc_strdup(words[k]);
  *out = o;
  *n_out = no;
  return nn;
}

void arc_at2_words_free(char** w, int n) {
  if (!w) return;
  for (int i = 0; i < n; ++i) arc_free(w[i]);
  arc_free(w);
}
