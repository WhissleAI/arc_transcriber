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

/* the spoken-number run that starts at word i (a number word): *end = the word after it, whatever comes back.
 * 1: a value (out filled), 0: no usable number (an ordinal follows, or the words do not make one number) */
static int run_at(const char* const* words, int n, int i, const char* const* gate, int n_gate, arc_at2_numrun* out, int* end) {
  size_t a, c, t;
  core_of(words[i], &a, &c, &t);
  char* cores[256];
  int nc = 0, j = i;
  cores[nc++] = lower_dup(words[i] + a, c);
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
  int ord = is_ordinal(nxt) || is_ordinal(last_part), ok = 0;
  arc_free(nxt);
  *end = ord ? j + 2 : j + 1;
  if (!ord) {
    char s[160], parts[64][64];
    double v = 0;
    int big = 0, np = -1;
    if (parse_run(cores, nc, s, sizeof s, &v, &big, parts, &np)) {
      int cl = 0;
      for (int k = i; gate && k <= j; ++k)
        if (k < n_gate && clockish(gate[k])) cl = 1;
      if (cl && np == 2 && strlen(parts[1]) == 2 && atoi(parts[1]) < 60 && atoi(parts[0]) <= 24) {
        snprintf(s, sizeof s, "%s:%s", parts[0], parts[1]);
        big = 0;
      }
      out->i0 = i;
      out->i1 = j + 1;
      snprintf(out->s, sizeof out->s, "%s", s);
      out->v = v;
      out->big = big;
      out->parts = np;
      ok = 1;
    }
  }
  for (int k = 0; k < nc; ++k) arc_free(cores[k]);
  return ok;
}

static char* core_low(const char* w) {
  size_t a, c, t;
  core_of(w, &a, &c, &t);
  return lower_dup(w + a, c);
}
static int numword_at(const char* w) {
  char* l = core_low(w);
  int r = is_numword(l);
  arc_free(l);
  return r;
}

int arc_at2_number_runs(const char* const* words, int n, const char* const* gate, int n_gate, arc_at2_numrun* out,
                        int cap) {
  int no = 0;
  for (int i = 0; i < n;) {
    if (!numword_at(words[i])) {
      i++;
      continue;
    }
    arc_at2_numrun r;
    int end, ok = run_at(words, n, i, gate, n_gate, &r, &end);
    if (ok && (r.v >= 10 || strchr(r.s, '.'))) {
      int gated = !gate;
      for (int k = i; gate && k < r.i1; ++k)
        if (k < n_gate && gate[k] && gate[k][0]) gated = 1;
      if (gated) {
        if (no < cap) out[no] = r;
        no++;
      }
    }
    i = end;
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

/* ------------------------------------------------------------------------------- every number, digit for digit (1.8.4) */
/* a word cut into what stays outside the marker (opening quotes, sentence punctuation) and the number as written */
static void written_cut(const char* w, size_t* lead, size_t* len) {
  size_t n = strlen(w), a = 0, b = n;
  for (;;) {
    if (a < b && strchr("\"'[", w[a])) a++;
    else if (!strncmp(w + a, "\xE2\x80\x9C", 3) || !strncmp(w + a, "\xE2\x80\x98", 3)) a += 3;
    else if (a < b && w[a] == '(' && !memchr(w + a, ')', b - a)) a++;
    else break;
  }
  for (;;) {
    if (b > a && strchr(".,?!;:\"']", w[b - 1])) b--;
    else if (b >= a + 3 && (!strncmp(w + b - 3, "\xE2\x80\x9D", 3) || !strncmp(w + b - 3, "\xE2\x80\x99", 3) || !strncmp(w + b - 3, "\xE2\x80\xA6", 3))) b -= 3;
    else if (b > a && w[b - 1] == ')' && !memchr(w + a, '(', b - a)) b--;
    else break;
  }
  *lead = a;
  *len = b - a;
}

static int has_digit(const char* s) {
  for (; *s; ++s)
    if (*s >= '0' && *s <= '9') return 1;
  return 0;
}

enum { D_NONE, D_SPOKEN, D_OH, D_TIMES, D_WRITTEN };
/* one word as part of a run of digits: its digits (spoken ones, "five-five-five" too) or the digits as written */
static int digit_word(const char* w, char* out, size_t cap, int* times) {
  size_t a, c;
  out[0] = 0;
  if (has_digit(w)) {
    written_cut(w, &a, &c);
    if (c >= cap) return D_NONE;
    memcpy(out, w + a, c);
    out[c] = 0;
    for (size_t i = 0; i < c; ++i)
      if (!strchr("0123456789-.()+/", out[i])) return D_NONE;   /* an amount, a time, a code: a number of its own */
    return D_WRITTEN;
  }
  char* l = core_low(w);
  int r = D_NONE;
  if (!strcmp(l, "double") || !strcmp(l, "triple")) *times = l[0] == 'd' ? 2 : 3, r = D_TIMES;
  else if (!strcmp(l, "oh") || !strcmp(l, "o")) snprintf(out, cap, "0"), r = D_OH;
  else {
    size_t k = 0;
    r = *l ? D_SPOKEN : D_NONE;
    for (char *p = l, *q; p && r; p = q) {
      q = strchr(p, '-');
      if (q) *q++ = 0;
      int u = unit_of(p);
      if (!strcmp(p, "oh") || (k && !strcmp(p, "o"))) u = 0;
      if (u < 0 || u > 9 || k + 1 >= cap) r = D_NONE;
      else out[k++] = (char)('0' + u), out[k] = 0;
    }
  }
  arc_free(l);
  return r;
}

/* the text after a word's number, and what it says: 0 nothing, 1 a comma or a dash (a group of digits ends), 2 other */
static const char* tail_of(const char* w) {
  size_t a, c, t;
  if (has_digit(w)) written_cut(w, &a, &c);
  else core_of(w, &a, &c, &t);
  return w + a + c;
}
static int word_tail(const char* w) {
  const char* s = tail_of(w);
  return !*s ? 0 : !strcmp(s, ",") || !strcmp(s, "-") || !strcmp(s, "\xE2\x80\x93") || !strcmp(s, "\xE2\x80\x94") ? 1 : 2;
}
static int tens_at(const char* w) {
  char* l = core_low(w);
  int r = tens_of(l);
  arc_free(l);
  return r;
}
static int is_word(const char* w, const char* x) {
  char* l = core_low(w);
  int r = !strcmp(l, x);
  arc_free(l);
  return r;
}
static int scale_word(const char* w) {
  char* l = core_low(w);
  int r = -1;
  for (int i = 0; i < 5; ++i)
    if (!strcmp(l, SCALE_W[i])) r = i;
  arc_free(l);
  return r;
}

/* the run of digits that starts at word i: a phone or card number, a code. Returns the word after it (i: none here). */
static int digit_run(const char* const* w, int n, int i, char* text, size_t cap) {
  char b[256], cur[1024] = "";
  size_t k = 0;
  int j = i, nd = 0, end = i, times = 0, written = 0, sep = 0, prev = D_NONE, doubled = 0;
  while (j < n) {
    int x = 1, j0 = j, kind = digit_word(w[j], b, sizeof b, &times);
    if (kind == D_TIMES) {
      if (j + 1 >= n || word_tail(w[j])) break;
      x = times;
      kind = digit_word(w[j + 1], b, sizeof b, &times);
      if ((kind != D_SPOKEN && kind != D_OH && kind != D_WRITTEN) || strlen(b) != 1) break;
      j++;
    } else if (kind == D_OH && nd == 0) {   /* "oh" opens a number only right before a digit */
      char b2[256];
      if (j + 1 >= n || word_tail(w[j]) || digit_word(w[j + 1], b2, sizeof b2, &times) == D_NONE) break;
    } else if (kind == D_NONE) {
      if (nd && sep == 0 && prev == D_SPOKEN && is_word(w[j], "point") && !word_tail(w[j]) && j + 1 < n && !strchr(cur, '.') &&
          digit_word(w[j + 1], b, sizeof b, &times) == D_SPOKEN && k + 2 < sizeof cur) {
        cur[k++] = '.', cur[k] = 0;
        j++;
        continue;
      }
      break;
    }
    if (nd && kind == D_WRITTEN && sep == 1 && prev == D_WRITTEN) break;                /* "in 2019, 2020": two numbers */
    if ((kind != D_WRITTEN || nd) && j + 1 < n && !word_tail(w[j]) && scale_word(w[j + 1]) >= 0) break;   /* "... five hundred" */
    size_t l = strlen(b);
    if (k + 3 + l * (size_t)x >= sizeof cur) break;
    if (nd && sep == 1) cur[k++] = strchr(tail_of(w[j0 - 1]), ',') ? ',' : '-';
    if (nd && ((sep == 1 && cur[k - 1] == ',') || (sep == 0 && (kind == D_WRITTEN || prev == D_WRITTEN)))) cur[k++] = ' ';
    for (int q = 0; q < x; ++q) memcpy(cur + k, b, l), k += l;
    cur[k] = 0;
    for (size_t q = 0; q < l; ++q) nd += (b[q] >= '0' && b[q] <= '9') * x;
    written |= kind == D_WRITTEN;
    doubled |= x > 1;
    prev = kind;
    sep = word_tail(w[j]);
    end = ++j;
    if (sep == 2) break;
  }
  if (end == i || !(nd >= 3 || written || doubled) || k >= cap) return i;
  while (k && strchr(".,- ", cur[k - 1])) cur[--k] = 0;
  snprintf(text, cap, "%s", cur);
  return end;
}

/* hundred, thousand, million, billion, trillion after written digits */
static const char* SCALE_HI[] = {"सौ", "हज़ार", "मिलियन", "बिलियन", "ट्रिलियन"};

static int ordinal_value(const char* c) {   /* "third", "twenty-first" -> 3, 21; 0: none */
  static const int V[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 30, 40, 50, 60, 70, 80, 90, 100, 1000, 1000000, 1000000000};
  const char* d = strchr(c, '-');
  int t = 0;
  if (d) {
    char b[32];
    if (d - c >= 31) return 0;
    snprintf(b, sizeof b, "%.*s", (int)(d - c), c);
    if ((t = tens_of(b)) < 0) return 0;
    c = d + 1;
  }
  for (size_t i = 0; i < sizeof ORDINALS / sizeof *ORDINALS; ++i)
    if (!strcmp(c, ORDINALS[i])) return !t || V[i] < 10 ? t + V[i] : 0;
  return 0;
}

/* "a million", "half a million", "two and a half million" at i (thousand: not without "half"; all: "a hundred", "a thousand"
 * too): the words' end and the value, 0: not that */
static int scale_phrase(const char* const* w, int n, int i, int all, double* v) {
  double f = 1;
  int j = i;
  if (is_word(w[j], "half")) f = .5, j++;
  else if (numword_at(w[j])) {
    char* l = core_low(w[j]);
    int u = unit_of(l);
    arc_free(l);
    if (u < 1 || j + 3 >= n || !is_word(w[j + 1], "and") || !is_word(w[j + 2], "a") || !is_word(w[j + 3], "half")) return 0;
    f = u + .5;
    j += 4;
    if (j < n && is_word(w[j], "a")) return 0;
  }
  if (f == .5 || j == i) {
    if (j >= n || !is_word(w[j], "a")) return 0;
    j++;
  }
  if (j >= n || (j > i && *tail_of(w[j - 1]))) return 0;
  int k = scale_word(w[j]);
  if (k < 0 || (f == 1 && k < 2 && !all) || (j + 1 < n && !*tail_of(w[j]) && numword_at(w[j + 1]))) return 0;
  *v = f * SCALE_V[k];
  return j + 1;
}
static const char* nth_end(int v) { return v / 10 % 10 == 1 ? "th" : v % 10 == 1 ? "st" : v % 10 == 2 ? "nd" : v % 10 == 3 ? "rd" : "th"; }
/* "twenty" "sixth" at i: 26; 0: not that */
static int tens_ordinal(const char* const* w, int i) {
  int t = tens_at(w[i]);
  if (t <= 0 || *tail_of(w[i])) return 0;
  char* l = core_low(w[i + 1]);
  int o = strchr(l, '-') ? 0 : ordinal_value(l);
  arc_free(l);
  return o > 0 && o < 10 ? t + o : 0;
}
static int gated(const char* const* gate, int n_gate, int a, int b) {
  for (int k = a; gate && k < b && k < n_gate; ++k)
    if (gate[k] && gate[k][0]) return 1;
  return 0;
}
/* "3D", "Q1", "T20", "10-K", "20th", "5pm": a word with a small number in it */
static int letters_too(const char* w) {
  int d = 0, a = 0;
  for (; *w; ++w) d += *w >= '0' && *w <= '9', a |= arc_isalpha((unsigned char)*w) != 0;
  return a && d < 4;
}

#define SPAN_TEXT 1100
int arc_at2_number_spans(const char* const* w, int n, const char* const* gate, int n_gate, int all, arc_at2_numspan* out, int cap) {
  int no = 0, prev_chain = 0;   /* the last span is a row of digits */
  for (int i = 0; i < n;) {
    char t[SPAN_TEXT];
    int row = 0, next = no > 0 && no <= cap && out[no - 1].i1 == i && prev_chain && word_tail(w[i - 1]) < 2;   /* right after one */
    if (next && i + 1 < n && !word_tail(w[i]) && (is_word(w[i], "oh") || is_word(w[i], "o")) && numword_at(w[i + 1])) {   /* "... eighty eight oh three" */
      size_t l = strlen(out[no - 1].text);
      char* x = arc_malloc(l + 4);
      snprintf(x, l + 4, "%s%s0", out[no - 1].text, word_tail(w[i - 1]) ? ", " : "");
      arc_free(out[no - 1].text);
      out[no - 1].text = x;
      out[no - 1].i1 = ++i;
      out[no - 1].tail = tail_of(w[i - 1]);
      continue;
    }
    int e = digit_run(w, n, i, t, SPAN_TEXT - 64), chain = e > i, written = has_digit(w[i]);
    double sv = 0;
    int se = chain || written ? 0 : scale_phrase(w, n, i, all, &sv);
    int nth = !chain && !se && !written && i + 1 < n ? tens_ordinal(w, i) : 0;   /* "twenty sixth" */
    if (nth && !all) {
      i += 2;
      continue;
    }
    if (!chain && written && !all && letters_too(w[i])) {   /* the check looks after it */
      i++;
      continue;
    }
    if (!chain && written) {   /* an amount, a time, a code: as written */
      size_t a, c;
      written_cut(w[i], &a, &c);
      if (c > SPAN_TEXT - 64) return -1;
      memcpy(t, w[i] + a, c);
      t[c] = 0;
      e = i + 1;
    } else if (se) {
      char* h = arc_at2_hindi_number("", sv, sv >= 1e5);
      snprintf(t, sizeof t, "%s", h);
      arc_free(h);
      e = se;
    } else if (nth) {
      snprintf(t, sizeof t, "%d%s", nth, nth_end(nth));
      e = i + 2;
    } else if (!chain && numword_at(w[i])) {
      arc_at2_numrun r;
      int ok = run_at(w, n, i, gate, n_gate, &r, &e);
      for (int q = e - 1; !ok && q > i; --q)   /* two numbers in a row ("... fifty four and two thousand ..."): the first */
        if (!is_word(w[q - 1], "and") && !is_word(w[q - 1], "point") && run_at(w, q, i, gate, n_gate, &r, &e)) ok = e == q;
      if (ok && r.v == 1 && r.i1 == i + 1) ok = 0;   /* a lone "one" is mostly no number */
      if (ok && !all && r.v < 100 && r.parts == 1 && !strchr(r.s, '.') && !(r.v >= 10 && gated(gate, n_gate, i, r.i1))) ok = 0;
      if (!ok) {
        i = e;
        continue;
      }
      char* h = r.parts > 1 ? arc_strdup(r.s) : arc_at2_hindi_number(r.s, r.v, r.big);   /* said one after another: keep zeros */
      snprintf(t, sizeof t, "%s", h);
      arc_free(h);
      row = r.parts > 1 && !strchr(r.s, ':');
      if (r.big || r.parts < 1) next = 0;
    } else if (!chain) {
      char* l = core_low(w[i]);
      int v = all ? ordinal_value(l) : 0;
      arc_free(l);
      if (v < 3) {
        i++;
        continue;
      }
      snprintf(t, sizeof t, "%d%s", v, nth_end(v));
      e = i + 1;
    }
    if (has_digit(w[e - 1]) && e < n && !word_tail(w[e - 1])) {   /* "2 million" */
      int k = scale_word(w[e]);
      if (k >= 0) strcat(strcat(t, " "), SCALE_HI[k]), e++;
    }
    /* a number said in groups ("eight hundred, five five five, ..."): one marker, so that the groups keep their order */
    int join = next && !written ? word_tail(w[i - 1]) : 2;
    if (join == 2 && chain && !written && no > 0 && no <= cap && out[no - 1].i1 == i && !has_digit(w[i - 1])) join = word_tail(w[i - 1]);
    if (join < 2) {
      const char* s = !join ? (has_digit(w[i - 1]) ? " " : "") : strchr(tail_of(w[i - 1]), ',') ? ", " : "-";
      size_t l = strlen(out[no - 1].text) + strlen(s) + strlen(t) + 1;
      char* x = arc_malloc(l);
      snprintf(x, l, "%s%s%s", out[no - 1].text, s, t);
      arc_free(out[no - 1].text);
      out[no - 1].text = x;
      out[no - 1].i1 = e;
      out[no - 1].tail = tail_of(w[e - 1]);
      prev_chain = 1;
    } else {
      size_t a, c, x;
      if (written) written_cut(w[i], &a, &c);
      else core_of(w[i], &a, &c, &x);
      if (no < cap) out[no] = (arc_at2_numspan){.i0 = i, .i1 = e, .lead = (int)a, .tail = tail_of(w[e - 1]), .text = arc_strdup(t)};
      no++;
      prev_chain = chain || row;
    }
    i = e;
  }
  return no;
}

int arc_at2_number_open(const char* const* w, int n) {
  char b[256];
  int x;
  while (n > 0 && (is_word(w[n - 1], "and") || is_word(w[n - 1], "point") || is_word(w[n - 1], "dot") || is_word(w[n - 1], "plus"))) n--;
  if (n <= 0) return 0;
  char* l = core_low(w[n - 1]);
  int r = has_digit(w[n - 1]) || is_numword(l) || is_ordinal(l) || digit_word(w[n - 1], b, sizeof b, &x) != D_NONE;
  arc_free(l);
  return r;
}

/* ---- the check: numbers of the Hindi beside the markers against the English words that were not marked */
static const char* HI_N[] = {   /* 2 to 99, spellings separated by | ; N*: ordinals, by their beginning */
  "2|दो|दोनों|टू|ढाई", "3|तीन|तीनों|थ्री", "4|चार|चारों|फ़ोर", "5|पांच|पाँच|पाँचों|पांचों|फ़ाइव", "6|छह|छः|छे|छ|सिक्स", "7|सात|सातों|सेवन", "8|आठ|आठों", "9|नौ|नाइन", "10|दस", "11|ग्यारह", "12|बारह", "13|तेरह", "14|चौदह",
  "15|पंद्रह|पन्द्रह", "16|सोलह", "17|सत्रह", "18|अठारह", "19|उन्नीस", "20|बीस", "21|इक्कीस", "22|बाईस|बाइस", "23|तेईस|तेइस", "24|चौबीस", "25|पच्चीस", "26|छब्बीस", "27|सत्ताईस|सत्ताइस",
  "28|अट्ठाईस|अट्ठाइस|अठाईस", "29|उनतीस", "30|तीस", "31|इकतीस|इकत्तीस", "32|बत्तीस", "33|तैंतीस|तेंतीस", "34|चौंतीस", "35|पैंतीस", "36|छत्तीस", "37|सैंतीस", "38|अड़तीस", "39|उनतालीस", "40|चालीस",
  "41|इकतालीस", "42|बयालीस", "43|तैंतालीस", "44|चौवालीस|चवालीस", "45|पैंतालीस", "46|छियालीस", "47|सैंतालीस", "48|अड़तालीस", "49|उनचास", "50|पचास|अर्धशतक", "51|इक्यावन", "52|बावन", "53|तिरेपन|तिरपन",
  "54|चौवन", "55|पचपन", "56|छप्पन", "57|सत्तावन", "58|अट्ठावन|अठावन", "59|उनसठ", "60|साठ", "61|इकसठ", "62|बासठ", "63|तिरेसठ|तिरसठ", "64|चौंसठ", "65|पैंसठ", "66|छियासठ", "67|सड़सठ", "68|अड़सठ",
  "69|उनहत्तर", "70|सत्तर", "71|इकहत्तर", "72|बहत्तर", "73|तिहत्तर", "74|चौहत्तर", "75|पचहत्तर", "76|छिहत्तर", "77|सतहत्तर", "78|अठहत्तर", "79|उन्यासी|उनासी", "80|अस्सी", "81|इक्यासी", "82|बयासी",
  "83|तिरासी", "84|चौरासी", "85|पचासी", "86|छियासी", "87|सत्तासी", "88|अट्ठासी|अठासी", "89|नवासी", "90|नब्बे", "91|इक्यानवे", "92|बानवे", "93|तिरानवे", "94|चौरानवे", "95|पचानवे", "96|छियानवे",
  "97|सत्तानवे", "98|अट्ठानवे|अठानवे", "99|निन्यानवे", "2*|दूसर|द्वितीय", "3*|तीसर|तृतीय|थर्", "4*|चौथ|चतुर्थ|चौक", "5*|पांचव|पाँचव|पंचम|फ़िफ़्", "6*|छठ|छक्क", "7*|सातव", "8*|आठव", "9*|नौव|नौंव", "10*|दसव"};

static int hi_number(const char* w, size_t n) {
  for (size_t i = 0; i < sizeof HI_N / sizeof *HI_N; ++i) {
    const char* p = strchr(HI_N[i], '|');
    int begins = p[-1] == '*';
    while (p) {
      const char* q = strchr(++p, '|');
      size_t l = q ? (size_t)(q - p) : strlen(p);
      if ((begins ? n > l : n == l) && !strncmp(w, p, l)) return atoi(HI_N[i]);
      p = q;
    }
  }
  static const char* const TH[] = {"वाँ", "वां", "वीं", "वें", "वी", "वे", "वा"};   /* "chhabbeesven": 26 */
  for (size_t i = 0; i < sizeof TH / sizeof *TH; ++i) {
    size_t l = strlen(TH[i]);
    if (n > l && !strncmp(w + n - l, TH[i], l)) return hi_number(w, n - l);
  }
  return -1;
}

#define N_VAL 256
typedef struct {
  double v, alt;    /* alt: or this ("thirty second": 32nd, or 30 seconds) */
  int need, seen;   /* need: it has to be in the Hindi */
} numval;
static void val_add(numval* x, int* n, double v, int need) {
  if (*n < N_VAL) x[(*n)++] = (numval){v, v, need, 0};
}
static int val_see(numval* x, int n, double v) {
  int ok = 0;
  for (int i = 0; i < n; ++i)
    if (x[i].v == v || x[i].alt == v) ok = 1, x[i].seen++;
  return ok;
}
/* the digit (ASCII or Devanagari) at p and its length, or -1 */
static int hi_digit(const char* p, int* len) {
  const unsigned char* u = (const unsigned char*)p;
  if (*p >= '0' && *p <= '9') return *len = 1, *p - '0';
  if (u[0] == 0xE0 && u[1] == 0xA5 && u[2] >= 0xA6 && u[2] <= 0xAF) return *len = 3, u[2] - 0xA6;
  return -1;
}

int arc_at2_number_check(const char* hi, const char* const* w, int n, const arc_at2_numspan* sp, int nsp) {
  static const struct { const char* w; double v; } MEAN[] = {   /* words that may rightly become a number in Hindi */
      {"none", 0}, {"nil", 0}, {"nothing", 0}, {"oh", 0}, {"love", 0}, {"noon", 12}, {"ii", 2}, {"iii", 3}, {"iv", 4}, {"midnight", 12}, {"dozen", 12}, {"half", 2}, {"thrice", 3}, {"quarter", 4}, {"few", 4}};
  numval x[N_VAL];
  int nx = 0;
  for (int i = 0, k = 0; i < n; ++i) {
    while (k < nsp && sp[k].i1 <= i) k++;
    if (k < nsp && i >= sp[k].i0) continue;
    char* l = core_low(w[i]);
    int o = ordinal_value(l), end;
    arc_at2_numrun r;
    if (has_digit(l)) {   /* "3D", "10-K": each number in it */
      for (const char* p = l; *p;) {
        if (*p < '0' || *p > '9') {
          p++;
          continue;
        }
        double v = 0;
        for (; *p >= '0' && *p <= '9'; ++p) v = v * 10 + (*p - '0');
        val_add(x, &nx, v, v > 1);
      }
    } else if (o) {
      val_add(x, &nx, o, o > 2);
    } else if (i + 1 < n && (k >= nsp || sp[k].i0 > i + 1) && tens_ordinal(w, i)) {
      int v = tens_ordinal(w, i++);
      val_add(x, &nx, v, 1);
      if (v % 10 == 2 && nx < N_VAL) x[nx - 1].alt = v - 2;
    } else if (is_numword(l)) {
      if (i + 3 < n && is_word(w[i + 1], "and") && is_word(w[i + 2], "a") && is_word(w[i + 3], "half")) val_add(x, &nx, 5, 0);   /* 2.5 */
      if (run_at(w, n, i, NULL, 0, &r, &end) && r.parts == 1 && r.v < 100 && !strchr(r.s, '.') && (k >= nsp || end <= sp[k].i0)) {
        val_add(x, &nx, r.v, r.v > 1);
        i = end - 1;
      } else {   /* no number by itself ("a hundred", "tens of thousands", before an ordinal): may be there, need not */
        for (char *p = l, *q; p; p = q) {
          q = strchr(p, '-');
          if (q) *q++ = 0;
          val_add(x, &nx, unit_of(p) >= 0 ? unit_of(p) : tens_of(p) >= 0 ? tens_of(p) : scale_of(p), 0);
        }
      }
    } else {
      for (size_t m = 0; m < sizeof MEAN / sizeof *MEAN; ++m)
        if (!strcmp(l, MEAN[m].w)) val_add(x, &nx, MEAN[m].v, 0);
      if (strchr(l, '-'))   /* "ten-Q", "three-pointer", "six-foot" */
        for (char *p = l, *q; p; p = q) {
          q = strchr(p, '-');
          if (q) *q++ = 0;
          int v = unit_of(p) >= 0 ? unit_of(p) : tens_of(p);
          if (v > 0) val_add(x, &nx, v, v > 1);
        }
    }
    arc_free(l);
  }
  int used[ARC_AT2_NUM_MARKERS] = {0}, len = 0;
  for (const char* p = hi; *p;) {
    const unsigned char* u = (const unsigned char*)p;
    if (*p == 1) {
      int k = p[1] - 'A';
      if (k < 0 || k >= nsp || k >= ARC_AT2_NUM_MARKERS || used[k]++) return 0;
      p += 2;
    } else if (hi_digit(p, &len) >= 0) {
      double v = 0;
      int l2, k = 0;
      for (int d; (d = hi_digit(p, &len)) >= 0;) {
        v = v * 10 + d;
        p += len;
        k++;
        if (*p == ',' && k <= 3 && hi_digit(p + 1, &l2) >= 0 && hi_digit(p + 1 + l2, &l2) >= 0) p++, k = 0;   /* 1,000; 1,50,000 */
      }
      if (!val_see(x, nx, v)) return 0;
    } else if (u[0] == 0xE0) {   /* a Hindi word, up to a danda or a digit */
      const char* q = p;
      while ((unsigned char)*q == 0xE0 && hi_digit(q, &len) < 0 && strncmp(q, "।", 3)) q += 3;
      if (q == p) q += 3;
      int v = hi_number(p, (size_t)(q - p));
      int loose = v == 2 || ((size_t)(q - p) == strlen("चारों") && !strncmp(p, "चारों", (size_t)(q - p)));
      if (v >= 0 && !val_see(x, nx, v) && !loose) return 0;   /* "do" is also "give", "doosra" "other", "chaaron or" "around" */
      p = q;
    } else
      p++;
  }
  for (int k = 0; k < nsp && k < ARC_AT2_NUM_MARKERS; ++k)
    if (used[k] != 1) return 0;
  for (int i = 0; i < nx; ++i) {   /* said twice: there twice */
    int want = 0;
    for (int k = 0; k < nx; ++k) want += x[k].need && x[k].v == x[i].v;
    if (x[i].seen < want) return 0;
  }
  return 1;
}

int arc_at2_number_words(const char* const* w, int n) {
  int r = 0;
  for (int i = 0; i < n && !r; ++i) {
    char* l = core_low(w[i]);
    r = has_digit(w[i]) || is_numword(l) || ordinal_value(l) || !strcmp(l, "double") || !strcmp(l, "triple");
    arc_free(l);
  }
  return r;
}

char** arc_at2_number_mark(const char* const* w, int n, const arc_at2_numspan* sp, int nsp, int* n_out) {
  char** o = arc_calloc(sizeof(char*) * (size_t)(n + 1));
  int no = 0;
  for (int i = 0, k = 0; i < n;) {
    if (k < nsp && sp[k].i0 == i) {
      size_t l = (size_t)sp[k].lead + strlen(NUM_MARK[k]) + strlen(sp[k].tail) + 1;
      o[no] = arc_malloc(l);
      snprintf(o[no++], l, "%.*s%s%s", sp[k].lead, w[i], NUM_MARK[k], sp[k].tail);
      i = sp[k++].i1;
    } else
      o[no++] = arc_strdup(w[i++]);
  }
  *n_out = no;
  return o;
}
