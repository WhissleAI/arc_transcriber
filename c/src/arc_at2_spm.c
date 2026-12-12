/* SentencePiece BPE encode (see arc_at2_spm.h). Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE. */
#include "arc_at2_spm.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "arc_base.h"

enum { SP_NORMAL = 1, SP_UNKNOWN = 2, SP_CONTROL = 3, SP_USER = 4, SP_UNUSED = 5, SP_BYTE = 6 };

struct arc_at2_spm {
  int n, unk, model_type;
  char** piece;
  float* score;
  int* type;
  int* hidx;   /* open addressing over pieces */
  int hcap;
};

static uint64_t fnv(const char* s, size_t n) {
  uint64_t h = 1469598103934665603ULL;
  for (size_t i = 0; i < n; ++i) h = (h ^ (unsigned char)s[i]) * 1099511628211ULL;
  return h;
}

static int lookup(const arc_at2_spm* s, const char* p, size_t n) {
  size_t h = (size_t)(fnv(p, n) & (uint64_t)(s->hcap - 1));
  while (s->hidx[h] >= 0) {
    const char* q = s->piece[s->hidx[h]];
    if (strlen(q) == n && !memcmp(q, p, n)) return s->hidx[h];
    h = (h + 1) & (size_t)(s->hcap - 1);
  }
  return -1;
}

static int varint(const unsigned char* b, size_t n, size_t* i, uint64_t* v) {
  *v = 0;
  for (int sh = 0; *i < n && sh < 64; sh += 7) {
    unsigned c = b[(*i)++];
    *v |= (uint64_t)(c & 127) << sh;
    if (c < 128) return 0;
  }
  return -1;
}

/* skip a field of wire type w at *i */
static int skip(const unsigned char* b, size_t n, size_t* i, int w) {
  uint64_t v;
  if (w == 0) return varint(b, n, i, &v);
  if (w == 1) return (*i += 8) <= n ? 0 : -1;
  if (w == 5) return (*i += 4) <= n ? 0 : -1;
  if (w == 2) {
    if (varint(b, n, i, &v)) return -1;
    return (*i += v) <= n ? 0 : -1;
  }
  return -1;
}

arc_at2_spm* arc_at2_spm_load(const char* path) {
  char* d = NULL;
  size_t n = 0;
  if (arc_read_file(path, &d, &n)) return NULL;
  const unsigned char* b = (const unsigned char*)d;
  arc_at2_spm* s = arc_calloc(sizeof *s);
  int cap = 0;
  size_t i = 0;
  s->unk = 0;
  s->model_type = 1;
  while (i < n) {
    uint64_t key, len;
    if (varint(b, n, &i, &key)) goto bad;
    int f = (int)(key >> 3), w = (int)(key & 7);
    if (w == 2 && (f == 1 || f == 2)) {
      if (varint(b, n, &i, &len) || i + len > n) goto bad;
      const unsigned char* m = b + i;
      size_t j = 0;
      if (f == 1) {   /* SentencePiece {1: piece, 2: score, 3: type} */
        const char* ps = "";
        size_t pl = 0;
        float sc = 0;
        int ty = SP_NORMAL;
        while (j < len) {
          uint64_t k2, v2;
          if (varint(m, len, &j, &k2)) goto bad;
          int f2 = (int)(k2 >> 3), w2 = (int)(k2 & 7);
          if (f2 == 1 && w2 == 2) {
            if (varint(m, len, &j, &v2) || j + v2 > len) goto bad;
            ps = (const char*)m + j;
            pl = (size_t)v2;
            j += v2;
          } else if (f2 == 2 && w2 == 5) {
            memcpy(&sc, m + j, 4);
            j += 4;
          } else if (f2 == 3 && w2 == 0) {
            if (varint(m, len, &j, &v2)) goto bad;
            ty = (int)v2;
          } else if (skip(m, len, &j, w2))
            goto bad;
        }
        if (s->n == cap) {
          cap = cap ? 2 * cap : 1024;
          char** np = arc_calloc(sizeof(char*) * (size_t)cap);
          float* ns = arc_calloc(sizeof(float) * (size_t)cap);
          int* nt = arc_calloc(sizeof(int) * (size_t)cap);
          if (s->n) {
            memcpy(np, s->piece, sizeof(char*) * (size_t)s->n);
            memcpy(ns, s->score, sizeof(float) * (size_t)s->n);
            memcpy(nt, s->type, sizeof(int) * (size_t)s->n);
          }
          arc_free(s->piece);
          arc_free(s->score);
          arc_free(s->type);
          s->piece = np, s->score = ns, s->type = nt;
        }
        char* p = arc_malloc(pl + 1);
        memcpy(p, ps, pl);
        p[pl] = 0;
        if (ty == SP_UNKNOWN) s->unk = s->n;
        s->piece[s->n] = p;
        s->score[s->n] = sc;
        s->type[s->n++] = ty;
      } else {        /* TrainerSpec {3: model_type} */
        while (j < len) {
          uint64_t k2, v2;
          if (varint(m, len, &j, &k2)) goto bad;
          int f2 = (int)(k2 >> 3), w2 = (int)(k2 & 7);
          if (f2 == 3 && w2 == 0) {
            if (varint(m, len, &j, &v2)) goto bad;
            s->model_type = (int)v2;
          } else if (skip(m, len, &j, w2))
            goto bad;
        }
      }
      i += len;
    } else if (skip(b, n, &i, w))
      goto bad;
  }
  if (!s->n) goto bad;
  s->hcap = 1;
  while (s->hcap < 4 * s->n) s->hcap <<= 1;
  s->hidx = arc_malloc(sizeof(int) * (size_t)s->hcap);
  for (int k = 0; k < s->hcap; ++k) s->hidx[k] = -1;
  for (int k = 0; k < s->n; ++k) {   /* first occurrence wins (sentencepiece rejects duplicates) */
    size_t l = strlen(s->piece[k]);
    if (lookup(s, s->piece[k], l) >= 0) continue;
    size_t h = (size_t)(fnv(s->piece[k], l) & (uint64_t)(s->hcap - 1));
    while (s->hidx[h] >= 0) h = (h + 1) & (size_t)(s->hcap - 1);
    s->hidx[h] = k;
  }
  arc_free(d);
  return s;
bad:
  arc_seterr("%s: not a SentencePiece model", path);
  arc_free(d);
  arc_at2_spm_free(s);
  return NULL;
}

void arc_at2_spm_free(arc_at2_spm* s) {
  if (!s) return;
  for (int i = 0; i < s->n; ++i) arc_free(s->piece[i]);
  arc_free(s->piece);
  arc_free(s->score);
  arc_free(s->type);
  arc_free(s->hidx);
  arc_free(s);
}

int arc_at2_spm_size(const arc_at2_spm* s) { return s ? s->n : 0; }
int arc_at2_spm_is_bpe(const arc_at2_spm* s) { return s && s->model_type == 2; }
const char* arc_at2_spm_piece(const arc_at2_spm* s, int id) { return s && id >= 0 && id < s->n ? s->piece[id] : NULL; }

static int u8len(unsigned char c) { return c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1; }

int arc_at2_spm_encode(const arc_at2_spm* s, const char* text, int* ids, int cap) {
  if (!s || !text) return -1;
  /* normalise: "▁" + text, spaces -> "▁" (add_dummy_prefix; extra whitespace kept as the model's spec says) */
  size_t tl = strlen(text);
  if (!tl) return 0;
  char* t = arc_malloc(3 * tl + 4);
  size_t k = 0;
  memcpy(t, "\xE2\x96\x81", 3);
  k = 3;
  for (size_t i = 0; i < tl; ++i) {
    if (text[i] == ' ') {
      memcpy(t + k, "\xE2\x96\x81", 3);
      k += 3;
    } else
      t[k++] = text[i];
  }
  t[k] = 0;
  /* symbols: one per code point, as [start, len) into t */
  int ns = 0;
  int* st = arc_malloc(sizeof(int) * (k + 1));
  int* ln = arc_malloc(sizeof(int) * (k + 1));
  for (size_t i = 0; i < k;) {
    int l = u8len((unsigned char)t[i]);
    if (i + (size_t)l > k) l = (int)(k - i);
    st[ns] = (int)i;
    ln[ns++] = l;
    i += (size_t)l;
  }
  /* merge the best pair (highest score, then leftmost) until none is a piece */
  for (;;) {
    int best = -1;
    float bs = 0;
    for (int a = 0; a + 1 < ns; ++a) {
      int id = lookup(s, t + st[a], (size_t)(ln[a] + ln[a + 1]));
      if (id < 0 || id == s->unk || s->type[id] == SP_UNUSED) continue;
      if (best < 0 || s->score[id] > bs) best = a, bs = s->score[id];
    }
    if (best < 0) break;
    ln[best] += ln[best + 1];
    memmove(st + best + 1, st + best + 2, sizeof(int) * (size_t)(ns - best - 2));
    memmove(ln + best + 1, ln + best + 2, sizeof(int) * (size_t)(ns - best - 2));
    ns--;
  }
  int no = 0, prev_unk = 0;
  for (int a = 0; a < ns; ++a) {
    int id = lookup(s, t + st[a], (size_t)ln[a]);
    if (id < 0 || s->type[id] == SP_UNUSED) id = s->unk;
    int is_unk = id == s->unk;
    if (is_unk && prev_unk) continue;   /* consecutive unknowns are one */
    prev_unk = is_unk;
    if (no < cap) ids[no] = id;
    no++;
  }
  arc_free(t);
  arc_free(st);
  arc_free(ln);
  return no;
}
