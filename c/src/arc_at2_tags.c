/* Arc Transcriber v2 tag layer (see arc_at2_tags.h): a C implementation of the TagLayer inference pass (pre-norm
 * transformer encoder layers, GELU, LayerNorm eps 1e-5, mean-pooled word channel, sinusoidal frame positions).
 * Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE. */
#include "arc_at2_tags.h"
#include "arc_at2_live.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  const float *n1w, *n1b, *n2w, *n2b, *qkv_b, *o_b, *l1_b, *l2_b;
  const arc_mat *qkv, *o, *l1, *l2;
} tlayer;

#define MAX_EARLY 4

/* early-layer branches (tags.json "early"; weights ev_tap.* and head_pool.* in tags.safetensors) */
typedef struct {
  int n, layer[MAX_EARLY];
  /* sound events: LayerNorm per layer -> concat -> linear + GELU -> + GELU(causal conv, k frames) -> one linear per head */
  int ev, ev_d, ev_k;
  const float *ev_nw[MAX_EARLY], *ev_nb[MAX_EARLY], *ev_inb, *ev_cb;
  const arc_mat *ev_in, *ev_c;      /* [d, n * d_enc]; [d, k * d]: the oldest frame's d columns first */
  /* pooled heads: LayerNorm per layer -> softmax mix -> linear + GELU -> mean over the valid frames (frame heads: none)
   * -> linear */
  int hp, hp_d;
  const float *hp_nw[MAX_EARLY], *hp_nb[MAX_EARLY];
  /* per head of the model: the branch output layer(s), NULL when the head has no such branch */
  const arc_mat **ev_o, **hp_p, **hp_o;
  const float **ev_ob, **hp_pb, **hp_ob;
  float* hp_mix;                    /* [heads, n] softmaxed */
  unsigned char* hp_frame;
} early_t;

struct arc_at2_tags {
  early_t e;
  arc_weights* w;
  arc_json* cfg;
  arc_at2_spm* spm;
  int n_tok, d_enc, D, n_layers, n_heads_att, wc_layers, ff, max_pieces, max_words;
  float eps;
  const float *wemb, *wpos_p, *wnorm_w, *wnorm_b, *ap_ln_w, *ap_ln_b, *ap_b, *typ, *cls, *wpos, *norm_w, *norm_b;
  const arc_mat* ap;
  tlayer* wc;
  tlayer* tr;
  int nh;
  arc_at2_head* heads;
  const arc_mat** hw;
  const float** hb;
  char*** labels;
  float* zbuf;
  unsigned char* on;   /* per head: computed (arc_at2_tags_enable), NULL = all */
  arc_at2_cal_head* cal[2];   /* calibration.json per head: [0] audio path, [1] text path; NULL: none */
  arc_json* cal_json;
  int cal_on;
  int cal_abstain;
};

static const char* KN[] = {"word", "wbin", "cls", "soft", "soft_mb", "mbin", "bin", "reg", "frame", "sec", "fbin"};

static int load_layer(arc_weights* w, const char* pre, int D, int FF, tlayer* L) {
#define F1(f, nm, n) if (!(L->f = arc_weights_f32(w, arc_namef("%s.%s", pre, nm), n))) return -1
#define M1(f, nm, o, k) if (!(L->f = arc_weights_mat(w, arc_namef("%s.%s", pre, nm), o, k))) return -1
  M1(qkv, "self_attn.in_proj_weight", 3 * D, D);
  F1(qkv_b, "self_attn.in_proj_bias", 3 * D);
  M1(o, "self_attn.out_proj.weight", D, D);
  F1(o_b, "self_attn.out_proj.bias", D);
  M1(l1, "linear1.weight", FF, D);
  F1(l1_b, "linear1.bias", FF);
  M1(l2, "linear2.weight", D, FF);
  F1(l2_b, "linear2.bias", D);
  F1(n1w, "norm1.weight", D);
  F1(n1b, "norm1.bias", D);
  F1(n2w, "norm2.weight", D);
  F1(n2b, "norm2.bias", D);
#undef F1
#undef M1
  return 0;
}

static double jnum(const arc_json* o, const char* k, double d) { return arc_json_num(arc_json_get(o, k), d); }

static int head_idx(const arc_at2_tags* t, const char* name) {
  for (int i = 0; i < t->nh; ++i)
    if (!strcmp(t->heads[i].name, name)) return i;
  return -1;
}

static int is_frame_kind(arc_at2_kind k) { return k == ARC_AT2_FRAME || k == ARC_AT2_SEC || k == ARC_AT2_FBIN; }

/* tags.json "early" (optional) */
static int load_early(arc_at2_tags* t) {
  const arc_json* ej = arc_json_get(t->cfg, "early");
  if (!ej) return 0;
  early_t* e = &t->e;
  arc_weights* w = t->w;
  if ((int)jnum(ej, "version", 0) != 1) {
    arc_seterr("tags.json: early-layer branches version %d, this libarc knows version 1: update libarc", (int)jnum(ej, "version", 0));
    return -1;
  }
  const arc_json* lj = arc_json_get(ej, "layers");
  while (arc_json_at(lj, e->n)) {
    if (e->n == MAX_EARLY) {
      arc_seterr("tags.json: more than %d early layers", MAX_EARLY);
      return -1;
    }
    e->layer[e->n] = (int)arc_json_num(arc_json_at(lj, e->n), -1);
    e->n++;
  }
  size_t nh = (size_t)t->nh + 1;
  e->ev_o = arc_calloc(sizeof *e->ev_o * nh), e->ev_ob = arc_calloc(sizeof *e->ev_ob * nh);
  e->hp_p = arc_calloc(sizeof *e->hp_p * nh), e->hp_pb = arc_calloc(sizeof *e->hp_pb * nh);
  e->hp_o = arc_calloc(sizeof *e->hp_o * nh), e->hp_ob = arc_calloc(sizeof *e->hp_ob * nh);
  e->hp_mix = arc_calloc(sizeof(float) * nh * MAX_EARLY);
  e->hp_frame = arc_calloc(nh);
  if (!e->n || !e->ev_o || !e->ev_ob || !e->hp_p || !e->hp_pb || !e->hp_o || !e->hp_ob || !e->hp_mix || !e->hp_frame) {
    if (!e->n) arc_seterr("tags.json: early without layers");
    return -1;
  }
#define F(f, n, ...) if (!(f = arc_weights_f32(w, arc_namef(__VA_ARGS__), n))) return -1
#define M(f, o, k, ...) if (!(f = arc_weights_mat(w, arc_namef(__VA_ARGS__), o, k))) return -1
  const arc_json* b = arc_json_get(ej, "ev_tap");
  if (b) {
    int d = e->ev_d = (int)jnum(b, "d", 0), k = e->ev_k = (int)jnum(b, "k", 0);
    if (d < 1 || k < 1 || k > 64) {
      arc_seterr("tags.json: early.ev_tap d %d k %d", d, k);
      return -1;
    }
    for (int i = 0; i < e->n; ++i) {
      F(e->ev_nw[i], t->d_enc, "ev_tap.norm.%d.weight", i);
      F(e->ev_nb[i], t->d_enc, "ev_tap.norm.%d.bias", i);
    }
    M(e->ev_in, d, e->n * t->d_enc, "ev_tap.inp.weight");
    F(e->ev_inb, d, "ev_tap.inp.bias");
    M(e->ev_c, d, k * d, "ev_tap.conv.weight");
    F(e->ev_cb, d, "ev_tap.conv.bias");
    const arc_json* hs = arc_json_get(b, "heads");
    for (int i = 0; arc_json_at(hs, i); ++i) {
      const char* nm = arc_json_str(arc_json_at(hs, i), "");
      int h = head_idx(t, nm);
      if (h < 0 || !is_frame_kind(t->heads[h].kind)) {
        arc_seterr("tags.json: early.ev_tap head %s is not a frame head of this model", nm);
        return -1;
      }
      M(e->ev_o[h], t->heads[h].n, d, "ev_tap.out.%s.weight", nm);
      F(e->ev_ob[h], t->heads[h].n, "ev_tap.out.%s.bias", nm);
    }
    e->ev = 1;
  }
  if ((b = arc_json_get(ej, "head_pool"))) {
    int d = e->hp_d = (int)jnum(b, "d", 0);
    if (d < 1) {
      arc_seterr("tags.json: early.head_pool d %d", d);
      return -1;
    }
    for (int i = 0; i < e->n; ++i) {
      F(e->hp_nw[i], t->d_enc, "head_pool.norm.%d.weight", i);
      F(e->hp_nb[i], t->d_enc, "head_pool.norm.%d.bias", i);
    }
    const arc_json* hs = arc_json_get(b, "heads");
    for (int i = 0; arc_json_at(hs, i); ++i) {
      const char* nm = arc_json_str(arc_json_at(hs, i), "");
      int h = head_idx(t, nm), fr = h >= 0 && is_frame_kind(t->heads[h].kind);
      if (h < 0 || t->heads[h].kind == ARC_AT2_WORD || t->heads[h].kind == ARC_AT2_WBIN) {
        arc_seterr("tags.json: early.head_pool head %s is not an utterance or frame head of this model", nm);
        return -1;
      }
      M(e->hp_p[h], d, t->d_enc, "head_pool.pr.%s.weight", nm);
      F(e->hp_pb[h], d, "head_pool.pr.%s.bias", nm);
      M(e->hp_o[h], t->heads[h].n, d, "head_pool.out.%s.weight", nm);
      F(e->hp_ob[h], t->heads[h].n, "head_pool.out.%s.bias", nm);
      const float* mx;
      F(mx, e->n, "head_pool.mix.%s", nm);
      double s = 0, m0 = mx[0];
      for (int l = 1; l < e->n; ++l) m0 = mx[l] > m0 ? mx[l] : m0;
      for (int l = 0; l < e->n; ++l) s += exp(mx[l] - m0);
      for (int l = 0; l < e->n; ++l) e->hp_mix[(size_t)h * MAX_EARLY + l] = (float)(exp(mx[l] - m0) / s);
      e->hp_frame[h] = (unsigned char)fr;
    }
    e->hp = 1;
  }
#undef F
#undef M
  return 0;
}

int arc_at2_tags_early(const arc_at2_tags* t, const int** layers) {
  if (layers) *layers = t ? t->e.layer : NULL;
  return t ? t->e.n : 0;
}

arc_at2_tags* arc_at2_tags_load(const char* dir) {
  char path[1200];
  arc_at2_tags* t = arc_calloc(sizeof *t);
  if (!t) return NULL;
  snprintf(path, sizeof path, "%s/tags.json", dir);
  char* js = NULL;
  size_t jn = 0;
  if (arc_read_file(path, &js, &jn)) goto fail;
  t->cfg = arc_json_parse(js, jn);
  arc_free(js);
  if (!t->cfg) goto fail;
  if (strcmp(arc_json_str(arc_json_get(t->cfg, "format"), ""), "arc-at2-tags")) {
    arc_seterr("%s: not an arc-at2-tags file", path);
    goto fail;
  }
  const arc_json* tc = arc_json_get(t->cfg, "tag");
  t->n_tok = (int)jnum(tc, "n_tok", 1024);
  t->d_enc = (int)jnum(tc, "d_enc", 1024);
  t->D = (int)jnum(tc, "d", 512);
  t->n_layers = (int)jnum(tc, "n_layers", 4);
  t->n_heads_att = (int)jnum(tc, "heads", 8);
  t->wc_layers = (int)jnum(tc, "wc_layers", 2);
  t->ff = (int)jnum(tc, "ff", 4 * t->D);
  t->max_pieces = (int)jnum(tc, "max_pieces", 512);
  t->max_words = (int)jnum(tc, "max_words", 1024);
  t->eps = (float)jnum(tc, "ln_eps", 1e-5);
  snprintf(path, sizeof path, "%s/tokenizer.model", dir);
  if (!(t->spm = arc_at2_spm_load(path))) goto fail;
  snprintf(path, sizeof path, "%s/tags.safetensors", dir);
  if (!(t->w = arc_weights_open(path))) goto fail;
  arc_weights* w = t->w;
  int D = t->D;
#define F(f, nm, n) if (!(t->f = arc_weights_f32(w, nm, n))) goto fail
  F(wemb, "word.emb.weight", (int64_t)(t->n_tok + 1) * D);
  F(wpos_p, "word.pos.weight", (int64_t)t->max_pieces * D);
  F(wnorm_w, "word.norm.weight", D);
  F(wnorm_b, "word.norm.bias", D);
  F(ap_ln_w, "aproj.0.weight", t->d_enc);
  F(ap_ln_b, "aproj.0.bias", t->d_enc);
  F(ap_b, "aproj.1.bias", D);
  F(typ, "typ.weight", 3 * D);
  F(cls, "cls", D);
  F(wpos, "wpos.weight", (int64_t)t->max_words * D);
  F(norm_w, "norm.weight", D);
  F(norm_b, "norm.bias", D);
#undef F
  if (!(t->ap = arc_weights_mat(w, "aproj.1.weight", D, t->d_enc))) goto fail;
  t->wc = arc_calloc(sizeof(tlayer) * (size_t)t->wc_layers);
  t->tr = arc_calloc(sizeof(tlayer) * (size_t)t->n_layers);
  for (int l = 0; l < t->wc_layers; ++l) {
    char pre[64];
    snprintf(pre, sizeof pre, "word.enc.layers.%d", l);
    if (load_layer(w, pre, D, t->ff, &t->wc[l])) goto fail;
  }
  for (int l = 0; l < t->n_layers; ++l) {
    char pre[64];
    snprintf(pre, sizeof pre, "trunk.layers.%d", l);
    if (load_layer(w, pre, D, t->ff, &t->tr[l])) goto fail;
  }
  const arc_json* hs = arc_json_get(t->cfg, "heads");
  int nh = 0;
  while (arc_json_at(hs, nh)) nh++;
  t->nh = nh;
  t->heads = arc_calloc(sizeof(arc_at2_head) * (size_t)(nh ? nh : 1));
  t->hw = arc_calloc(sizeof(arc_mat*) * (size_t)(nh ? nh : 1));
  t->hb = arc_calloc(sizeof(float*) * (size_t)(nh ? nh : 1));
  t->labels = arc_calloc(sizeof(char**) * (size_t)(nh ? nh : 1));
  int nz = 0;
  for (int i = 0; i < nh; ++i) nz += (int)jnum(arc_json_at(hs, i), "n", 0);
  t->zbuf = arc_calloc(sizeof(float) * (size_t)(2 * nz + 2));
  float* zb = t->zbuf;
  for (int i = 0; i < nh; ++i) {
    const arc_json* h = arc_json_at(hs, i);
    arc_at2_head* H = &t->heads[i];
    H->name = arc_json_str(arc_json_get(h, "name"), "");
    H->kind_name = arc_json_str(arc_json_get(h, "kind"), "");
    H->kind = (arc_at2_kind)-1;
    for (int k = 0; k < (int)(sizeof KN / sizeof *KN); ++k)
      if (!strcmp(KN[k], H->kind_name)) H->kind = (arc_at2_kind)k;
    if ((int)H->kind < 0) {
      arc_seterr("tags.json: head %s has an unknown kind %s", H->name, H->kind_name);
      goto fail;
    }
    H->n = (int)jnum(h, "n", 0);
    t->labels[i] = arc_calloc(sizeof(char*) * (size_t)(H->n + 1));
    const arc_json* lb = arc_json_get(h, "labels");
    for (int k = 0; k < H->n; ++k) t->labels[i][k] = (char*)arc_json_str(arc_json_at(lb, k), "");
    H->labels = (const char* const*)t->labels[i];
    if (H->kind == ARC_AT2_REG) {
      const arc_json* z = arc_json_get(h, "zstats");
      H->zmean = zb;
      H->zsd = zb + H->n;
      for (int k = 0; k < H->n; ++k) {
        zb[k] = (float)arc_json_num(arc_json_at(arc_json_at(z, k), 0), 0.0);
        zb[H->n + k] = (float)arc_json_num(arc_json_at(arc_json_at(z, k), 1), 1.0);
      }
      zb += 2 * H->n;
    }
    if (!(t->hw[i] = arc_weights_mat(w, arc_namef("heads.%s.weight", H->name), H->n, D))) goto fail;
    if (!(t->hb[i] = arc_weights_f32(w, arc_namef("heads.%s.bias", H->name), H->n))) goto fail;
  }
  if (load_early(t)) goto fail;
  return t;
fail:
  arc_at2_tags_free(t);
  return NULL;
}

static void cal_free(arc_at2_tags* t) {
  for (int p = 0; p < 2; ++p) {
    arc_at2_cal_heads_free(t->cal[p], t->nh);
    t->cal[p] = NULL;
  }
  arc_json_free(t->cal_json);
  t->cal_json = NULL;
  t->cal_on = 0;
}

int arc_at2_tags_load_calibration(arc_at2_tags* t, const char* path) {
  if (!t || !path) return -1;
  if (!arc_vfs_find(path)) {   /* a blob (arc_at2_config.blobs) or a file */
    FILE* f = fopen(path, "rb");
    if (!f) return 1;
    fclose(f);
  }
  char* js = NULL;
  size_t jn = 0;
  if (arc_read_file(path, &js, &jn)) return -1;
  arc_json* j = arc_json_parse(js, jn);
  arc_free(js);
  if (!j) return -1;
  if (!arc_at2_cal_is(j)) {
    arc_seterr("%s: not an arc-at2-calibration file", path);
    arc_json_free(j);
    return -1;
  }
  cal_free(t);
  t->cal[0] = arc_at2_cal_heads(j, "audio", t->heads, t->nh);
  t->cal[1] = arc_at2_cal_heads(j, "text", t->heads, t->nh);
  t->cal_json = j;
  t->cal_on = 1;
  return 0;
}
int arc_at2_tags_has_calibration(const arc_at2_tags* t) { return t && t->cal_json != NULL; }
void arc_at2_tags_set_calibrated(arc_at2_tags* t, int on) {
  if (t) t->cal_on = on && t->cal_json != NULL;
}
void arc_at2_tags_set_abstain(arc_at2_tags* t, int on) {
  if (t) t->cal_abstain = on;
}
int arc_at2_tags_calibrated(const arc_at2_tags* t) { return t && t->cal_on && t->cal_json; }
const arc_json* arc_at2_tags_calibration_json(const arc_at2_tags* t) { return t ? t->cal_json : NULL; }

void arc_at2_tags_free(arc_at2_tags* t) {
  if (!t) return;
  cal_free(t);
  for (int i = 0; i < t->nh; ++i) arc_free(t->labels[i]);
  arc_free(t->labels);
  arc_free(t->heads);
  arc_free(t->hw);
  arc_free(t->hb);
  arc_free(t->zbuf);
  arc_free(t->on);
  arc_free(t->e.ev_o), arc_free(t->e.ev_ob), arc_free(t->e.hp_p), arc_free(t->e.hp_pb), arc_free(t->e.hp_o);
  arc_free(t->e.hp_ob), arc_free(t->e.hp_mix), arc_free(t->e.hp_frame);
  arc_free(t->wc);
  arc_free(t->tr);
  arc_weights_close(t->w);
  arc_at2_spm_free(t->spm);
  arc_json_free(t->cfg);
  arc_free(t);
}

int arc_at2_tags_n_heads(const arc_at2_tags* t) { return t ? t->nh : 0; }
void arc_at2_tags_enable(arc_at2_tags* t, const unsigned char* on) {
  if (!t) return;
  arc_free(t->on);
  t->on = NULL;
  if (!on) return;
  t->on = arc_malloc((size_t)t->nh + 1);
  if (t->on) memcpy(t->on, on, (size_t)t->nh);
}
int arc_at2_tags_enabled(const arc_at2_tags* t, int h) { return t && h >= 0 && h < t->nh && (!t->on || t->on[h]); }
const arc_at2_head* arc_at2_tags_head(const arc_at2_tags* t, int i) { return t && i >= 0 && i < t->nh ? &t->heads[i] : NULL; }
int arc_at2_tags_head_index(const arc_at2_tags* t, const char* name) {
  for (int i = 0; t && i < t->nh; ++i)
    if (!strcmp(t->heads[i].name, name)) return i;
  return -1;
}
const arc_at2_spm* arc_at2_tags_spm(const arc_at2_tags* t) { return t ? t->spm : NULL; }
int arc_at2_tags_dim(const arc_at2_tags* t) { return t ? t->D : 0; }
int arc_at2_tags_d_enc(const arc_at2_tags* t) { return t ? t->d_enc : 0; }

int arc_at2_tags_pieces(const arc_at2_tags* t, const char* const* words, int nw, int** pieces, int** piece_word, int* n_words) {
  int cap = t->max_pieces;
  int* p = arc_malloc(sizeof(int) * (size_t)(cap + 1));
  int* pw = arc_malloc(sizeof(int) * (size_t)(cap + 1));
  int L = 0, last = -1;
  int buf[512];
  for (int j = 0; j < nw; ++j) {
    const char* w = words[j] ? words[j] : "";
    int n = w[0] ? arc_at2_spm_encode(t->spm, w, buf, 512) : 0;
    if (n < 0) n = 0;
    if (L + n > cap) break;
    for (int k = 0; k < n && k < 512; ++k) {
      p[L] = buf[k];
      pw[L++] = j;
    }
    if (n) last = j;
  }
  *pieces = p;
  *piece_word = pw;
  *n_words = last + 1;
  return L;
}

/* ------------------------------------------------------------------ forward */

/* x [N, D] in place: one pre-norm encoder layer (self-attention over the valid keys, then GELU feed-forward) */
static int layer_fwd(const arc_at2_tags* t, arc_pool* pool, const tlayer* L, float* x, int N, const uint8_t* kv, float* y,
                     float* qkv, float* att, float* hid) {
  int D = t->D, H = t->n_heads_att;
  memcpy(y, x, sizeof(float) * (size_t)N * D);
  arc_layernorm(y, N, D, D, L->n1w, L->n1b, t->eps);
  arc_linear(pool, y, N, D, L->qkv, L->qkv_b, qkv, 3 * D, 0);
  if (arc_attention(pool, qkv, 3 * D, qkv + D, 3 * D, qkv + 2 * D, 3 * D, att, D, N, N, H, D / H, kv, NULL, 0)) return -1;
  arc_linear(pool, att, N, D, L->o, L->o_b, x, D, 1);
  memcpy(y, x, sizeof(float) * (size_t)N * D);
  arc_layernorm(y, N, D, D, L->n2w, L->n2b, t->eps);
  arc_linear(pool, y, N, D, L->l1, L->l1_b, hid, t->ff, 0);
  arc_gelu(hid, (size_t)N * t->ff);
  arc_linear(pool, hid, N, t->ff, L->l2, L->l2_b, x, D, 1);
  return 0;
}

void arc_at2_tag_out_free(arc_at2_tag_out* o) {
  if (!o) return;
  for (int i = 0; o->logits && i < o->n_heads; ++i) arc_free(o->logits[i]);
  arc_free(o->logits);
  arc_free(o->rows);
  arc_free(o->trunk);
  arc_free(o->wc);
  arc_free(o->x0);
  memset(o, 0, sizeof *o);
}

#define EB 256   /* frames per block of the early branches (bounded memory on long clips) */

/* one early layer of frames [f, f + n), normalised, to y [n, d_enc] (row stride ldy) */
static void early_norm(const arc_at2_tags* t, const float* E, int i, int f, int n, const float* g, const float* b, float* y, int ldy) {
  int DE = t->d_enc, w = t->e.n * DE;
  for (int r = 0; r < n; ++r) memcpy(y + (size_t)r * ldy, E + (size_t)(f + r) * w + (size_t)i * DE, sizeof(float) * (size_t)DE);
  arc_layernorm(y, n, DE, ldy, g, b, t->eps);
}

/* adds the early-layer branches to the logits already in out (utterance heads: mean over the first T_valid frames) */
static int early_add(const arc_at2_tags* t, arc_pool* pool, const float* E, int T, int T_valid, arc_at2_tag_out* out) {
  const early_t* e = &t->e;
  int DE = t->d_enc, w = e->n * DE, rc = -1, ev = 0, hp = 0;
  for (int h = 0; h < t->nh; ++h) {
    ev |= e->ev_o[h] && out->rows[h];
    hp |= e->hp_o[h] && out->rows[h];
  }
  int d = e->ev_d, k = e->ev_k, q = e->hp_d;
  float *x = arc_malloc(sizeof(float) * (size_t)EB * w), *mx = NULL, *v = NULL, *win = NULL, *y = NULL, *z = NULL, *sum = NULL;
  if (!x) goto done;
  if (ev) {
    v = arc_calloc(sizeof(float) * (size_t)(EB + k - 1) * d);   /* k - 1 frames of history (zeros at the start), then the block */
    win = arc_malloc(sizeof(float) * (size_t)EB * k * d);
    y = arc_malloc(sizeof(float) * (size_t)EB * d);
    if (!v || !win || !y) goto done;
    float* cur = v + (size_t)(k - 1) * d;
    for (int f = 0; f < T; f += EB) {
      int n = T - f < EB ? T - f : EB;
      for (int i = 0; i < e->n; ++i) early_norm(t, E, i, f, n, e->ev_nw[i], e->ev_nb[i], x + (size_t)i * DE, w);
      arc_linear(pool, x, n, w, e->ev_in, e->ev_inb, cur, d, 0);
      arc_gelu(cur, (size_t)n * d);
      for (int r = 0; r < n; ++r) memcpy(win + (size_t)r * k * d, v + (size_t)r * d, sizeof(float) * (size_t)k * d);
      arc_linear(pool, win, n, k * d, e->ev_c, e->ev_cb, y, d, 0);
      arc_gelu(y, (size_t)n * d);
      for (size_t i = 0; i < (size_t)n * d; ++i) y[i] += cur[i];
      for (int h = 0; h < t->nh; ++h)
        if (e->ev_o[h] && out->rows[h])
          arc_linear(pool, y, n, d, e->ev_o[h], e->ev_ob[h], out->logits[h] + (size_t)f * t->heads[h].n, t->heads[h].n, 1);
      memmove(v, v + (size_t)n * d, sizeof(float) * (size_t)(k - 1) * d);
    }
  }
  if (hp) {
    mx = arc_malloc(sizeof(float) * (size_t)EB * DE);
    z = arc_malloc(sizeof(float) * (size_t)EB * q);
    sum = arc_calloc(sizeof(float) * (size_t)(t->nh + 1) * q);
    double* acc = arc_calloc(sizeof(double) * (size_t)(t->nh + 1) * q);
    if (!mx || !z || !sum || !acc) {
      arc_free(acc);
      goto done;
    }
    for (int f = 0; f < T; f += EB) {
      int n = T - f < EB ? T - f : EB, nv = T_valid - f < n ? T_valid - f : n;
      for (int i = 0; i < e->n; ++i) early_norm(t, E, i, f, n, e->hp_nw[i], e->hp_nb[i], x + (size_t)i * EB * DE, DE);
      for (int h = 0; h < t->nh; ++h) {
        if (!e->hp_o[h] || !out->rows[h]) continue;
        const float* a = e->hp_mix + (size_t)h * MAX_EARLY;
        for (size_t c = 0; c < (size_t)n * DE; ++c) {
          float s = a[0] * x[c];
          for (int i = 1; i < e->n; ++i) s += a[i] * x[(size_t)i * EB * DE + c];
          mx[c] = s;
        }
        arc_linear(pool, mx, n, DE, e->hp_p[h], e->hp_pb[h], z, q, 0);
        arc_gelu(z, (size_t)n * q);
        if (e->hp_frame[h])
          arc_linear(pool, z, n, q, e->hp_o[h], e->hp_ob[h], out->logits[h] + (size_t)f * t->heads[h].n, t->heads[h].n, 1);
        else
          for (int r = 0; r < nv; ++r)
            for (int c = 0; c < q; ++c) acc[(size_t)h * q + c] += z[(size_t)r * q + c];
      }
    }
    for (int h = 0; h < t->nh; ++h) {
      if (!e->hp_o[h] || !out->rows[h] || e->hp_frame[h]) continue;
      for (int c = 0; c < q; ++c) sum[(size_t)h * q + c] = (float)(acc[(size_t)h * q + c] / (T_valid > 1 ? T_valid : 1));
      arc_linear(pool, sum + (size_t)h * q, 1, q, e->hp_o[h], e->hp_ob[h], out->logits[h], t->heads[h].n, 1);
    }
    arc_free(acc);
  }
  rc = 0;
done:
  arc_free(x), arc_free(mx), arc_free(v), arc_free(win), arc_free(y), arc_free(z), arc_free(sum);
  return rc;
}

int arc_at2_tags_run(arc_at2_tags* t, arc_pool* pool, const float* H, int T, int T_valid, const int* pieces,
                     const int* piece_word, int L, int keep_debug, arc_at2_tag_out* out) {
  return arc_at2_tags_run_early(t, pool, H, NULL, T, T_valid, pieces, piece_word, L, keep_debug, out);
}

int arc_at2_tags_run_early(arc_at2_tags* t, arc_pool* pool, const float* H, const float* E, int T, int T_valid,
                           const int* pieces, const int* piece_word, int L, int keep_debug, arc_at2_tag_out* out) {
  memset(out, 0, sizeof *out);
  int D = t->D;
  if (!H) T = 0;
  if (T_valid > T || T_valid < 0) T_valid = T;
  if (L > t->max_pieces) L = t->max_pieces;
  int W = 0;
  for (int i = 0; i < L; ++i)
    if (piece_word[i] + 1 > W) W = piece_word[i] + 1;
  if (!L) W = 0;
  int N = 1 + T + W, Nmax = N > L ? N : L;
  size_t big = (size_t)Nmax * (size_t)(t->ff > 3 * D ? t->ff : 3 * D);
  float* x = arc_calloc(sizeof(float) * (size_t)N * D);
  float* y = arc_malloc(sizeof(float) * (size_t)Nmax * (D > t->d_enc ? D : t->d_enc));
  float* qkv = arc_malloc(sizeof(float) * (size_t)Nmax * 3 * D);
  float* att = arc_malloc(sizeof(float) * (size_t)Nmax * D);
  float* hid = arc_malloc(sizeof(float) * big);
  uint8_t* kv = arc_malloc((size_t)Nmax + 1);
  int rc = -1;
  if (!x || !y || !qkv || !att || !hid || !kv) goto done;
  /* row 0: CLS + type 0 */
  for (int c = 0; c < D; ++c) x[c] = t->cls[c] + t->typ[c];
  /* audio rows: LayerNorm(d_enc) -> Linear -> + sinusoid + type 1 */
  if (T) {
    float* a = arc_malloc(sizeof(float) * (size_t)T * t->d_enc);
    if (!a) goto done;
    memcpy(a, H, sizeof(float) * (size_t)T * t->d_enc);
    arc_layernorm(a, T, t->d_enc, t->d_enc, t->ap_ln_w, t->ap_ln_b, t->eps);
    arc_linear(pool, a, T, t->d_enc, t->ap, t->ap_b, x + D, D, 0);
    arc_free(a);
    for (int f = 0; f < T; ++f) {
      float* r = x + (size_t)(1 + f) * D;
      for (int i = 0; i < D; i += 2) {
        float ang = (float)f / powf(10000.0f, (float)i / (float)D);
        r[i] += sinf(ang);
        r[i] += t->typ[D + i];
        if (i + 1 < D) {
          r[i + 1] += cosf(ang);
          r[i + 1] += t->typ[D + i + 1];
        }
      }
    }
  }
  /* word rows: the word channel (pieces -> 2 layers -> norm -> mean per word) + word position + type 2 */
  if (W) {
    float* p = arc_malloc(sizeof(float) * (size_t)L * D);
    if (!p) goto done;
    for (int i = 0; i < L; ++i) {
      int id = pieces[i] < 0 || pieces[i] > t->n_tok ? t->n_tok : pieces[i];
      for (int c = 0; c < D; ++c) p[(size_t)i * D + c] = t->wemb[(size_t)id * D + c] + t->wpos_p[(size_t)i * D + c];
    }
    memset(kv, 1, (size_t)L);
    for (int l = 0; l < t->wc_layers; ++l)
      if (layer_fwd(t, pool, &t->wc[l], p, L, kv, y, qkv, att, hid)) {
        arc_free(p);
        goto done;
      }
    arc_layernorm(p, L, D, D, t->wnorm_w, t->wnorm_b, t->eps);
    float* wr = x + (size_t)(1 + T) * D;
    float* cnt = arc_calloc(sizeof(float) * (size_t)W);
    for (int i = 0; i < L; ++i) {
      int j = piece_word[i];
      if (j < 0) continue;
      cnt[j] += 1.0f;
      for (int c = 0; c < D; ++c) wr[(size_t)j * D + c] += p[(size_t)i * D + c];
    }
    for (int j = 0; j < W; ++j)
      for (int c = 0; c < D; ++c) wr[(size_t)j * D + c] /= cnt[j] > 1.0f ? cnt[j] : 1.0f;
    arc_free(cnt);
    arc_free(p);
    if (keep_debug) {
      out->wc = arc_malloc(sizeof(float) * (size_t)W * D);
      memcpy(out->wc, wr, sizeof(float) * (size_t)W * D);
    }
    for (int j = 0; j < W; ++j) {
      int pj = j < t->max_words ? j : t->max_words - 1;
      for (int c = 0; c < D; ++c) {
        wr[(size_t)j * D + c] += t->wpos[(size_t)pj * D + c];
        wr[(size_t)j * D + c] += t->typ[2 * D + c];
      }
    }
  }
  if (keep_debug) {
    out->x0 = arc_malloc(sizeof(float) * (size_t)N * D);
    memcpy(out->x0, x, sizeof(float) * (size_t)N * D);
  }
  for (int i = 0; i < N; ++i) kv[i] = !(i >= 1 && i <= T && i - 1 >= T_valid);
  for (int l = 0; l < t->n_layers; ++l)
    if (layer_fwd(t, pool, &t->tr[l], x, N, kv, y, qkv, att, hid)) goto done;
  arc_layernorm(x, N, D, D, t->norm_w, t->norm_b, t->eps);
  out->T = T;
  out->W = W;
  out->D = D;
  out->trunk = x;
  x = NULL;
  out->logits = arc_calloc(sizeof(float*) * (size_t)(t->nh + 1));
  out->n_heads = t->nh;
  out->rows = arc_calloc(sizeof(int) * (size_t)(t->nh + 1));
  for (int h = 0; h < t->nh; ++h) {
    if (t->on && !t->on[h]) continue;   /* a skipped head: no projection, no output */
    const arc_at2_head* hd = &t->heads[h];
    const float* src;
    int rows;
    if (hd->kind == ARC_AT2_WORD || hd->kind == ARC_AT2_WBIN) src = out->trunk + (size_t)(1 + T) * D, rows = W;
    else if (hd->kind == ARC_AT2_FRAME || hd->kind == ARC_AT2_SEC || hd->kind == ARC_AT2_FBIN) src = out->trunk + D, rows = T;
    else src = out->trunk, rows = 1;
    if (!rows) continue;
    out->logits[h] = arc_malloc(sizeof(float) * (size_t)rows * hd->n);
    arc_linear(pool, src, rows, D, t->hw[h], t->hb[h], out->logits[h], hd->n, 0);
    out->rows[h] = rows;
  }
  if (E && T && t->e.n && early_add(t, pool, E, T, T_valid, out)) goto done;
  rc = 0;
done:
  arc_free(x);
  arc_free(y);
  arc_free(qkv);
  arc_free(att);
  arc_free(hid);
  arc_free(kv);
  if (rc) arc_at2_tag_out_free(out);
  return rc;
}

/* ------------------------------------------------------------------ decode */

static float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
static void softmax(const float* x, int n, float* p) {
  float m = x[0];
  for (int i = 1; i < n; ++i) m = x[i] > m ? x[i] : m;
  double s = 0;
  for (int i = 0; i < n; ++i) s += (p[i] = expf(x[i] - m));
  for (int i = 0; i < n; ++i) p[i] = (float)(p[i] / s);
}

typedef struct {
  arc_at2_span* s;
  int n, cap;
} spans_t;
static void push(spans_t* v, int head, int label, int a, int b, float p) {
  if (v->n == v->cap) {
    int nc = v->cap ? 2 * v->cap : 32;
    arc_at2_span* ns = arc_malloc(sizeof(arc_at2_span) * (size_t)nc);
    if (v->n) memcpy(ns, v->s, sizeof(arc_at2_span) * (size_t)v->n);
    arc_free(v->s);
    v->s = ns;
    v->cap = nc;
  }
  v->s[v->n++] = (arc_at2_span){head, label, a, b, p};
}

/* runs of equal non-zero labels lab[0..n); p of a run = mean of prob(i, label) */
static void runs(spans_t* v, int head, const int* lab, int n, const float* P, int ldp, int col_is_label, int col) {
  int i = 0;
  while (i < n) {
    if (lab[i] <= 0) {
      i++;
      continue;
    }
    int j = i;
    while (j < n && lab[j] == lab[i]) j++;
    int c = col_is_label ? lab[i] : col;
    double s = 0;
    for (int k = i; k < j; ++k) s += P[(size_t)k * ldp + c];
    push(v, head, lab[i], i, j, (float)(s / (j - i)));
    i = j;
  }
}

void arc_at2_decoded_free(arc_at2_decoded* d) {
  if (!d) return;
  for (int i = 0; i < d->n_heads; ++i) {
    if (d->p) arc_free(d->p[i]);
    if (d->p_raw) arc_free(d->p_raw[i]);
    if (d->thr) arc_free(d->thr[i]);
  }
  arc_free(d->p);
  arc_free(d->p_raw);
  arc_free(d->thr);
  arc_free(d->shown);
  arc_free(d->rows);
  arc_free(d->label);
  arc_free(d->spans);
  memset(d, 0, sizeof *d);
}

/* probabilities of one head's logits x [R, n] at temperature T (REG / SEC: T unused) */
static float* head_probs(const arc_at2_head* hd, const float* x, int R, float T, int* rows_out) {
  int n = hd->n;
  float* p = NULL;
  float iT = 1.0f / T;
  switch (hd->kind) {
    case ARC_AT2_WORD:
    case ARC_AT2_CLS:
    case ARC_AT2_SOFT: {
      p = arc_malloc(sizeof(float) * (size_t)R * n);
      float* z = arc_malloc(sizeof(float) * (size_t)n);
      for (int r = 0; r < R; ++r) {
        for (int c = 0; c < n; ++c) z[c] = x[(size_t)r * n + c] * iT;
        softmax(z, n, p + (size_t)r * n);
      }
      arc_free(z);
      break;
    }
    case ARC_AT2_WBIN:
    case ARC_AT2_FBIN:
    case ARC_AT2_FRAME:
    case ARC_AT2_BIN:
    case ARC_AT2_MBIN:
    case ARC_AT2_SOFT_MB:
      p = arc_malloc(sizeof(float) * (size_t)R * n);
      for (size_t i = 0; i < (size_t)R * n; ++i) p[i] = sigm(x[i] * iT);
      break;
    case ARC_AT2_REG:
      p = arc_malloc(sizeof(float) * (size_t)n);
      for (int c = 0; c < n; ++c) p[c] = (float)((double)x[c] * hd->zsd[c] + hd->zmean[c]);
      break;
    case ARC_AT2_SEC: {   /* second s = frames with floor(f * 0.08) == s; mean logit, then sigmoid */
      int S = (int)ceil(R * 0.08);
      if (S < 1) S = 1;
      p = arc_calloc(sizeof(float) * (size_t)S * n);
      float* cnt = arc_calloc(sizeof(float) * (size_t)S);
      for (int r = 0; r < R; ++r) {
        int s = (int)floor(r * 0.08f);
        if (s > S - 1) s = S - 1;
        cnt[s] += 1;
        for (int c = 0; c < n; ++c) p[(size_t)s * n + c] += x[(size_t)r * n + c];
      }
      for (int s = 0; s < S; ++s)
        for (int c = 0; c < n; ++c) p[(size_t)s * n + c] = sigm(p[(size_t)s * n + c] / (cnt[s] > 1 ? cnt[s] : 1));
      arc_free(cnt);
      R = S;
      break;
    }
  }
  *rows_out = R;
  return p;
}

int arc_at2_tags_decode(const arc_at2_tags* t, const arc_at2_tag_out* o, arc_at2_decoded* d) {
  memset(d, 0, sizeof *d);
  d->n_heads = t->nh;
  d->p = arc_calloc(sizeof(float*) * (size_t)(t->nh + 1));
  d->rows = arc_calloc(sizeof(int) * (size_t)(t->nh + 1));
  d->label = arc_malloc(sizeof(int) * (size_t)(t->nh + 1));
  d->shown = arc_malloc((size_t)t->nh + 1);
  memset(d->shown, 1, (size_t)t->nh + 1);
  const arc_at2_cal_head* cal = t->cal_on ? t->cal[o->T > 0 ? 0 : 1] : NULL;
  if (cal) {
    d->calibrated = 1;
    d->p_raw = arc_calloc(sizeof(float*) * (size_t)(t->nh + 1));
    d->thr = arc_calloc(sizeof(float*) * (size_t)(t->nh + 1));
  }
  spans_t v = {0};
  int* lab = arc_malloc(sizeof(int) * (size_t)((o->T > o->W ? o->T : o->W) + 1));
  for (int h = 0; h < t->nh; ++h) {
    const arc_at2_head* hd = &t->heads[h];
    int n = hd->n, R = o->rows[h];
    const float* x = o->logits[h];
    d->label[h] = -1;
    if (!R || !x) continue;
    const arc_at2_cal_head* C = cal ? &cal[h] : NULL;
    const float* th = C ? C->thr : NULL;
    int Rp = R;
    float* p = head_probs(hd, x, R, C ? C->T : 1.0f, &Rp);
    if (C) {
      int r2;
      d->p_raw[h] = C->T != 1.0f ? head_probs(hd, x, R, 1.0f, &r2) : NULL;
      if (!d->p_raw[h]) {
        d->p_raw[h] = arc_malloc(sizeof(float) * (size_t)Rp * n);
        memcpy(d->p_raw[h], p, sizeof(float) * (size_t)Rp * n);
      }
      if (th) {
        d->thr[h] = arc_malloc(sizeof(float) * (size_t)n);
        memcpy(d->thr[h], th, sizeof(float) * (size_t)n);
      }
    }
    switch (hd->kind) {
      case ARC_AT2_WORD:
        for (int r = 0; r < R; ++r) {
          const float* xr = x + (size_t)r * n;
          const float* pr = p + (size_t)r * n;
          int b = 0;
          if (th) {   /* the best tag class, kept only at or above its threshold */
            b = arc_at2_cal_word_class(pr, n, th);
          } else {
            for (int c = 1; c < n; ++c)
              if (xr[c] > xr[b]) b = c;
          }
          lab[r] = b;
        }
        runs(&v, h, lab, R, p, n, 1, 0);
        break;
      case ARC_AT2_WBIN:
      case ARC_AT2_FBIN:
      case ARC_AT2_FRAME:
        for (int c = 0; c < n; ++c) {
          /* run label: the class (class 0 as n, since 0 reads as "off"; set back below) */
          int lv = hd->kind == ARC_AT2_FRAME ? (c ? c : n) : 1;
          float tc = th ? th[c] : 0.5f;
          for (int r = 0; r < R; ++r) lab[r] = p[(size_t)r * n + c] >= tc ? lv : 0;
          int s0 = v.n;
          runs(&v, h, lab, R, p, n, 0, c);
          if (hd->kind == ARC_AT2_FRAME && c == 0)
            for (int k = s0; k < v.n; ++k) v.s[k].label = 0;
        }
        break;
      case ARC_AT2_CLS:
      case ARC_AT2_SOFT: {
        int b = 0;
        for (int c = 1; c < n; ++c)
          if (x[c] > x[b]) b = c;
        if (hd->kind == ARC_AT2_CLS) d->label[h] = b;
        if (th && t->cal_abstain) d->shown[h] = p[b] >= th[b];
        break;
      }
      default:
        break;
    }
    d->p[h] = p;
    d->rows[h] = Rp;
  }
  arc_free(lab);
  d->spans = v.s;
  d->n_spans = v.n;
  return 0;
}
