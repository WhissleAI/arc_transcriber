/* Arc Transcriber v2 ASR: libarc's front end, streaming chunk loop and greedy RNNT around the NFT2 encoder backend
 * (arc_nft2_be.h), configured from asr/config.json (layers, d_model, mels, cache shapes, vocabulary, chunking per
 * lookahead). The reference is NeMo's cache-aware streaming (conformer_stream_step fed CacheAwareStreamingAudioBuffer
 * chunks, pad_and_drop_preencoded off); tools/dump_at2_asr.py writes it and build/test_at2_asr compares.
 * Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE. */
#define _POSIX_C_SOURCE 200809L
#include "arc_at2_asr.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "arc_base.h"
#include "arc_nft2.h"
#include "arc_nft2_be.h"

#define NFFT 512
#define HOP 160
#define WIN 400

struct arc_at2_asr {
  arc_nft2_dims d;
  arc_nft2_be* be;
  int sampling[2];          /* a chunk with fewer mel frames than this is not fed (NeMo's sampling_frames) */
  int first_pre;            /* pre-encode cache frames of chunk 0 (0) */
  float preemph, guard;
  char lookahead[16];    /* the opened one */
  float tail_pad_s;         /* silence appended to each utterance before streaming (config tail_pad_s, 0.5) */
  float window[NFFT];       /* the 400-sample window centred in 512 */
  float* fb;                /* [n_mels, 257] */
  arc_fft* fft;
  int early[ARC_NFT2_MAX_EARLY];   /* the layers behind d.early (0-based) */
  char** piece;             /* [vocab] UTF-8 */
  int n_piece;
};

static double num(const arc_json* o, const char* k, double d) { return arc_json_num(arc_json_get(o, k), d); }

void arc_at2_asr_destroy(arc_at2_asr* a) {
  if (!a) return;
  arc_nft2_be_free(a->be);
  arc_fft_destroy(a->fft);
  arc_free(a->fb);
  for (int i = 0; i < a->n_piece; ++i) arc_free(a->piece[i]);
  arc_free(a->piece);
  arc_free(a);
}

static int load_tokens(arc_at2_asr* a, const char* dir) {
  char path[1300];
  snprintf(path, sizeof path, "%s/tokens.txt", dir);
  char* t = NULL;
  size_t n = 0;
  if (arc_read_file(path, &t, &n)) return -1;
  int V = a->d.vocab;
  a->piece = arc_calloc(sizeof(char*) * (size_t)(V + 1));
  int k = 0;
  char* p = t;
  while (p && *p && k < V) {
    char* e = strchr(p, '\n');
    if (e) *e = 0;
    size_t l = strlen(p);
    if (l && p[l - 1] == '\r') p[--l] = 0;
    char* sp = strrchr(p, ' ');   /* "<piece> <id>" */
    if (sp) *sp = 0;
    a->piece[k++] = arc_strdup(p);
    p = e ? e + 1 : NULL;
  }
  arc_free(t);
  a->n_piece = k;
  if (k != V) {
    arc_seterr("%s: %d pieces, %d expected", path, k, V);
    return -1;
  }
  return 0;
}

const char* arc_at2_asr_lookahead(const arc_at2_asr* a) { return a ? a->lookahead : ""; }

arc_at2_asr* arc_at2_asr_create(const char* dir, const char* lookahead, int threads, char* err, size_t err_len) {
  arc_seterr("%s", "");
  arc_json* oc = NULL;
  arc_at2_asr* a = arc_calloc(sizeof *a);
  if (!a) goto fail;
  if (threads <= 0) threads = 4;
  char path[1300];
  snprintf(path, sizeof path, "%s/config.json", dir);
  char* t = NULL;
  size_t tn = 0;
  if (arc_read_file(path, &t, &tn)) goto fail;
  oc = arc_json_parse(t, tn);
  arc_free(t);
  if (!oc) goto fail;
  arc_nft2_dims* d = &a->d;
  d->n_layers = (int)num(oc, "n_layers", 24);
  d->d_model = (int)num(oc, "d_model", 1024);
  d->n_mels = (int)num(oc, "n_mels", 128);
  d->cache_ch = (int)num(oc, "last_channel_cache_size", 70);
  d->conv_cache = (int)num(oc, "conv_cache", 8);
  d->pred_layers = (int)num(oc, "pred_rnn_layers", 2);
  d->pred_hidden = (int)num(oc, "pred_hidden", 640);
  d->joint_hidden = (int)num(oc, "joint_hidden", 640);
  d->vocab = (int)num(oc, "vocab_size", 1024);
  d->blank = (int)num(oc, "blank_id", d->vocab);
  d->max_sym = (int)num(oc, "max_symbols_per_frame", 10);
  const arc_json* sfr = arc_json_get(oc, "sampling_frames");
  a->sampling[0] = (int)arc_json_num(arc_json_at(sfr, 0), 1);
  a->sampling[1] = (int)arc_json_num(arc_json_at(sfr, 1), 8);
  a->preemph = (float)num(oc, "preemph", 0.97);
  a->guard = (float)num(oc, "log_zero_guard_value", 5.960464477539063e-08);
  a->tail_pad_s = (float)num(oc, "tail_pad_s", 0.5);
  const char* la = lookahead ? lookahead : arc_json_str(arc_json_get(oc, "default_lookahead"), "70,1");
  const arc_json* lk = arc_json_get(arc_json_get(oc, "lookaheads"), la);
  snprintf(a->lookahead, sizeof a->lookahead, "%s", la);
  if (!lk) {
    arc_seterr("%s: no lookahead \"%s\"", path, la);
    goto fail;
  }
  d->first = (int)num(lk, "first_chunk_frames", 0);
  d->chunk = (int)num(lk, "shift_size_frames", 0);
  d->pre = (int)num(lk, "pre_encode_cache_size", 9);
  snprintf(d->graph, sizeof d->graph, "%s", arc_json_str(arc_json_get(lk, "graph"), ""));
  snprintf(d->first_graph, sizeof d->first_graph, "%s", arc_json_str(arc_json_get(lk, "first_chunk_graph"), ""));
  const arc_json* ej = arc_json_get(oc, "early_layers");
  if (ej) {
    const arc_json *lj = arc_json_get(ej, "layers"), *oj = arc_json_get(ej, "outputs");
    int n = 0;
    while (arc_json_at(lj, n)) n++;
    int ok = n >= 1 && n <= ARC_NFT2_MAX_EARLY && !arc_json_at(oj, n);
    for (int i = 0; ok && i < n; ++i) {
      const char* nm = arc_json_str(arc_json_at(oj, i), "");
      a->early[i] = (int)arc_json_num(arc_json_at(lj, i), -1);
      ok = nm[0] && strlen(nm) < sizeof d->early[i] && a->early[i] >= 0 && a->early[i] < d->n_layers;
      if (ok) snprintf(d->early[i], sizeof d->early[i], "%s", nm);
    }
    if (!ok) {
      arc_seterr("%s: early_layers needs 1 to %d layers, each with its graph output name", path, ARC_NFT2_MAX_EARLY);
      goto fail;
    }
    d->n_early = n;
  }
  int bad = num(oc, "n_fft", NFFT) != NFFT || num(oc, "hop_length", HOP) != HOP || num(oc, "win_length", WIN) != WIN ||
            strcmp(arc_json_str(arc_json_get(oc, "normalize"), "NA"), "NA") || d->blank != d->vocab ||
            num(oc, "mag_power", 2.0) != 2.0 || d->first <= 0 || d->chunk <= 0 || !d->graph[0] || !d->first_graph[0];
  if (bad) {
    arc_seterr("%s: unsupported front end / vocabulary / chunk settings", path);
    goto fail;
  }
  /* front end constants */
  snprintf(path, sizeof path, "%s/frontend.npz", dir);
  float win[WIN];
  a->fb = arc_malloc(sizeof(float) * (size_t)d->n_mels * (NFFT / 2 + 1));
  if (!a->fb || arc_npz_f32(path, "window.npy", win, WIN) != WIN ||
      arc_npz_f32(path, "fb.npy", a->fb, d->n_mels * (NFFT / 2 + 1)) != d->n_mels * (NFFT / 2 + 1))
    goto fail;
  memcpy(a->window + (NFFT - WIN) / 2, win, sizeof win);
  if (!(a->fft = arc_fft_create(NFFT))) goto fail;
  if (load_tokens(a, dir)) goto fail;
  if (!(a->be = arc_nft2_be_open(dir, d, 0, threads))) goto fail;
  arc_json_free(oc);
  return a;
fail:
  if (err && err_len) snprintf(err, err_len, "%s", arc_geterr()[0] ? arc_geterr() : "arc_at2_asr_create failed");
  arc_json_free(oc);
  arc_at2_asr_destroy(a);
  return NULL;
}

int arc_at2_asr_early(const arc_at2_asr* a, const int** layers) {
  if (layers) *layers = a->early;
  return a->d.n_early;
}
int arc_at2_asr_vocab(const arc_at2_asr* a) { return a->n_piece; }
const char* arc_at2_asr_piece(const arc_at2_asr* a, int id) { return id >= 0 && id < a->n_piece ? a->piece[id] : ""; }
void arc_at2_asr_geometry(const arc_at2_asr* a, int* first, int* shift, int* pre, int* d_model, int* n_mels) {
  if (first) *first = a->d.first;
  if (shift) *shift = a->d.chunk;
  if (pre) *pre = a->d.pre;
  if (d_model) *d_model = a->d.d_model;
  if (n_mels) *n_mels = a->d.n_mels;
}

/* NeMo AudioToMelSpectrogramPreprocessor (normalize NA, no dither): pre-emphasis, centred |STFT|^2 with zero padding
 * (n_fft 512, hop 160, window 400), log(fb @ p + guard); its valid length, n // 160 frames (the STFT's extra last
 * frame is masked by the preprocessor and not streamed). M [nf, n_mels] */
/* encoder frames that cover F mel frames (the full-sequence encoder length: three halvings) */
static int covering(int F) {
  for (int k = 0; k < 3; ++k) F = F / 2 + 1;
  return F;
}

static float* log_mel(const arc_at2_asr* a, const float* y, int n, int* nf) {
  int F = n / HOP, nm = a->d.n_mels;
  *nf = F;
  float* x = arc_calloc(sizeof(float) * (size_t)(n + NFFT));
  float* M = arc_malloc(sizeof(float) * (size_t)(F > 0 ? F : 1) * nm);
  if (!x || !M) {
    arc_free(x);
    arc_free(M);
    return NULL;
  }
  float* xp = x + NFFT / 2;
  if (n > 0) xp[0] = y[0];
  for (int i = 1; i < n; ++i) xp[i] = y[i] - a->preemph * y[i - 1];
  float fr[NFFT], p[NFFT / 2 + 1];
  double spec[NFFT + 2], work[2 * NFFT + 4];
  for (int t = 0; t < F; ++t) {
    const float* s = x + (size_t)t * HOP;
    for (int k = 0; k < NFFT; ++k) fr[k] = s[k] * a->window[k];
    arc_rfft(a->fft, fr, spec, work);
    for (int k = 0; k <= NFFT / 2; ++k) {
      float re = (float)spec[2 * k], im = (float)spec[2 * k + 1];
      float mag = sqrtf(re * re + im * im);
      p[k] = mag * mag;
    }
    for (int b = 0; b < nm; ++b) {
      const float* w = a->fb + (size_t)b * (NFFT / 2 + 1);
      double acc = 0;
      for (int k = 0; k <= NFFT / 2; ++k) acc += (double)w[k] * p[k];
      M[(size_t)t * nm + b] = logf((float)acc + a->guard);
    }
  }
  arc_free(x);
  return M;
}

static int argmax(const float* v, int n) {
  int b = 0;
  for (int i = 1; i < n; ++i)
    if (v[i] > v[b]) b = i;
  return b;
}

static float logp_of(const float* row, int V1, int k) {
  double mx = row[0];
  for (int i = 1; i < V1; ++i)
    if (row[i] > mx) mx = row[i];
  double s = 0;
  for (int i = 0; i < V1; ++i) s += exp((double)row[i] - mx);
  return (float)((double)row[k] - mx - log(s));
}

/* frame-synchronous greedy RNNT (NeMo greedy, max_symbols per frame) over H [T, d] */
static int greedy(arc_at2_asr* a, const float* H, int T, arc_at2_hyp* h) {
  const arc_nft2_dims* d = &a->d;
  int J = d->joint_hidden, V1 = d->vocab + 1, blank = d->blank, cap = 64, n = 0, rc = 0;
  h->ids = arc_malloc(sizeof(int) * (size_t)cap);
  h->frames = arc_malloc(sizeof(int) * (size_t)cap);
  h->logp = arc_malloc(sizeof(float) * (size_t)cap);
  float* hc = arc_calloc(sizeof(float) * (size_t)2 * d->pred_layers * d->pred_hidden);
  float* g = arc_malloc(sizeof(float) * (size_t)J);
  float* Fe = arc_malloc(sizeof(float) * (size_t)(T > 0 ? T : 1) * J);
  float* row = arc_malloc(sizeof(float) * (size_t)V1);
  if (!h->ids || !h->frames || !h->logp || !hc || !g || !Fe || !row) rc = -1;
  if (!rc && T > 0 && (arc_nft2_be_pred(a->be, blank, hc, g) || arc_nft2_be_joint_enc(a->be, H, T, Fe))) rc = -1;
  for (int t = 0; !rc && t < T; ++t) {
    for (int sym = 0; sym < d->max_sym; ++sym) {
      if (arc_nft2_be_joint(a->be, Fe + (size_t)t * J, 1, g, row)) {
        rc = -1;
        break;
      }
      int k = argmax(row, V1);
      if (k == blank) break;
      if (n == cap) {
        cap *= 2;
        int* ni = arc_malloc(sizeof(int) * (size_t)cap);
        int* nf = arc_malloc(sizeof(int) * (size_t)cap);
        float* nl = arc_malloc(sizeof(float) * (size_t)cap);
        if (!ni || !nf || !nl) {
          arc_free(ni);
          arc_free(nf);
          arc_free(nl);
          rc = -1;
          break;
        }
        memcpy(ni, h->ids, sizeof(int) * (size_t)n);
        memcpy(nf, h->frames, sizeof(int) * (size_t)n);
        memcpy(nl, h->logp, sizeof(float) * (size_t)n);
        arc_free(h->ids);
        arc_free(h->frames);
        arc_free(h->logp);
        h->ids = ni;
        h->frames = nf;
        h->logp = nl;
      }
      h->ids[n] = k;
      h->frames[n] = t;
      h->logp[n++] = logp_of(row, V1, k);
      if (arc_nft2_be_pred(a->be, k, hc, g)) {
        rc = -1;
        break;
      }
    }
  }
  h->n_tok = n;
  arc_free(hc);
  arc_free(g);
  arc_free(Fe);
  arc_free(row);
  return rc;
}

/* pieces -> words: a piece starting with U+2581 (E2 96 81) opens a word */
static int words(arc_at2_asr* a, arc_at2_hyp* h) {
  h->words = arc_calloc(sizeof(arc_at2_word) * (size_t)(h->n_tok + 1));
  size_t tl = 1;
  for (int i = 0; i < h->n_tok; ++i) tl += strlen(arc_at2_asr_piece(a, h->ids[i])) + 1;
  char* buf = arc_malloc(tl);
  h->text = arc_malloc(tl);
  if (!h->words || !buf || !h->text) {
    arc_free(buf);
    return -1;
  }
  int nw = 0;
  int start = -1;
  buf[0] = 0;
  size_t bl = 0;
  for (int i = 0; i <= h->n_tok; ++i) {
    const char* p = i < h->n_tok ? arc_at2_asr_piece(a, h->ids[i]) : NULL;
    int opens = p && !strncmp(p, "\xe2\x96\x81", 3);
    if (start >= 0 && (!p || opens)) {
      buf[bl] = 0;
      if (bl) {
        arc_at2_word* w = &h->words[nw++];
        w->text = arc_strdup(buf);
        w->p0 = start;
        w->p1 = i;
        w->start = (float)(h->frames[start] * 0.08);
        w->end = (float)((h->frames[i - 1] + 1) * 0.08);
        if (w->end > h->duration) w->end = h->duration;      /* emitted in the tail padding */
        if (w->start > w->end) w->start = w->end;
      }
      start = -1;
      bl = 0;
    }
    if (!p) break;
    if (start < 0) start = i;
    const char* q = opens ? p + 3 : p;
    size_t ql = strlen(q);
    memcpy(buf + bl, q, ql);
    bl += ql;
  }
  h->n_words = nw;
  size_t k = 0;
  for (int i = 0; i < nw; ++i) {
    size_t l = strlen(h->words[i].text);
    if (i) h->text[k++] = ' ';
    memcpy(h->text + k, h->words[i].text, l);
    k += l;
  }
  h->text[k] = 0;
  arc_free(buf);
  return 0;
}

/* The tags are read from the clip as it ends. The silence added for the last words changes every encoder frame of the
 * chunk it falls into (attention sees the whole chunk), and the tag layer was trained without it: 1step Arc Full read
 * the voice right on 96 of 150 far-microphone clips with it, on 121 without. So the chunk in which the clip ends is
 * read twice from the same caches: with the silence for the words, and here without it for the tags.
 * x: [pre-encode cache | mel frames of the clip only], n rows. Writes *k frames; the caches c stay as they are. */
static int clean_end(arc_at2_asr* a, const arc_nft2_cache* c, int first, const float* x, int n, float* out, float* early, int cap, int* k) {
  arc_nft2_cache* q = arc_nft2_be_cache_copy(a->be, c);
  *k = 0;
  if (!q) return -1;
  int rc = arc_nft2_be_chunk(a->be, q, first, x, n, out, early, cap, k);
  arc_nft2_be_cache_free(q);
  return rc;
}

arc_at2_hyp* arc_at2_asr_run(arc_at2_asr* a, const float* pcm, size_t n) {
  const arc_nft2_dims* d = &a->d;
  int D = d->d_model, nm = d->n_mels;
  arc_at2_hyp* h = arc_calloc(sizeof *h);
  if (!h) return NULL;
  h->d_model = D;
  h->n_mels = nm;
  /* the clip + tail_pad_s of silence: the last words' frames get their lookahead, and the short final chunk NeMo's
   * stream drops holds only silence (without it the stream loses its last word or two) */
  size_t np = n + (size_t)(a->tail_pad_s * 16000 + 0.5);
  float* y = arc_calloc(sizeof(float) * (np ? np : 1));
  if (!y) goto fail;
  memcpy(y, pcm, sizeof(float) * n);
  int F = 0;
  float* M = log_mel(a, y, (int)np, &F);
  arc_free(y);
  if (!M) goto fail;
  /* the frames covering the clip: the full-sequence encoder length of n // 160 mel frames (3 x (L // 2 + 1)) */
  {
    h->T_audio = covering((int)(n / HOP));
    h->duration = (float)n / 16000.0f;
  }
  h->mel = M;
  h->n_mel = F;
  /* encoder frames out: at most one per 8 mel frames per chunk, plus slack */
  int cap = F / 4 + 64;
  h->H = arc_malloc(sizeof(float) * (size_t)cap * D);
  int DE = d->n_early * D;   /* the early layers' row width, 0: none */
  h->n_early = d->n_early;
  if (DE) h->E = arc_malloc(sizeof(float) * (size_t)cap * DE);
  int big = d->pre + (d->first > d->chunk ? d->first : d->chunk);
  float* xb = arc_malloc(sizeof(float) * (size_t)big * nm);
  float* ob = arc_malloc(sizeof(float) * (size_t)(big / 2 + 8) * D);
  float* eb = DE ? arc_malloc(sizeof(float) * (size_t)(big / 2 + 8) * DE) : NULL;
  arc_nft2_cache* c = arc_nft2_be_cache_new(a->be);
  /* the clip's own mel frames, and the encoder frames of its last chunk read without the added silence */
  int Fc = 0, Tc = 0, kc = 0;
  float *Mc = np > n ? log_mel(a, pcm, (int)n, &Fc) : NULL, *Hc = NULL, *Ec = NULL;
  int rc = !h->H || !xb || !ob || !c || (DE && (!h->E || !eb)) || (np > n && !Mc) ? -1 : 0, T = 0;
  for (int idx = 0; !rc && idx < F;) {
    int first = idx == 0;
    int size = first ? d->first : d->chunk;
    int nn = idx + size <= F ? size : F - idx;
    if (nn < a->sampling[first ? 0 : 1]) break;
    int pre_n = first ? a->first_pre : d->pre, xn = 0;
    /* [pre-encode cache (zero-padded on the left at the stream start) | new frames] */
    int have = idx < pre_n ? idx : pre_n;
    memset(xb, 0, sizeof(float) * (size_t)(pre_n - have) * nm);
    memcpy(xb + (size_t)(pre_n - have) * nm, M + (size_t)(idx - have) * nm, sizeof(float) * (size_t)have * nm);
    memcpy(xb + (size_t)pre_n * nm, M + (size_t)idx * nm, sizeof(float) * (size_t)nn * nm);
    xn = pre_n + nn;
    int k = 0;
    if (Mc && idx < Fc && idx + size >= Fc) {
      int nc = Fc - idx;
      float* xc = arc_malloc(sizeof(float) * (size_t)(pre_n + nc) * nm);
      Hc = arc_malloc(sizeof(float) * (size_t)(big / 2 + 8) * D);
      Ec = DE ? arc_malloc(sizeof(float) * (size_t)(big / 2 + 8) * DE) : NULL;
      if (!xc || !Hc || (DE && !Ec)) rc = -1;
      else {
        memcpy(xc, xb, sizeof(float) * (size_t)pre_n * nm);
        memcpy(xc + (size_t)pre_n * nm, Mc + (size_t)idx * nm, sizeof(float) * (size_t)nc * nm);
        Tc = T;
        rc = clean_end(a, c, first, xc, pre_n + nc, Hc, Ec, big / 2 + 8, &kc);
      }
      arc_free(xc);
      if (rc) break;
    }
    if (arc_nft2_be_chunk(a->be, c, first, xb, xn, ob, eb, big / 2 + 8, &k)) {
      rc = -1;
      break;
    }
    if (T + k > cap) {
      cap = 2 * (T + k);
      float* nh = arc_malloc(sizeof(float) * (size_t)cap * D);
      if (!nh) {
        rc = -1;
        break;
      }
      memcpy(nh, h->H, sizeof(float) * (size_t)T * D);
      arc_free(h->H);
      h->H = nh;
      if (DE) {
        float* ne = arc_malloc(sizeof(float) * (size_t)cap * DE);
        if (!ne) {
          rc = -1;
          break;
        }
        memcpy(ne, h->E, sizeof(float) * (size_t)T * DE);
        arc_free(h->E);
        h->E = ne;
      }
    }
    memcpy(h->H + (size_t)T * D, ob, sizeof(float) * (size_t)k * D);
    if (DE) memcpy(h->E + (size_t)T * DE, eb, sizeof(float) * (size_t)k * DE);
    T += k;
    h->n_chunks++;
    idx += size;
  }
  arc_nft2_be_cache_free(c);
  arc_free(xb);
  arc_free(ob);
  arc_free(eb);
  arc_free(Mc);
  h->T = T;
  rc = rc || greedy(a, h->H, T, h) || words(a, h);
  if (!rc && kc > 0) {   /* the words are read: from here on H (and E) are the tag layer's */
    if (kc > h->T_audio - Tc) kc = h->T_audio - Tc;
    if (kc > T - Tc) kc = T - Tc;
    if (kc > 0) memcpy(h->H + (size_t)Tc * D, Hc, sizeof(float) * (size_t)kc * D);
    if (kc > 0 && DE) memcpy(h->E + (size_t)Tc * DE, Ec, sizeof(float) * (size_t)kc * DE);
  }
  arc_free(Hc);
  arc_free(Ec);
  if (rc) goto fail;
  return h;
fail:
  arc_at2_hyp_free(h);
  return NULL;
}

void arc_at2_hyp_free(arc_at2_hyp* h) {
  if (!h) return;
  arc_free(h->H);
  arc_free(h->E);
  arc_free(h->mel);
  arc_free(h->ids);
  arc_free(h->frames);
  arc_free(h->logp);
  for (int i = 0; i < h->n_words; ++i) arc_free(h->words[i].text);
  arc_free(h->words);
  arc_free(h->text);
  arc_free(h);
}

/* ------------------------------------------------------------------ live streaming (arc_at2_asr_stream_*) */
struct arc_at2_asr_stream {
  arc_at2_asr* a;
  arc_nft2_cache* c;
  /* pre-emphasised samples, absolute indices [xp_base, n_in) */
  float* xp;
  size_t xp_cap;
  long long xp_base, n_in, n_audio;
  float last;
  /* mel frames, absolute [M_base, F) */
  float* M;
  int M_cap, M_base, F;
  int idx;          /* next chunk's first new mel frame */
  int started;      /* chunk 0 ran */
  int finished;
  /* encoder frames, absolute [H_base, T) */
  float* H;
  int H_cap, H_base, T;
  float* E;         /* the early layers' rows of the same frames (models with early_layers), else NULL */
  int E_cap;
  /* greedy RNNT state and tokens, absolute [tok_base, n_tok) */
  float *hc, *g, *Fe, *row;
  int Fe_cap;
  int *ids, *frames;
  int tok_cap, tok_base, n_tok;
  float *xb, *ob, *eb;
  int big;
};

arc_at2_asr_stream* arc_at2_asr_stream_open(arc_at2_asr* a) {
  const arc_nft2_dims* d = &a->d;
  arc_at2_asr_stream* s = arc_calloc(sizeof *s);
  if (!s) return NULL;
  s->a = a;
  s->c = arc_nft2_be_cache_new(a->be);
  s->big = d->pre + (d->first > d->chunk ? d->first : d->chunk);
  s->xb = arc_malloc(sizeof(float) * (size_t)s->big * d->n_mels);
  s->ob = arc_malloc(sizeof(float) * (size_t)(s->big / 2 + 8) * d->d_model);
  s->hc = arc_calloc(sizeof(float) * (size_t)2 * d->pred_layers * d->pred_hidden);
  s->g = arc_malloc(sizeof(float) * (size_t)d->joint_hidden);
  s->row = arc_malloc(sizeof(float) * (size_t)(d->vocab + 1));
  if (d->n_early) s->eb = arc_malloc(sizeof(float) * (size_t)(s->big / 2 + 8) * d->n_early * d->d_model);
  if (!s->c || !s->xb || !s->ob || (d->n_early && !s->eb) || !s->hc || !s->g || !s->row || arc_nft2_be_pred(a->be, d->blank, s->hc, s->g)) {
    arc_at2_asr_stream_close(s);
    return NULL;
  }
  return s;
}

void arc_at2_asr_stream_close(arc_at2_asr_stream* s) {
  if (!s) return;
  arc_nft2_be_cache_free(s->c);
  arc_free(s->xp), arc_free(s->M), arc_free(s->H), arc_free(s->hc), arc_free(s->g), arc_free(s->Fe), arc_free(s->row);
  arc_free(s->ids), arc_free(s->frames), arc_free(s->xb), arc_free(s->ob), arc_free(s->E), arc_free(s->eb);
  arc_free(s);
}

static int grow(void** p, int* cap, int need, size_t elem) {
  if (need <= *cap) return 0;
  int nc = *cap ? *cap : 64;
  while (nc < need) nc *= 2;
  void* q = arc_malloc(elem * (size_t)nc);
  if (!q) return -1;
  if (*p) memcpy(q, *p, elem * (size_t)*cap);
  arc_free(*p);
  *p = q;
  *cap = nc;
  return 0;
}

/* mel frame t (absolute): pre-emphasised samples [t*160 - 256, t*160 + 256), zero outside [0, n_in) */
static void mel_frame(arc_at2_asr_stream* s, int t, float* out) {
  arc_at2_asr* a = s->a;
  float fr[NFFT], p[NFFT / 2 + 1];
  double spec[NFFT + 2], work[2 * NFFT + 4];
  long long s0 = (long long)t * HOP - NFFT / 2;
  for (int k = 0; k < NFFT; ++k) {
    long long i = s0 + k;
    float v = i >= 0 && i < s->n_in ? s->xp[i - s->xp_base] : 0.0f;
    fr[k] = v * a->window[k];
  }
  arc_rfft(a->fft, fr, spec, work);
  for (int k = 0; k <= NFFT / 2; ++k) {
    float re = (float)spec[2 * k], im = (float)spec[2 * k + 1];
    float mag = sqrtf(re * re + im * im);
    p[k] = mag * mag;
  }
  for (int b = 0; b < a->d.n_mels; ++b) {
    const float* w = a->fb + (size_t)b * (NFFT / 2 + 1);
    double acc = 0;
    for (int k = 0; k <= NFFT / 2; ++k) acc += (double)w[k] * p[k];
    out[b] = logf((float)acc + a->guard);
  }
}

/* greedy RNNT over encoder frames [t0, T) (frame-synchronous, so chunk by chunk = arc_at2_asr_run's greedy) */
static int greedy_frames(arc_at2_asr_stream* s, int t0) {
  arc_at2_asr* a = s->a;
  const arc_nft2_dims* d = &a->d;
  int J = d->joint_hidden, V1 = d->vocab + 1, n = s->T - t0;
  if (n <= 0) return 0;
  if (grow((void**)&s->Fe, &s->Fe_cap, n * J, sizeof(float))) return -1;
  if (arc_nft2_be_joint_enc(a->be, s->H + (size_t)(t0 - s->H_base) * d->d_model, n, s->Fe)) return -1;
  for (int t = 0; t < n; ++t)
    for (int sym = 0; sym < d->max_sym; ++sym) {
      if (arc_nft2_be_joint(a->be, s->Fe + (size_t)t * J, 1, s->g, s->row)) return -1;
      int k = argmax(s->row, V1);
      if (k == d->blank) break;
      int cap = s->tok_cap;
      if (grow((void**)&s->ids, &cap, s->n_tok - s->tok_base + 1, sizeof(int))) return -1;
      cap = s->tok_cap;
      if (grow((void**)&s->frames, &cap, s->n_tok - s->tok_base + 1, sizeof(int))) return -1;
      s->tok_cap = cap;
      s->ids[s->n_tok - s->tok_base] = k;
      s->frames[s->n_tok - s->tok_base] = t0 + t;
      s->n_tok++;
      if (arc_nft2_be_pred(a->be, k, s->hc, s->g)) return -1;
    }
  return 0;
}

/* run every chunk whose mel frames are in (finished: also the short last one, as arc_at2_asr_run) */
static int run_chunks(arc_at2_asr_stream* s) {
  arc_at2_asr* a = s->a;
  const arc_nft2_dims* d = &a->d;
  int nm = d->n_mels, D = d->d_model;
  for (;;) {
    int first = !s->started;
    int size = first ? d->first : d->chunk;
    int avail = s->F - s->idx;
    int nn = avail >= size ? size : avail;
    if (nn <= 0 || (nn < size && !s->finished)) break;
    if (nn < a->sampling[first ? 0 : 1]) break;
    int pre_n = first ? a->first_pre : d->pre;
    int have = s->idx < pre_n ? s->idx : pre_n;
    memset(s->xb, 0, sizeof(float) * (size_t)(pre_n - have) * nm);
    memcpy(s->xb + (size_t)(pre_n - have) * nm, s->M + (size_t)(s->idx - have - s->M_base) * nm, sizeof(float) * (size_t)have * nm);
    memcpy(s->xb + (size_t)pre_n * nm, s->M + (size_t)(s->idx - s->M_base) * nm, sizeof(float) * (size_t)nn * nm);
    int k = 0;
    if (arc_nft2_be_chunk(a->be, s->c, first, s->xb, pre_n + nn, s->ob, s->eb, s->big / 2 + 8, &k)) return -1;
    int cap = s->H_cap;
    if (grow((void**)&s->H, &cap, (s->T + k - s->H_base) * D, sizeof(float))) return -1;
    s->H_cap = cap;
    memcpy(s->H + (size_t)(s->T - s->H_base) * D, s->ob, sizeof(float) * (size_t)k * D);
    if (s->eb) {
      int DE = d->n_early * D;
      cap = s->E_cap;
      if (grow((void**)&s->E, &cap, (s->T + k - s->H_base) * DE, sizeof(float))) return -1;
      s->E_cap = cap;
      memcpy(s->E + (size_t)(s->T - s->H_base) * DE, s->eb, sizeof(float) * (size_t)k * DE);
    }
    int t0 = s->T;
    s->T += k;
    s->started = 1;
    s->idx += size;
    if (greedy_frames(s, t0)) return -1;
    /* drop mel frames no chunk needs again (keep the pre-encode cache) */
    int keep = s->idx - d->pre;
    if (keep > s->M_base) {
      int nk = s->F - keep;
      if (nk > 0) memmove(s->M, s->M + (size_t)(keep - s->M_base) * nm, sizeof(float) * (size_t)nk * nm);
      s->M_base = keep;
    }
    if (nn < size) break;
  }
  return 0;
}

static int compute_mels(arc_at2_asr_stream* s, int upto) {
  int nm = s->a->d.n_mels;
  for (; s->F < upto; s->F++) {
    int cap = s->M_cap;
    if (grow((void**)&s->M, &cap, (s->F + 1 - s->M_base) * nm, sizeof(float))) return -1;
    s->M_cap = cap;
    mel_frame(s, s->F, s->M + (size_t)(s->F - s->M_base) * nm);
  }
  /* drop samples no later frame reads */
  long long need = (long long)s->F * HOP - NFFT / 2;
  if (need > s->xp_base) {
    long long nk = s->n_in - need;
    if (nk > 0) memmove(s->xp, s->xp + (need - s->xp_base), sizeof(float) * (size_t)nk);
    s->xp_base = need;
  }
  return 0;
}

static int feed(arc_at2_asr_stream* s, const float* pcm, size_t n) {
  size_t used = (size_t)(s->n_in - s->xp_base);
  if (used + n > s->xp_cap) {
    size_t nc = s->xp_cap ? s->xp_cap : 16384;
    while (nc < used + n) nc *= 2;
    float* q = arc_malloc(sizeof(float) * nc);
    if (!q) return -1;
    if (used) memcpy(q, s->xp, sizeof(float) * used);
    arc_free(s->xp);
    s->xp = q;
    s->xp_cap = nc;
  }
  float pa = s->a->preemph;
  for (size_t i = 0; i < n; ++i) {
    float y = pcm ? pcm[i] : 0.0f;
    s->xp[used + i] = s->n_in + (long long)i == 0 ? y : y - pa * s->last;
    s->last = y;
  }
  s->n_in += (long long)n;
  return 0;
}

int arc_at2_asr_stream_push(arc_at2_asr_stream* s, const float* pcm, size_t n) {
  if (!s || s->finished) return -1;
  if (feed(s, pcm, n)) return -1;
  s->n_audio += (long long)n;
  /* frame t is complete once samples up to t*160 + 256 are in */
  long long ready = s->n_in >= NFFT / 2 ? (s->n_in - NFFT / 2) / HOP + 1 : 0;
  if (compute_mels(s, (int)ready)) return -1;
  return run_chunks(s);
}

int arc_at2_asr_stream_finish(arc_at2_asr_stream* s) {
  if (!s || s->finished) return -1;
  arc_at2_asr* a = s->a;
  const arc_nft2_dims* d = &a->d;
  size_t pad = (size_t)(a->tail_pad_s * 16000 + 0.5);
  /* the last chunk without the added silence, for the tags (clean_end), as arc_at2_asr_run */
  int nm = d->n_mels, D = d->d_model, DE = d->n_early * D, Fc = (int)(s->n_in / HOP), Tc = s->T, kc = 0, rc = 0;
  float *Hc = NULL, *Ec = NULL;
  if (pad && Fc > s->idx) {
    int first = !s->started, pre_n = first ? a->first_pre : d->pre, have = s->idx < pre_n ? s->idx : pre_n, nc = Fc - s->idx;
    float* xc = arc_calloc(sizeof(float) * (size_t)(pre_n + nc) * nm);
    Hc = arc_malloc(sizeof(float) * (size_t)(s->big / 2 + 8) * D);
    Ec = DE ? arc_malloc(sizeof(float) * (size_t)(s->big / 2 + 8) * DE) : NULL;
    if (!xc || !Hc || (DE && !Ec)) rc = -1;
    else {
      memcpy(xc + (size_t)(pre_n - have) * nm, s->M + (size_t)(s->idx - have - s->M_base) * nm, sizeof(float) * (size_t)have * nm);
      for (int t = 0; t < nc; ++t) {
        float* to = xc + (size_t)(pre_n + t) * nm;
        if (s->idx + t < s->F) memcpy(to, s->M + (size_t)(s->idx + t - s->M_base) * nm, sizeof(float) * (size_t)nm);
        else mel_frame(s, s->idx + t, to);
      }
      rc = clean_end(a, s->c, first, xc, pre_n + nc, Hc, Ec, s->big / 2 + 8, &kc);
    }
    arc_free(xc);
  }
  if (!rc && feed(s, NULL, pad)) rc = -1;
  s->finished = 1;
  /* the preprocessor's valid length: n // 160 frames, zero padding past the end */
  if (!rc && compute_mels(s, (int)(s->n_in / HOP))) rc = -1;
  if (!rc) rc = run_chunks(s);
  if (!rc && kc > 0) {
    int L = covering(Fc);
    if (kc > L - Tc) kc = L - Tc;
    if (kc > s->T - Tc) kc = s->T - Tc;
    if (kc > 0) memcpy(s->H + (size_t)(Tc - s->H_base) * D, Hc, sizeof(float) * (size_t)kc * D);
    if (kc > 0 && s->E) memcpy(s->E + (size_t)(Tc - s->H_base) * DE, Ec, sizeof(float) * (size_t)kc * DE);
  }
  arc_free(Hc);
  arc_free(Ec);
  return rc;
}

int arc_at2_asr_stream_frames(const arc_at2_asr_stream* s) { return s->T; }
int arc_at2_asr_stream_audio_frames(const arc_at2_asr_stream* s) {
  int L = covering((int)(s->n_audio / HOP));
  return s->finished && L < s->T ? L : s->T;
}
const float* arc_at2_asr_stream_H(const arc_at2_asr_stream* s, int t) {
  return t >= s->H_base && t < s->T ? s->H + (size_t)(t - s->H_base) * s->a->d.d_model : NULL;
}
const float* arc_at2_asr_stream_E(const arc_at2_asr_stream* s, int t) {
  return s->E && t >= s->H_base && t < s->T ? s->E + (size_t)(t - s->H_base) * s->a->d.n_early * s->a->d.d_model : NULL;
}
int arc_at2_asr_stream_tokens(const arc_at2_asr_stream* s) { return s->n_tok; }
int arc_at2_asr_stream_token(const arc_at2_asr_stream* s, int i, int* frame) {
  if (i < s->tok_base || i >= s->n_tok) return -1;
  if (frame) *frame = s->frames[i - s->tok_base];
  return s->ids[i - s->tok_base];
}
double arc_at2_asr_stream_audio_s(const arc_at2_asr_stream* s) { return (double)s->n_audio / 16000.0; }

void arc_at2_asr_stream_trim(arc_at2_asr_stream* s, int frame, int token) {
  int D = s->a->d.d_model;
  if (frame > s->T) frame = s->T;
  if (frame > s->H_base) {
    memmove(s->H, s->H + (size_t)(frame - s->H_base) * D, sizeof(float) * (size_t)(s->T - frame) * D);
    if (s->E) {
      size_t DE = (size_t)s->a->d.n_early * D;
      memmove(s->E, s->E + (size_t)(frame - s->H_base) * DE, sizeof(float) * (size_t)(s->T - frame) * DE);
    }
    s->H_base = frame;
  }
  if (token > s->n_tok) token = s->n_tok;
  if (token > s->tok_base) {
    int k = s->n_tok - token, o = token - s->tok_base;
    memmove(s->ids, s->ids + o, sizeof(int) * (size_t)k);
    memmove(s->frames, s->frames + o, sizeof(int) * (size_t)k);
    s->tok_base = token;
  }
}

int arc_at2_asr_stream_words(const arc_at2_asr_stream* s, int t0, int t1, arc_at2_word** out) {
  if (t0 < s->tok_base) t0 = s->tok_base;
  if (t1 > s->n_tok) t1 = s->n_tok;
  int n = t1 > t0 ? t1 - t0 : 0;
  arc_at2_hyp h;
  memset(&h, 0, sizeof h);
  h.n_tok = n;
  h.ids = s->ids + (t0 - s->tok_base);
  h.frames = s->frames + (t0 - s->tok_base);
  h.duration = (float)arc_at2_asr_stream_audio_s(s);
  if (words(s->a, &h)) {
    for (int i = 0; i < h.n_words; ++i) arc_free(h.words[i].text);
    arc_free(h.words);
    arc_free(h.text);
    *out = NULL;
    return 0;
  }
  arc_free(h.text);
  for (int i = 0; i < h.n_words; ++i) h.words[i].p0 += t0, h.words[i].p1 += t0;
  *out = h.words;
  return h.n_words;
}

void arc_at2_asr_words_free(arc_at2_word* w, int n) {
  if (!w) return;
  for (int i = 0; i < n; ++i) arc_free(w[i].text);
  arc_free(w);
}
