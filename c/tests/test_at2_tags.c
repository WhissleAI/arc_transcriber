/* Parity of the Arc Transcriber v2 tag layer in C against the PyTorch reference dumps (tools/dump_at2_tags.py):
 *
 *   build/test_at2_tags MODEL/tags REF_DIR [--threads 4] [--enc H_DIR] [--spm WORDS.jsonl] [--bench]
 *
 * REF_DIR/<uid>/ref.json + .npy per utterance: the word pieces (exact), the word channel output, the trunk input and
 * output, every head's logits (max abs diff, cosine), and the decoded tags (word classes and spans, utterance labels,
 * threshold decisions: identical) on the audio path (encoder frames + the model's own words) and the text path (the
 * gold words alone). --enc H_DIR: the audio path reads H from H_DIR/<uid>.npy instead (e.g. the streamed encoder of
 * libarc's ASR) and reports the decoded-tag agreement with the offline reference instead of exactness; --loose does
 * the same for the reference frames (int8 weights: decisions only, no tolerances). --spm: lines
 * {"w": word, "ids": [...]} from sentencepiece, checked exactly. --bench: CPU time per second of audio.
 * Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE. */
#include <dirent.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "arc_at2_tags.h"
#include "arc_base.h"
#include "npy.h"

static int g_fail = 0;
static double g_maxrel = 0, g_mincos = 1;

static float* npy(const char* dir, const char* name, long* rows, long* cols) {
  char p[1400];
  snprintf(p, sizeof p, "%s/%s.npy", dir, name);
  int nd = 0;
  long sh[4] = {0, 0, 0, 0};
  float* d = npy_load(p, &nd, sh);
  if (!d) return NULL;
  *rows = nd >= 1 ? sh[0] : 1;
  *cols = nd >= 2 ? sh[1] : 1;
  return d;
}

/* compare a[r, c] (ld) with b over rows [0, R) */
static void cmp(const char* uid, const char* what, const float* a, int lda, const float* b, int ldb, int R, int C, int verbose) {
  double mx = 0, ref = 0, dot = 0, na = 0, nb = 0;
  for (int r = 0; r < R; ++r)
    for (int c = 0; c < C; ++c) {
      double x = a[(size_t)r * lda + c], y = b[(size_t)r * ldb + c];
      double d = fabs(x - y);
      if (d > mx) mx = d;
      if (fabs(y) > ref) ref = fabs(y);
      dot += x * y, na += x * x, nb += y * y;
    }
  double cs = na > 0 && nb > 0 ? dot / sqrt(na * nb) : (na == nb ? 1 : 0);
  double rel = mx / (ref > 1 ? ref : 1);
  if (rel > g_maxrel) g_maxrel = rel;
  if (cs < g_mincos) g_mincos = cs;
  int bad = rel > 1e-3 || cs < 0.99999;
  if (bad) g_fail++;
  if (bad || verbose) printf("  %s %-14s max_abs %.3g rel %.3g cos %.8f%s\n", uid, what, mx, rel, cs, bad ? "  FAIL" : "");
}

static const arc_json* J(const arc_json* o, const char* k) { return arc_json_get(o, k); }

/* decoded tags vs the reference's dec_* object; returns mismatches (counted, printed) */
static int cmp_dec(const arc_at2_tags* t, const arc_at2_decoded* d, const arc_json* ref, const char* uid, const char* path,
                   int T_valid, int strict, int* n_items) {
  int bad = 0;
  for (int h = 0; h < arc_at2_tags_n_heads(t); ++h) {
    const arc_at2_head* hd = arc_at2_tags_head(t, h);
    const arc_json* r = J(ref, hd->name);
    if (!r || !d->p[h]) {
      if (!!r != !!d->p[h]) {
        printf("  %s %s %s: computed %d, reference %d\n", uid, path, hd->name, !!d->p[h], !!r);
        bad++;
      }
      continue;
    }
    int nh = 0;
    if (hd->kind == ARC_AT2_WORD) {
      const arc_json* am = J(r, "argmax");
      for (int k = 0; arc_json_at(am, k); ++k) {
        int rl = (int)arc_json_num(arc_json_at(am, k), -1);
        int b = 0;
        const float* p = d->p[h] + (size_t)k * hd->n;
        for (int c = 1; c < hd->n; ++c)
          if (p[c] > p[b]) b = c;
        (*n_items)++;
        if (b != rl) nh++;
      }
    } else if (hd->kind == ARC_AT2_CLS) {
      (*n_items)++;
      if (d->label[h] != (int)arc_json_num(J(r, "idx"), -1)) nh++;
    } else if (hd->kind == ARC_AT2_BIN || hd->kind == ARC_AT2_MBIN || hd->kind == ARC_AT2_SOFT_MB) {
      const arc_json* pp = J(r, "p");
      for (int c = 0; c < hd->n; ++c) {
        double rp = hd->kind == ARC_AT2_BIN ? arc_json_num(pp, 0) : arc_json_num(arc_json_at(pp, c), 0);
        (*n_items)++;
        if ((rp >= 0.5) != (d->p[h][c] >= 0.5f)) nh++;
        if (strict && fabs(rp - d->p[h][c]) > 1e-4) nh++;
      }
    } else if (hd->kind == ARC_AT2_SOFT) {
      const arc_json* pp = J(r, "p");
      int b = 0, rb = 0;
      for (int c = 0; c < hd->n; ++c) {
        if (d->p[h][c] > d->p[h][b]) b = c;
        if (arc_json_num(arc_json_at(pp, c), 0) > arc_json_num(arc_json_at(pp, rb), 0)) rb = c;
      }
      (*n_items)++;
      if (b != rb) nh++;
    } else if (hd->kind == ARC_AT2_REG) {
      const arc_json* vv = J(r, "value");
      for (int c = 0; c < hd->n; ++c) {
        double rv = arc_json_num(arc_json_at(vv, c), 0);
        (*n_items)++;
        if (strict && fabs(rv - d->p[h][c]) > 1e-3 * (fabs(rv) > 1 ? fabs(rv) : 1)) nh++;
      }
    } else if (hd->kind == ARC_AT2_SEC) {
      const arc_json* ps = J(r, "p_sec");
      for (int s = 0; arc_json_at(ps, s) && s < d->rows[h]; ++s)
        for (int c = 0; c < hd->n; ++c) {
          (*n_items)++;
          if ((arc_json_num(arc_json_at(arc_json_at(ps, s), c), 0) >= 0.5) != (d->p[h][(size_t)s * hd->n + c] >= 0.5f)) nh++;
        }
    }
    /* spans: WORD / WBIN spans, FRAME events (inside the valid frames) */
    if (hd->kind == ARC_AT2_WORD || hd->kind == ARC_AT2_WBIN || hd->kind == ARC_AT2_FRAME) {
      const arc_json* rs = J(r, hd->kind == ARC_AT2_FRAME ? "events" : "spans");
      int k = 0, ns = 0;
      for (int i = 0; i < d->n_spans; ++i) {
        const arc_at2_span* s = &d->spans[i];
        if (s->head != h) continue;
        if (hd->kind == ARC_AT2_FRAME && s->w0 >= T_valid) continue;
        ns++;
        const arc_json* q = arc_json_at(rs, k++);
        (*n_items)++;
        int w0 = (int)arc_json_num(J(q, hd->kind == ARC_AT2_FRAME ? "f0" : "w0"), -1);
        int w1 = (int)arc_json_num(J(q, hd->kind == ARC_AT2_FRAME ? "f1" : "w1"), -1);
        if (hd->kind == ARC_AT2_FRAME && s->w1 > T_valid && w1 == T_valid) w1 = s->w1;
        const char* lab = hd->kind == ARC_AT2_WBIN ? "" : arc_json_str(J(q, "label"), "?");
        const char* mine = hd->kind == ARC_AT2_WBIN ? "" : hd->labels[s->label];
        if (!q || w0 != s->w0 || w1 != s->w1 || strcmp(lab, mine)) {
          nh++;
          if (strict) printf("  %s %s %s span %s [%d,%d) vs ref %s [%d,%d)\n", uid, path, hd->name, mine, s->w0, s->w1, lab, w0, w1);
        }
      }
      int nr = 0;
      while (arc_json_at(rs, nr)) nr++;
      if (nr != ns) {
        nh += abs(nr - ns);
        if (strict) printf("  %s %s %s: %d spans, reference %d\n", uid, path, hd->name, ns, nr);
      }
    }
    if (nh && strict) printf("  %s %s %s: %d mismatches\n", uid, path, hd->name, nh);
    bad += nh;
  }
  return bad;
}

int main(int argc, char** argv) {
  if (argc < 3) {
    fprintf(stderr, "usage: %s MODEL/tags REF_DIR [--threads N] [--enc H_DIR] [--spm WORDS.jsonl] [--bench] [-v]\n", argv[0]);
    return 2;
  }
  int threads = 4, bench = 0, verbose = 0, loose = 0;
  const char *enc_dir = NULL, *spm_file = NULL;
  for (int i = 3; i < argc; ++i) {
    if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--enc") && i + 1 < argc) enc_dir = argv[++i];
    else if (!strcmp(argv[i], "--spm") && i + 1 < argc) spm_file = argv[++i];
    else if (!strcmp(argv[i], "--bench")) bench = 1;
    else if (!strcmp(argv[i], "-v")) verbose = 1;
    else if (!strcmp(argv[i], "--loose")) loose = 1;
  }
  arc_at2_tags* t = arc_at2_tags_load(argv[1]);
  if (!t) {
    fprintf(stderr, "load: %s\n", arc_geterr());
    return 1;
  }
  arc_pool* pool = arc_pool_create(threads);
  int D = arc_at2_tags_dim(t), DE = arc_at2_tags_d_enc(t);
  if (spm_file) {
    char* s = NULL;
    size_t n = 0;
    if (arc_read_file(spm_file, &s, &n)) return 1;
    int nw = 0, nbad = 0;
    for (char* l = strtok(s, "\n"); l; l = strtok(NULL, "\n")) {
      arc_json* j = arc_json_parse(l, strlen(l));
      if (!j) continue;
      const char* w = arc_json_str(J(j, "w"), "");
      int ids[512], k = arc_at2_spm_encode(arc_at2_tags_spm(t), w, ids, 512), ok = 1, m = 0;
      const arc_json* r = J(j, "ids");
      while (arc_json_at(r, m)) m++;
      if (m != k) ok = 0;
      for (int i = 0; ok && i < k; ++i) ok = ids[i] == (int)arc_json_num(arc_json_at(r, i), -1);
      if (!ok && nbad++ < 10) printf("  spm mismatch: \"%s\"\n", w);
      nw++;
      arc_json_free(j);
    }
    arc_free(s);
    printf("spm: %d words, %d mismatches\n", nw, nbad);
    if (nbad) g_fail++;
  }
  DIR* dd = opendir(argv[2]);
  if (!dd) return 1;
  char* names[512];
  int nu = 0;
  struct dirent* e;
  while ((e = readdir(dd)) && nu < 512)
    if (e->d_name[0] != '.' && strcmp(e->d_name, "lists")) {
      char p[1400];
      snprintf(p, sizeof p, "%s/%s/ref.json", argv[2], e->d_name);
      FILE* f = fopen(p, "rb");
      if (f) {
        fclose(f);
        names[nu++] = arc_strdup(e->d_name);
      }
    }
  closedir(dd);
  for (int i = 0; i < nu; ++i)
    for (int j = i + 1; j < nu; ++j)
      if (strcmp(names[i], names[j]) > 0) {
        char* x = names[i];
        names[i] = names[j];
        names[j] = x;
      }
  int dec_bad = 0, dec_items = 0, piece_bad = 0;
  double audio_s = 0, ms_audio = 0, ms_text = 0;
  for (int u = 0; u < nu; ++u) {
    char dir[1400];
    snprintf(dir, sizeof dir, "%s/%s", argv[2], names[u]);
    char p[1500];
    snprintf(p, sizeof p, "%s/ref.json", dir);
    char* js = NULL;
    size_t jn = 0;
    if (arc_read_file(p, &js, &jn)) continue;
    arc_json* ref = arc_json_parse(js, jn);
    arc_free(js);
    int T_valid = (int)arc_json_num(J(ref, "T"), 0);
    for (int path = 0; path < 2; ++path) {   /* 0 audio + own words, 1 gold words only */
      const char* pre = path ? "t" : "a";
      const arc_json* wj = J(ref, path ? "gold" : "own");
      int nw = 0;
      while (arc_json_at(wj, nw)) nw++;
      const char** words = arc_malloc(sizeof(char*) * (size_t)(nw + 1));
      for (int k = 0; k < nw; ++k) words[k] = arc_json_str(arc_json_at(wj, k), "");
      int *pc, *pw, nwk;
      int L = arc_at2_tags_pieces(t, words, nw, &pc, &pw, &nwk);
      const arc_json* rp = J(ref, path ? "pieces_t" : "pieces_a");
      int m = 0, ok = 1;
      while (arc_json_at(rp, m)) m++;
      if (m != L && !(L == 0 && m == 1)) ok = 0;
      for (int k = 0; ok && k < L; ++k) ok = pc[k] == (int)arc_json_num(arc_json_at(rp, k), -1);
      if (!ok) {
        piece_bad++;
        g_fail++;
        printf("  %s %s pieces differ (%d vs %d)\n", names[u], pre, L, m);
      }
      float* H = NULL;
      long T = 0, c = 0;
      int strict = 1;
      if (!path) {
        if (enc_dir) {
          char q[1500];
          snprintf(q, sizeof q, "%s/%s.npy", enc_dir, names[u]);
          int nd;
          long sh[4];
          H = npy_load(q, &nd, sh);
          T = H ? sh[0] : 0;
          c = H ? sh[1] : 0;
          strict = 0;
          T_valid = (int)T;
        } else
          H = npy(dir, "enc", &T, &c);
        if (!H || c != DE) {
          printf("  %s: no encoder frames\n", names[u]);
          g_fail++;
          free(H);
          arc_free(words);
          arc_free(pc);
          arc_free(pw);
          continue;
        }
      }
      arc_at2_tag_out o;
      double t0 = arc_time_ms();
      if (arc_at2_tags_run(t, pool, H, (int)T, path ? 0 : T_valid, pc, pw, L, 1, &o)) {
        printf("  %s run failed: %s\n", names[u], arc_geterr());
        g_fail++;
        continue;
      }
      double dt = arc_time_ms() - t0;
      for (int rep = 0; bench && rep < 3; ++rep) {   /* --bench: the best of 3 more runs, no debug copies */
        arc_at2_tag_out ob;
        double b0 = arc_time_ms();
        if (!arc_at2_tags_run(t, pool, H, (int)T, path ? 0 : T_valid, pc, pw, L, 0, &ob)) {
          double bt = arc_time_ms() - b0;
          if (bt < dt) dt = bt;
          arc_at2_tag_out_free(&ob);
        }
      }
      if (path) ms_text += dt;
      else ms_audio += dt, audio_s += T_valid * 0.08;
      if (strict && !loose) {
        long r, cc;
        char nm[64];
        snprintf(nm, sizeof nm, "%s_wc", pre);
        float* wc = o.W ? npy(dir, nm, &r, &cc) : NULL;
        if (wc) cmp(names[u], nm, o.wc, D, wc, D, o.W, D, verbose), free(wc);
        snprintf(nm, sizeof nm, "%s_x0", pre);
        float* x0 = npy(dir, nm, &r, &cc);
        if (x0) cmp(names[u], nm, o.x0, D, x0, D, (int)r, D, verbose), free(x0);
        snprintf(nm, sizeof nm, "%s_trunk", pre);
        float* tr = npy(dir, nm, &r, &cc);
        if (tr) {   /* CLS, the valid frames, the words */
          cmp(names[u], "trunk.cls", o.trunk, D, tr, D, 1, D, verbose);
          if (o.T) cmp(names[u], "trunk.audio", o.trunk + D, D, tr + D, D, T_valid, D, verbose);
          if (o.W) cmp(names[u], "trunk.words", o.trunk + (size_t)(1 + o.T) * D, D, tr + (size_t)(1 + o.T) * D, D, o.W, D, verbose);
          free(tr);
        }
        for (int h = 0; h < arc_at2_tags_n_heads(t); ++h) {
          const arc_at2_head* hd = arc_at2_tags_head(t, h);
          if (!o.logits[h]) continue;
          snprintf(nm, sizeof nm, "%s_lg_%s", pre, hd->name);
          float* lg = npy(dir, nm, &r, &cc);
          if (!lg) {
            printf("  %s missing %s\n", names[u], nm);
            g_fail++;
            continue;
          }
          int R = o.rows[h] == 1 ? 1 : (int)r;
          if (hd->kind == ARC_AT2_FRAME || hd->kind == ARC_AT2_SEC || hd->kind == ARC_AT2_FBIN) R = T_valid;
          char w2[96];
          snprintf(w2, sizeof w2, "%s.%s", pre, hd->name);
          cmp(names[u], w2, o.logits[h], hd->n, lg, hd->n, R, hd->n, verbose);
          free(lg);
        }
      }
      arc_at2_decoded d;
      arc_at2_tags_decode(t, &o, &d);
      int items = 0;
      int b = cmp_dec(t, &d, J(ref, path ? "dec_t" : "dec_a"), names[u], pre, path ? 0 : T_valid, strict && !loose, &items);
      dec_bad += b, dec_items += items;
      if (strict && b) g_fail++;
      arc_at2_decoded_free(&d);
      arc_at2_tag_out_free(&o);
      free(H);
      arc_free(words);
      arc_free(pc);
      arc_free(pw);
    }
    arc_json_free(ref);
  }
  printf("{\"utts\": %d, \"pieces_bad\": %d, \"decoded_items\": %d, \"decoded_mismatch\": %d, \"max_rel\": %.3g, \"min_cos\": %.8f, "
         "\"threads\": %d, \"audio_s\": %.1f, \"ms_audio_path\": %.1f, \"ms_text_path\": %.1f, \"ms_per_audio_s\": %.2f, \"enc\": \"%s\"}\n",
         nu, piece_bad, dec_items, dec_bad, g_maxrel, g_mincos, threads, audio_s, ms_audio, ms_text,
         audio_s > 0 ? ms_audio / audio_s : 0, enc_dir ? "external" : "reference");
  arc_pool_destroy(pool);
  arc_at2_tags_free(t);
  for (int i = 0; i < nu; ++i) arc_free(names[i]);
  if (enc_dir || loose) return 0;
  printf(g_fail ? "FAIL\n" : "PASS\n");
  return g_fail ? 1 : 0;
}
