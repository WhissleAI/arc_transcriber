/* Parity of the Arc Transcriber v2 names linker in C against the PyTorch reference dumps (tools/dump_at2_tags.py):
 *
 *   build/test_at2_link MODEL/tags REF_DIR [--threads 4] [--c-trunk]
 *
 * REF_DIR/lists/list_{10,100,10000}.json are the names lists (E_<n>.npy their encoded rows); each REF_DIR/<uid>/ref.json
 * holds the linked mentions of the audio path and the text path (link_a / link_t: spans, heard words, n-gram ids, the
 * mention vector) and per list size the linker's candidates, p_not_in_list, decision and names record. The trunk word
 * states come from the reference (a_trunk.npy / t_trunk.npy), or with --c-trunk from libarc's own tag layer.
 * Checked: spoken keys and n-gram ids (exact), list rows (cosine), mention vectors, candidate probabilities and
 * p_not_in_list (abs diff), and identical decisions (state, entity, via) for every mention and list size.
 * Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE. */
#include <dirent.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "arc_at2_link.h"
#include "arc_at2_tags.h"
#include "arc_base.h"
#include "npy.h"

static const arc_json* J(const arc_json* o, const char* k) { return arc_json_get(o, k); }
static int jlen(const arc_json* a) {
  int n = 0;
  while (arc_json_at(a, n)) n++;
  return n;
}

typedef struct {
  arc_name_entry* e;
  const char*** al;
  int n;
  arc_json* j;
} names_t;
static int load_names(const char* path, names_t* o) {
  char* s = NULL;
  size_t n = 0;
  if (arc_read_file(path, &s, &n)) return -1;
  o->j = arc_json_parse(s, n);
  arc_free(s);
  if (!o->j) return -1;
  o->n = jlen(o->j);
  o->e = calloc((size_t)o->n + 1, sizeof(arc_name_entry));
  o->al = calloc((size_t)o->n + 1, sizeof(char**));
  for (int i = 0; i < o->n; ++i) {
    const arc_json* x = arc_json_at(o->j, i);
    o->e[i].name = arc_json_str(J(x, "name"), "");
    o->e[i].kind = arc_json_str(J(x, "kind"), NULL);
    const arc_json* a = J(x, "aliases");
    int na = jlen(a);
    o->al[i] = calloc((size_t)na + 1, sizeof(char*));
    for (int k = 0; k < na; ++k) o->al[i][k] = arc_json_str(arc_json_at(a, k), "");
    o->e[i].aliases = o->al[i];
    o->e[i].n_aliases = na;
  }
  return 0;
}

int main(int argc, char** argv) {
  if (argc < 3) {
    fprintf(stderr, "usage: %s MODEL/tags REF_DIR [--threads N] [--c-trunk] [-v]\n", argv[0]);
    return 2;
  }
  int threads = 4, ctrunk = 0, verbose = 0;
  for (int i = 3; i < argc; ++i) {
    if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--c-trunk")) ctrunk = 1;
    else if (!strcmp(argv[i], "-v")) verbose = 1;
  }
  arc_pool* pool = arc_pool_create(threads);
  arc_at2_linker* L = arc_at2_linker_load(argv[1], NULL);
  if (!L) {
    fprintf(stderr, "load: %s\n", arc_geterr());
    return 1;
  }
  arc_at2_tags* T = ctrunk ? arc_at2_tags_load(argv[1]) : NULL;
  if (ctrunk && !T) {
    fprintf(stderr, "tags: %s\n", arc_geterr());
    return 1;
  }
  float tl, tn;
  arc_at2_linker_thresholds(L, &tl, &tn);
  const int sizes[3] = {10, 100, 10000};
  names_t nl[3];
  arc_at2_list* lists[3];
  int fail = 0;
  double list_ms[3];
  for (int k = 0; k < 3; ++k) {
    char p[1400];
    snprintf(p, sizeof p, "%s/lists/list_%d.json", argv[2], sizes[k]);
    if (load_names(p, &nl[k])) {
      fprintf(stderr, "no %s\n", p);
      return 1;
    }
    double t0 = arc_time_ms();
    lists[k] = arc_at2_list_new(L, pool, nl[k].e, nl[k].n);
    list_ms[k] = arc_time_ms() - t0;
    snprintf(p, sizeof p, "%s/lists/E_%d.npy", argv[2], sizes[k]);
    int nd;
    long sh[4];
    float* E = npy_load(p, &nd, sh);
    int R = arc_at2_list_rows(lists[k]);
    double mc = 1, mx = 0;
    if (!E || sh[0] != R) {
      printf("list %d: rows %d, reference %ld\n", sizes[k], R, E ? sh[0] : -1);
      fail++;
    } else {
      const float* C = arc_at2_list_emb(lists[k]);
      for (int r = 0; r < R; ++r) {
        double dot = 0;
        for (int c = 0; c < 256; ++c) {
          dot += (double)C[(size_t)r * 256 + c] * E[(size_t)r * 256 + c];
          double d = fabs(C[(size_t)r * 256 + c] - E[(size_t)r * 256 + c]);
          if (d > mx) mx = d;
        }
        if (dot < mc) mc = dot;
      }
      if (mc < 0.99999 || mx > 1e-4) fail++;
    }
    printf("list %5d: %d rows, encoded in %.1f ms, min cos %.8f, max abs %.2g\n", sizes[k], R, list_ms[k], mc, mx);
    free(E);
  }
  DIR* dd = opendir(argv[2]);
  struct dirent* e;
  char* names[512];
  int nu = 0;
  while ((e = readdir(dd)) && nu < 512)
    if (e->d_name[0] != '.' && strcmp(e->d_name, "lists")) names[nu++] = arc_strdup(e->d_name);
  closedir(dd);
  for (int i = 0; i < nu; ++i)
    for (int j = i + 1; j < nu; ++j)
      if (strcmp(names[i], names[j]) > 0) {
        char* x = names[i];
        names[i] = names[j];
        names[j] = x;
      }
  int n_tie = 0, n_m = 0, n_dec = 0, dec_bad = 0, key_bad = 0, rec_bad = 0, n_linked = 0;
  double max_pd = 0, min_qcos = 1, link_ms[3] = {0, 0, 0}, rec_ms[3] = {0, 0, 0};
  for (int u = 0; u < nu; ++u) {
    char dir[1400], p[1500];
    snprintf(dir, sizeof dir, "%s/%s", argv[2], names[u]);
    snprintf(p, sizeof p, "%s/ref.json", dir);
    char* js = NULL;
    size_t jn = 0;
    if (arc_read_file(p, &js, &jn)) continue;
    arc_json* ref = arc_json_parse(js, jn);
    arc_free(js);
    for (int path = 0; path < 2; ++path) {
      const arc_json* lk = J(ref, path ? "link_t" : "link_a");
      const arc_json* spj = J(lk, "spans");
      int S = jlen(spj);
      if (!S) continue;
      /* trunk word states */
      float* words = NULL;
      int W = 0;
      float* trunk_ref = NULL;
      if (!ctrunk) {
        snprintf(p, sizeof p, "%s/%s_trunk.npy", dir, path ? "t" : "a");
        int nd;
        long sh[4];
        trunk_ref = npy_load(p, &nd, sh);
        int Tf = path ? 0 : (int)arc_json_num(J(ref, "T_full"), 0);
        W = (int)sh[0] - 1 - Tf;
        words = trunk_ref + (size_t)(1 + Tf) * 512;
      }
      arc_at2_tag_out o;
      memset(&o, 0, sizeof o);
      if (ctrunk) {
        const arc_json* wj = J(ref, path ? "gold" : "own");
        int nw = jlen(wj);
        const char** ws = arc_malloc(sizeof(char*) * (size_t)(nw + 1));
        for (int k = 0; k < nw; ++k) ws[k] = arc_json_str(arc_json_at(wj, k), "");
        int *pc, *pw, nwk;
        int Lp = arc_at2_tags_pieces(T, ws, nw, &pc, &pw, &nwk);
        float* H = NULL;
        long Tn = 0;
        if (!path) {
          snprintf(p, sizeof p, "%s/enc.npy", dir);
          int nd;
          long sh[4];
          H = npy_load(p, &nd, sh);
          Tn = sh[0];
        }
        arc_at2_tags_run(T, pool, H, (int)Tn, path ? 0 : (int)arc_json_num(J(ref, "T"), 0), pc, pw, Lp, 0, &o);
        words = o.trunk + (size_t)(1 + o.T) * 512;
        W = o.W;
        free(H);
        arc_free(ws);
        arc_free(pc);
        arc_free(pw);
      }
      int(*sp)[2] = malloc(sizeof(int[2]) * (size_t)S);
      const char** heard = malloc(sizeof(char*) * (size_t)S);
      for (int s = 0; s < S; ++s) {
        sp[s][0] = (int)arc_json_num(arc_json_at(arc_json_at(spj, s), 0), 0);
        sp[s][1] = (int)arc_json_num(arc_json_at(arc_json_at(spj, s), 1), 0);
        heard[s] = arc_json_str(arc_json_at(J(lk, "heard"), s), "");
        char* hk = arc_at2_spoken(heard[s]);
        int ok = !strcmp(hk, arc_json_str(arc_json_at(J(lk, "heard_keys"), s), "?"));
        /* the mention's n-gram ids: of trim_key(key), or the key when that is empty */
        char* tk = arc_at2_trim_key(hk);
        int* ids;
        int m = arc_at2_ngram_ids(tk[0] ? tk : hk, &ids);
        const arc_json* rid = arc_json_at(J(lk, "m_ids"), s);
        int idok = m == jlen(rid);
        for (int q = 0; idok && q < m; ++q) idok = ids[q] == (int)arc_json_num(arc_json_at(rid, q), -1);
        if (!ok || !idok) {
          key_bad++;
          printf("  %s spoken(\"%s\") = \"%s\" vs \"%s\"; n-gram ids %s\n", names[u], heard[s], hk,
                 arc_json_str(arc_json_at(J(lk, "heard_keys"), s), "?"), idok ? "same" : "DIFFER");
        }
        arc_free(ids);
        arc_free(tk);
        arc_free(hk);
      }
      arc_at2_link_res* res = calloc((size_t)S, sizeof *res);
      arc_at2_name_rec* rec = calloc((size_t)S, sizeof *rec);
      for (int k = 0; k < 3; ++k) {
        char ks[16];
        snprintf(ks, sizeof ks, "%d", sizes[k]);
        const arc_json* lr = J(J(lk, "lists"), ks);
        double t0 = arc_time_ms();
        arc_at2_link_spans(L, pool, lists[k], words, W, (const int(*)[2])sp, S, heard, res);
        double t1 = arc_time_ms();
        arc_at2_names_records(lists[k], heard, res, S, tl, tn, 1, rec);
        link_ms[k] += t1 - t0;
        rec_ms[k] += arc_time_ms() - t1;
        for (int s = 0; s < S; ++s) {
          const arc_json* rr = arc_json_at(J(lr, "results"), s);
          const arc_json* rd = arc_json_at(J(lr, "records"), s);
          if (k == 0) {
            const arc_json* q = arc_json_at(J(lk, "q"), s);
            double dot = 0;
            for (int c = 0; c < 256; ++c) dot += res[s].q[c] * arc_json_num(arc_json_at(q, c), 0);
            if (dot < min_qcos) min_qcos = dot;
            n_m++;
          }
          double pd = fabs(res[s].p_not_in_list - arc_json_num(J(rr, "p_not_in_list"), -9));
          const arc_json* c0 = arc_json_at(J(rr, "candidates"), 0);
          int rtop = (int)arc_json_num(arc_json_at(c0, 0), -1);
          double rp = arc_json_num(arc_json_at(c0, 1), -9);
          if (res[s].n_cand && fabs(res[s].cand_p[0] - rp) > pd) pd = fabs(res[s].cand_p[0] - rp);
          if (pd > max_pd) max_pd = pd;
          /* decision */
          const char* rstate = arc_json_str(arc_json_at(arc_json_at(J(lr, "decide"), s), 0), "?");
          const char* mstate = arc_at2_state_name(rec[s].linker_state);
          n_dec++;
          int bad = strcmp(rstate, mstate) || (res[s].n_cand && res[s].cand[0] != rtop);
          const char* rent = arc_json_str(J(rd, "entity"), NULL);
          const char* ment = rec[s].entry >= 0 ? arc_at2_list_name(lists[k], rec[s].entry) : NULL;
          int rbad = strcmp(arc_json_str(J(rd, "state"), "?"), arc_at2_state_name(rec[s].state)) ||
                     strcmp(arc_json_str(J(rd, "via"), "?"), rec[s].via) || (!!rent != !!ment) || (rent && strcmp(rent, ment));
          n_linked += rec[s].state == ARC_AT2_LINKED;
          /* an exact tie: two entries with the same spoken form score identically (here and in the reference: torch.topk
           * then returns either first, and the shared p = 0.5 sits on t_link to within rounding); not a parity failure */
          const arc_json* c1 = arc_json_at(J(rr, "candidates"), 1);
          int tie = res[s].n_cand > 1 && res[s].cand_p[0] == res[s].cand_p[1] && c1 && arc_json_num(arc_json_at(c1, 1), -1) == rp &&
                    fabs(rp - tl) < 1e-5;
          if (tie && (bad || rbad)) {
            n_tie++;
            printf("  %s %s n=%-5d \"%s\": exact tie between entries %d and %d (p %.9f / reference %.9f): not counted\n", names[u],
                   path ? "t" : "a", sizes[k], heard[s], res[s].cand[0], res[s].cand[1], res[s].cand_p[0], rp);
            continue;
          }
          if (bad || rbad || verbose)
            printf("  %s %s n=%-5d \"%s\": linker %s (top %d p %.9f, nil %.4f) vs ref %s (top %d p %.9f, nil %.4f); record %s %s via %s vs "
                   "%s %s via %s%s\n",
                   names[u], path ? "t" : "a", sizes[k], heard[s], mstate, res[s].n_cand ? res[s].cand[0] : -1,
                   res[s].n_cand ? res[s].cand_p[0] : 0, res[s].p_not_in_list, rstate, rtop, rp, arc_json_num(J(rr, "p_not_in_list"), -9),
                   arc_at2_state_name(rec[s].state), ment ? ment : "-", rec[s].via, arc_json_str(J(rd, "state"), "?"), rent ? rent : "-",
                   arc_json_str(J(rd, "via"), "?"), bad || rbad ? "  MISMATCH" : "");
          dec_bad += bad;
          rec_bad += rbad;
        }
      }
      free(res);
      free(rec);
      free(sp);
      free(heard);
      free(trunk_ref);
      arc_at2_tag_out_free(&o);
    }
    arc_json_free(ref);
  }
  printf("{\"mentions\": %d, \"decisions\": %d, \"linker_mismatch\": %d, \"record_mismatch\": %d, \"key_mismatch\": %d, \"linked\": %d, \"exact_ties\": %d, "
         "\"max_p_diff\": %.3g, \"min_q_cos\": %.8f, \"trunk\": \"%s\", \"ms_per_mention\": [%.2f, %.2f, %.2f], "
         "\"ms_records_per_mention\": [%.2f, %.2f, %.2f], \"list_encode_ms\": [%.1f, %.1f, %.1f]}\n",
         n_m, n_dec, dec_bad, rec_bad, key_bad, n_linked, n_tie, max_pd, min_qcos, ctrunk ? "libarc" : "reference", link_ms[0] / (n_m ? n_m : 1),
         link_ms[1] / (n_m ? n_m : 1), link_ms[2] / (n_m ? n_m : 1), rec_ms[0] / (n_m ? n_m : 1), rec_ms[1] / (n_m ? n_m : 1),
         rec_ms[2] / (n_m ? n_m : 1), list_ms[0], list_ms[1], list_ms[2]);
  fail += dec_bad + rec_bad + key_bad + (max_pd > 1e-3) + (min_qcos < 0.99999);
  printf(fail ? "FAIL\n" : "PASS\n");
  for (int k = 0; k < 3; ++k) arc_at2_list_free(lists[k]);
  arc_at2_linker_free(L);
  arc_at2_tags_free(T);
  arc_pool_destroy(pool);
  return fail ? 1 : 0;
}
