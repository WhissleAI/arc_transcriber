/* Arc Transcriber v2 in libarc's public API (arc_at2_* in arc.h): the ASR part (arc_at2_asr.h, when built in) gives
 * the words and encoder frames, the tag layer (arc_at2_tags.h) every head, the linker (arc_at2_link.h) the names;
 * results are ordinary arc_result values (tags on words and spans as in v1) plus arc_utt_heads.
 * Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "arc_at2_hnum.h"
#include "arc_at2_link.h"
#include "arc_at2_tags.h"
#include "arc_engine.h"
#if defined(__has_include)
#if __has_include("arc_at2_asr.h")
#include "arc_at2_asr.h"
#define AT2_HAVE_ASR 1
#endif
#endif

struct arc_at2 {
  char* dir;
  arc_pool* pool;
  int threads;
  arc_at2_tags* tags;
  arc_at2_linker* linker;
  arc_at2_list* list;
  void* asr;   /* arc_at2_asr*, opened on first use */
  int asr_tried;
  arc_at2_hindi* hindi;   /* arc_at2_set_hindi: translate each final (off by default) */
  int hindi_num;          /* its config's num_placeholders */
  int keep_trunk;         /* arc_at2_keep_trunk: the trunk rows in each result */
  char lookahead[16];     /* arc_at2_set_lookahead; empty = the ASR config's default */
};

int arc_at2_set_lookahead(arc_at2* m, const char* lookahead) {
  if (!m || (lookahead && strlen(lookahead) >= sizeof m->lookahead)) return -1;
  snprintf(m->lookahead, sizeof m->lookahead, "%s", lookahead ? lookahead : "");
#ifdef AT2_HAVE_ASR
  arc_at2_asr_destroy((arc_at2_asr*)m->asr);
#endif
  m->asr = NULL;
  m->asr_tried = 0;
  return 0;
}

int arc_at2_set_hindi(arc_at2* m, int on, const arc_at2_hindi_config* c, char* err, size_t err_len) {
  if (!m) return -1;
  arc_at2_hindi_free(m->hindi);
  m->hindi = NULL;
  if (!on) return 0;
  arc_at2_hindi_config d;
  if (!c) {
    arc_at2_hindi_config_default(&d);
    d.threads = m->threads;
    c = &d;
  }
  char p[1200];
  snprintf(p, sizeof p, "%s/hindi", m->dir);
  m->hindi = arc_at2_hindi_create(p, c, err, err_len);
  m->hindi_num = c->num_placeholders;
  return m->hindi ? 0 : -1;
}

void arc_at2_keep_trunk(arc_at2* m, int on) {
  if (m) m->keep_trunk = on;
}

static int file_exists(const char* p) {
  FILE* f = fopen(p, "rb");
  if (f) fclose(f);
  return f != NULL;
}

int arc_model_kind(const char* dir) {
  char p[1200];
  snprintf(p, sizeof p, "%s/tags/tags.json", dir);
  if (file_exists(p)) return ARC_MODEL_AT2;
  snprintf(p, sizeof p, "%s/config.json", dir);
  char* t = NULL;
  size_t n = 0;
  if (arc_read_file(p, &t, &n)) return ARC_MODEL_UNKNOWN;
  arc_json* j = arc_json_parse(t, n);
  arc_free(t);
  int k = ARC_MODEL_V1;
  if (!j) k = ARC_MODEL_UNKNOWN;
  else if (!strcmp(arc_json_str(arc_json_get(arc_json_get(j, "backbone"), "type"), ""), "nft2")) k = ARC_MODEL_NFT2;
  arc_json_free(j);
  return k;
}

arc_at2* arc_at2_create(const char* dir, int threads, char* err, size_t err_len) {
  arc_seterr("%s", "");
  arc_at2* m = arc_calloc(sizeof *m);
  char p[1200];
  if (threads <= 0) threads = 4;
  m->threads = threads;
  m->dir = arc_strdup(dir);
  m->pool = arc_pool_create(threads);
  snprintf(p, sizeof p, "%s/tags", dir);
  if (!(m->tags = arc_at2_tags_load(p)) || !(m->linker = arc_at2_linker_load(p))) {
    if (err && err_len) snprintf(err, err_len, "%s", arc_geterr());
    arc_at2_destroy(m);
    return NULL;
  }
  return m;
}

void arc_at2_destroy(arc_at2* m) {
  if (!m) return;
#ifdef AT2_HAVE_ASR
  arc_at2_asr_destroy((arc_at2_asr*)m->asr);
#endif
  arc_at2_hindi_free(m->hindi);
  arc_at2_list_free(m->list);
  arc_at2_linker_free(m->linker);
  arc_at2_tags_free(m->tags);
  arc_pool_destroy(m->pool);
  arc_free(m->dir);
  arc_free(m);
}

int arc_at2_set_names(arc_at2* m, const arc_name_entry* names, int n) {
  if (!m) return -1;
  arc_at2_list_free(m->list);
  m->list = n > 0 ? arc_at2_list_new(m->linker, m->pool, names, n) : NULL;
  return 0;
}

/* label pattern rules: entity span label -> a list kind, or NULL (not a linkable name) */
static int ends_with(const char* s, const char* e) {
  size_t a = strlen(s), b = strlen(e);
  return a >= b && !strcmp(s + a - b, e);
}
static const char* type_kind(const char* t) {
  static const char* R[][2] = {
      {"person|doctor_name|ENTITY_PERSON", "person"},
      {"team", "team"},
      {"organization|clinic_name|hotel_name|ENTITY_ORG|company", "organization"},
      {"place|location|country|city|$.state|continent|game_map|ENTITY_LOC|ENTITY_GPE", "place"},
      {"work_product|$.book", "work"},
      {"product|brand|device_name|vehicle_make|operating_system|project_name", "product"},
      {"event", "event"},
      {"law|legal_ref", "law"},
      {"ENTITY_LUNAR", "lunar_feature"},
      {"ENTITY_SPACECRAFT", "spacecraft"},
      {"ENTITY_CELESTIAL", "celestial"},
      {"ENTITY_MISSION", "mission"}};
  for (size_t r = 0; r < sizeof R / sizeof *R; ++r) {
    char buf[160];
    snprintf(buf, sizeof buf, "%s", R[r][0]);
    for (char* a = strtok(buf, "|"); a; a = strtok(NULL, "|"))
      if (a[0] == '$' ? ends_with(t, a + 1) : strstr(t, a) != NULL) return R[r][1];
  }
  return NULL;
}

/* word heads whose spans become arc_utt.tags, in arc_word.tag priority order */
static const char* SPAN_HEADS[] = {"ent", "num", "pii", "tox", "claim_w"};

typedef struct {
  const char* text;
  float start, end;   /* < 0: no times */
} wtime;

/* The Hindi of one final: the trunk rows and pieces as they are, or (num_placeholders) with the spoken numbers the num
 * head marks rewritten to markers, the trunk run again on those words, a constrained decode and the numbers restored */
static char* hindi_final(arc_at2* m, const float* H, int T, const char** words, int nw, const arc_at2_tag_out* to,
                         const arc_at2_decoded* d, const int* pc, const int* pw, int L) {
  arc_at2_tags* tg = m->tags;
  if (!m->hindi_num) {
    arc_at2_hindi_input in = {.cls = to->trunk, .words = to->W ? to->trunk + (size_t)(1 + to->T) * to->D : NULL,
                              .n_words = to->W, .pieces = pc, .piece_word = pw, .n_pieces = L,
                              .audio = to->T ? to->trunk + to->D : NULL, .n_audio = to->T};
    return arc_at2_hindi_translate(m->hindi, &in, 0);
  }
  /* the num head's label per word ("" = none) gates the number runs */
  int hn = arc_at2_tags_head_index(tg, "num");
  const char** gate = arc_calloc(sizeof(char*) * (size_t)(to->W + 1));
  for (int w = 0; w < to->W; ++w) {
    gate[w] = "";
    if (hn >= 0 && d->p[hn]) {
      const arc_at2_head* hd = arc_at2_tags_head(tg, hn);
      const float* row = d->p[hn] + (size_t)w * hd->n;
      int c = 0;
      for (int k = 1; k < hd->n; ++k)
        if (row[k] > row[c]) c = k;
      if (c > 0) gate[w] = hd->labels[c];
    }
  }
  char** w2 = NULL;
  char* rst[ARC_AT2_NUM_MARKERS] = {0};
  int n2 = 0;
  int nm = arc_at2_num_rewrite(words, nw, gate, to->W, &w2, &n2, rst);
  arc_free(gate);
  int same = n2 == nw;
  for (int i = 0; same && i < nw; ++i) same = !strcmp(w2[i], words[i]);
  const arc_at2_tag_out* t2 = to;
  arc_at2_tag_out to2;
  int *pc2 = NULL, *pw2 = NULL, L2 = L, nk = 0, have2 = 0;
  const int *P = pc, *PW = pw;
  if (!same) {   /* the trunk again on the rewritten words (same audio) */
    L2 = arc_at2_tags_pieces(tg, (const char* const*)w2, n2, &pc2, &pw2, &nk);
    if (arc_at2_tags_run(tg, m->pool, H, T, T, pc2, pw2, L2, 0, &to2)) {
      arc_at2_words_free(w2, n2);
      for (int k = 0; k < nm; ++k) arc_free(rst[k]);
      arc_free(pc2);
      arc_free(pw2);
      return NULL;
    }
    have2 = 1;
    t2 = &to2;
    P = pc2;
    PW = pw2;
  }
  int need[16] = {0};
  for (int k = 0; k < nm; ++k) need[k] = 1;
  arc_at2_hindi_input in = {.cls = t2->trunk, .words = t2->W ? t2->trunk + (size_t)(1 + t2->T) * t2->D : NULL,
                            .n_words = t2->W, .pieces = P, .piece_word = PW, .n_pieces = L2,
                            .audio = t2->T ? t2->trunk + t2->D : NULL, .n_audio = t2->T, .need = need};
  int cap = 400;
  int* ids = arc_malloc(sizeof(int) * (size_t)cap);
  int n = ids ? arc_at2_hindi_translate_ids(m->hindi, &in, 0, ids, cap) : -1;
  char* s = n >= 0 ? arc_at2_hindi_restore(m->hindi, ids, n < cap ? n : cap, (const char* const*)rst, nm) : NULL;
  arc_free(ids);
  if (have2) arc_at2_tag_out_free(&to2);
  arc_free(pc2);
  arc_free(pw2);
  arc_at2_words_free(w2, n2);
  for (int k = 0; k < nm; ++k) arc_free(rst[k]);
  return s;
}

static arc_result* run(arc_at2* m, const float* H, int T, const wtime* ws, int nw, const char* text, float t0, float t1,
                       const arc_options* o) {
  double tw0 = arc_time_ms();
  int want_names = o ? o->names || !o->trunk : 1;   /* NULL options: names when a list is set */
  int want_events = o ? o->events : 1;
  arc_at2_tags* tg = m->tags;
  const char** words = arc_malloc(sizeof(char*) * (size_t)(nw + 1));
  for (int i = 0; i < nw; ++i) words[i] = ws[i].text;
  int *pc = NULL, *pw = NULL, nwk = 0;
  int L = arc_at2_tags_pieces(tg, words, nw, &pc, &pw, &nwk);
  arc_at2_tag_out to;
  if (arc_at2_tags_run(tg, m->pool, H, T, T, pc, pw, L, 0, &to)) {
    arc_free(words), arc_free(pc), arc_free(pw);
    return NULL;
  }
  arc_at2_decoded d;
  arc_at2_tags_decode(tg, &to, &d);
  arc_result_build* R = arc_result_new(1);
  arc_arena* A = R->arena;
  arc_utt_build* u = &R->u[0];
  u->start = t0;
  u->end = t1;
  u->text = arc_strdup(text);
  u->n_words = nw;
  u->words = arc_malloc(sizeof(char*) * (size_t)(nw + 1));
  for (int i = 0; i < nw; ++i) u->words[i] = arc_strdup(ws[i].text);
  u->n_aw = nw;
  u->aw = arc_calloc(sizeof(arc_wordb) * (size_t)(nw + 1));
  for (int i = 0; i < nw; ++i)
    u->aw[i] = (arc_wordb){.w = arc_strdup(ws[i].text), .start = ws[i].start, .end = ws[i].end, .tag = -1};
  /* spans of the word heads -> tags (v2 label strings) and the words' tag (first head in SPAN_HEADS order wins) */
  int ns = 0;
  for (int i = 0; i < d.n_spans; ++i) {
    const arc_at2_head* hd = arc_at2_tags_head(tg, d.spans[i].head);
    if (hd->kind == ARC_AT2_WORD || hd->kind == ARC_AT2_WBIN) ns++;
  }
  u->spans = arc_calloc(sizeof(arc_span) * (size_t)(ns + 1));
  for (size_t k = 0; k < sizeof SPAN_HEADS / sizeof *SPAN_HEADS; ++k) {
    int h = arc_at2_tags_head_index(tg, SPAN_HEADS[k]);
    if (h < 0) continue;
    const arc_at2_head* hd = arc_at2_tags_head(tg, h);
    for (int i = 0; i < d.n_spans; ++i) {
      const arc_at2_span* s = &d.spans[i];
      if (s->head != h) continue;
      const char* nm = hd->kind == ARC_AT2_WBIN ? "claim" : hd->labels[s->label];
      u->spans[u->n_spans++] = (arc_span){.tag = -1, .a = s->w0, .b = s->w1, .name = nm};
      for (int w = s->w0; w < s->w1 && w < nw; ++w)
        if (!u->aw[w].tag_name) {
          u->aw[w].tag_name = nm;
          u->aw[w].tag_begin = w == s->w0;
        }
    }
  }
  /* utterance labels: intent (intent2), act (none = no label) */
  int hi = arc_at2_tags_head_index(tg, "intent2"), ha = arc_at2_tags_head_index(tg, "act");
  if (hi >= 0 && d.label[hi] >= 0) {
    u->intent = arc_at2_tags_head(tg, hi)->labels[d.label[hi]];
    u->intent_p = d.p[hi][d.label[hi]];
  }
  if (ha >= 0 && d.label[ha] >= 0 && strcmp(arc_at2_tags_head(tg, ha)->labels[d.label[ha]], "<none>")) {
    u->act = arc_at2_tags_head(tg, ha)->labels[d.label[ha]];
    u->act_p = d.p[ha][d.label[ha]];
  }
  /* every head, for arc_utt_heads */
  int nh = arc_at2_tags_n_heads(tg);
  arc_head* heads = arc_arena_alloc(A, sizeof(arc_head) * (size_t)(nh + 1));
  int k = 0;
  for (int h = 0; h < nh; ++h) {
    if (!d.p[h]) continue;
    const arc_at2_head* hd = arc_at2_tags_head(tg, h);
    arc_head* x = &heads[k++];
    x->head = arc_arena_strdup(A, hd->name);
    x->kind = arc_arena_strdup(A, hd->kind_name);
    x->n = hd->n;
    const char** lb = arc_arena_alloc(A, sizeof(char*) * (size_t)(hd->n + 1));
    for (int c = 0; c < hd->n; ++c) lb[c] = arc_arena_strdup(A, hd->labels[c]);
    x->labels = lb;
    x->rows = d.rows[h];
    float* p = arc_arena_alloc(A, sizeof(float) * (size_t)d.rows[h] * hd->n);
    memcpy(p, d.p[h], sizeof(float) * (size_t)d.rows[h] * hd->n);
    x->p = p;
    x->label = d.label[h] >= 0 ? lb[d.label[h]] : NULL;
    x->label_p = d.label[h] >= 0 ? d.p[h][d.label[h]] : -1.0f;
  }
  R->heads = arc_arena_alloc(A, sizeof(*R->heads) * 2);
  memset(R->heads, 0, sizeof(*R->heads) * 2);
  R->heads[0].n = k;
  R->heads[0].h = heads;
  if (m->keep_trunk && to.trunk) {
    size_t nr = (size_t)(1 + to.T + to.W) * to.D;
    float* tr = arc_arena_alloc(A, sizeof(float) * nr);
    memcpy(tr, to.trunk, sizeof(float) * nr);
    R->heads[0].trunk = tr;
    R->heads[0].T = to.T;
    R->heads[0].W = to.W;
    R->heads[0].D = to.D;
  }
  /* Hindi (arc_at2_set_hindi): the trunk's CLS / audio / word rows and the per-word pieces */
  if (m->hindi && to.trunk && (to.W > 0 || to.T > 0)) u->hindi = hindi_final(m, H, T, words, nw, &to, &d, pc, pw, L);
  /* frame events (not "<none>") */
  if (want_events)
    for (int i = 0; i < d.n_spans; ++i) {
      const arc_at2_span* s = &d.spans[i];
      const arc_at2_head* hd = arc_at2_tags_head(tg, s->head);
      if (hd->kind != ARC_AT2_FRAME || !strcmp(hd->labels[s->label], "<none>")) continue;
      arc_result_add_event(R, arc_arena_strdup(A, hd->labels[s->label]), t0 + s->w0 * 0.08f, t0 + s->w1 * 0.08f, s->p);
    }
  /* names: linkable entity spans (<= 8 words) against the list */
  int he = arc_at2_tags_head_index(tg, "ent");
  if (want_names && m->list && he >= 0 && to.W) {
    int S = 0;
    int(*sp)[2] = arc_malloc(sizeof(int[2]) * (size_t)(d.n_spans + 1));
    const char** heard = arc_malloc(sizeof(char*) * (size_t)(d.n_spans + 1));
    const arc_at2_span** src = arc_malloc(sizeof(void*) * (size_t)(d.n_spans + 1));
    for (int i = 0; i < d.n_spans; ++i) {
      const arc_at2_span* s = &d.spans[i];
      if (s->head != he || s->w1 - s->w0 > 8 || !type_kind(arc_at2_tags_head(tg, he)->labels[s->label])) continue;
      sp[S][0] = s->w0;
      sp[S][1] = s->w1;
      {
        size_t len = 1;
        for (int w = s->w0; w < s->w1; ++w) len += strlen(words[w]) + 1;
        char* h = arc_arena_alloc(A, len);
        char* q = h;
        for (int w = s->w0; w < s->w1; ++w) {
          if (w > s->w0) *q++ = ' ';
          size_t wl = strlen(words[w]);
          memcpy(q, words[w], wl);
          q += wl;
        }
        *q = 0;
        heard[S] = h;
      }
      src[S++] = s;
    }
    if (S) {
      arc_at2_link_res* res = arc_calloc(sizeof *res * (size_t)S);
      arc_at2_name_rec* rec = arc_calloc(sizeof *rec * (size_t)S);
      float tl, tn;
      arc_at2_linker_thresholds(m->linker, &tl, &tn);
      arc_at2_link_spans(m->linker, m->pool, m->list, to.trunk + (size_t)(1 + to.T) * to.D, to.W, (const int(*)[2])sp, S, heard, res);
      arc_at2_names_records(m->list, heard, res, S, tl, tn, 1, rec);
      arc_name* nm = arc_arena_alloc(A, sizeof(arc_name) * (size_t)S);
      for (int i = 0; i < S; ++i) {
        arc_name* x = &nm[i];
        const arc_at2_span* s = src[i];
        x->start = ws[s->w0].start;
        x->end = ws[s->w1 - 1].end;
        x->tag = arc_arena_strdup(A, arc_at2_tags_head(tg, he)->labels[s->label]);
        x->heard = heard[i];
        x->kb_index = rec[i].state == ARC_AT2_LINKED ? rec[i].entry : -1;
        x->entity = x->kb_index >= 0 ? arc_arena_strdup(A, arc_at2_list_name(m->list, x->kb_index)) : NULL;
        x->state = arc_at2_state_name(rec[i].state);
        x->p = rec[i].p;
        x->model_entity = res[i].n_cand ? arc_arena_strdup(A, arc_at2_list_name(m->list, res[i].cand[0])) : NULL;
        x->model_p = res[i].n_cand ? res[i].cand_p[0] : -1.0f;
        x->src = "model";
        x->via = strcmp(rec[i].via, "model") ? rec[i].via : NULL;
        x->snap_score = rec[i].snap_link_score;
        x->span_p = s->p;
        x->show = 1;
        x->n_words = s->w1 - s->w0;
        arc_word* aw = arc_arena_alloc(A, sizeof(arc_word) * (size_t)(x->n_words + 1));
        for (int w = 0; w < x->n_words; ++w) {
          aw[w].text = arc_arena_strdup(A, words[s->w0 + w]);
          aw[w].start = ws[s->w0 + w].start;
          aw[w].end = ws[s->w0 + w].end;
          aw[w].tag = x->tag;
          aw[w].tag_begin = w == 0;
          aw[w].conf = -1.0f;
        }
        x->words = aw;
        x->candidate_kb_index = -1;
        x->candidate_p = -1.0f;
      }
      R->names = nm;
      R->n_names = S;
      arc_free(res);
      arc_free(rec);
    }
    arc_free(sp);
    arc_free(heard);
    arc_free(src);
  }
  arc_at2_decoded_free(&d);
  arc_at2_tag_out_free(&to);
  arc_free(words);
  arc_free(pc);
  arc_free(pw);
  return arc_result_finish(R, t1 - t0, (float)(arc_time_ms() - tw0));
}

arc_result* arc_at2_tag_words(arc_at2* m, const float* H, int T, const arc_ext_word* w, int n, const arc_options* o) {
  if (!m) return NULL;
  wtime* ws = arc_malloc(sizeof(wtime) * (size_t)(n + 1));
  size_t len = 1;
  for (int i = 0; i < n; ++i) ws[i] = (wtime){w[i].text ? w[i].text : "", w[i].start, w[i].end}, len += strlen(ws[i].text) + 1;
  char* text = arc_malloc(len);
  text[0] = 0;
  for (int i = 0; i < n; ++i) {
    if (i) strcat(text, " ");
    strcat(text, ws[i].text);
  }
  float t1 = n ? w[n - 1].end : T * 0.08f;
  if (H && T * 0.08f > t1) t1 = T * 0.08f;
  arc_result* r = run(m, H, H ? T : 0, ws, n, text, 0.0f, t1 > 0 ? t1 : 0, o);
  arc_free(ws);
  arc_free(text);
  return r;
}

arc_result* arc_at2_tag_text(arc_at2* m, const char* text, const arc_options* o) {
  char** w = NULL;
  int n = arc_split_words(text ? text : "", &w);
  arc_ext_word* ew = arc_malloc(sizeof(arc_ext_word) * (size_t)(n + 1));
  for (int i = 0; i < n; ++i) ew[i] = (arc_ext_word){w[i], -1.0f, -1.0f};
  arc_result* r = arc_at2_tag_words(m, NULL, 0, ew, n, o);
  arc_free(ew);
  arc_free_words(w, n);
  return r;
}

arc_result* arc_at2_transcribe(arc_at2* m, const float* pcm, size_t n, const arc_options* o) {
  if (!m) return NULL;
#ifdef AT2_HAVE_ASR
  if (!m->asr && !m->asr_tried) {
    char p[1200], err[512] = "";
    snprintf(p, sizeof p, "%s/asr", m->dir);
    m->asr_tried = 1;
    m->asr = arc_at2_asr_create(p, m->lookahead[0] ? m->lookahead : NULL, m->threads, err, sizeof err);
    if (!m->asr) arc_seterr("%s", err);
  }
  if (!m->asr) return NULL;
  arc_at2_hyp* h = arc_at2_asr_run((arc_at2_asr*)m->asr, pcm, n);
  if (!h) return NULL;
  arc_ext_word* ew = arc_malloc(sizeof(arc_ext_word) * (size_t)(h->n_words + 1));
  for (int i = 0; i < h->n_words; ++i) ew[i] = (arc_ext_word){h->words[i].text, h->words[i].start, h->words[i].end};
  /* the tag layer sees the frames covering the clip (the offline length), not the tail padding */
  arc_result* r = arc_at2_tag_words(m, h->H, h->T_audio < h->T ? h->T_audio : h->T, ew, h->n_words, o);
  if (r) ((arc_result*)r)->audio_s = (float)n / 16000.0f;
  arc_free(ew);
  arc_at2_hyp_free(h);
  return r;
#else
  (void)pcm;
  (void)n;
  (void)o;
  arc_seterr("this libarc has no Arc Transcriber v2 ASR (build the at2-c ASR part with make ARC_ORT=...)");
  return NULL;
#endif
}

int arc_utt_heads(const arc_result* r, int i, const arc_head** heads) {
  const arc_utt_heads_b* hb = arc_result_heads(r);
  if (heads) *heads = NULL;
  if (!r || !hb || i < 0 || i >= r->n_utts) return 0;
  if (heads) *heads = hb[i].h;
  return hb[i].n;
}
