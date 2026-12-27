/* arc_at2_open / arc_at2_config, errors and versions (arc.h "Load config", "Errors"):
 *
 *   build/test_at2_config [V2_DIR [file.wav]]
 *
 * Without arguments: the checks that need no weights (defaults, argument errors, error codes, MANIFEST.json version
 * check against a manifest written to a temporary folder, blobs). With V2_DIR (an Arc Transcriber v2 folder, tags/
 * at least): head selection (skipped heads are not computed), components, in-memory and blob loading give the same
 * results as the folder, and, when libarc has ONNX Runtime and V2_DIR has asr/ (and file.wav is given), ASR-only
 * transcription, the one-stream rule and the Hindi precision pick.
 * Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE. */
#define _DARWIN_C_SOURCE 1   /* mkdtemp */
#define _XOPEN_SOURCE 700
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "arc.h"
#include "arc_at2_tags.h"
#include "arc_base.h"
#include "arc_nft2.h"
#include "wav.h"

static int n_ok, n_bad;
#define CHECK(cond, ...)                         \
  do {                                           \
    if (cond) n_ok++;                            \
    else {                                       \
      n_bad++;                                   \
      printf("FAIL %s:%d: ", __FILE__, __LINE__); \
      printf(__VA_ARGS__);                       \
      printf("\n");                              \
    }                                            \
  } while (0)

static int write_file(const char* path, const char* text) {
  FILE* f = fopen(path, "wb");
  if (!f) return -1;
  fputs(text, f);
  fclose(f);
  return 0;
}

static void no_weights(void) {
  arc_at2_config c;
  arc_at2_config_default(&c);
  CHECK(c.components == ARC_AT2_COMPONENTS_DEFAULT && c.threads == 4 && c.precision == ARC_AT2_PRECISION_AUTO &&
            c.load == ARC_AT2_LOAD_MMAP && c.hindi_num_placeholders == -1 && !c.heads && !c.blobs,
        "config defaults");
  CHECK(arc_version_compare("1.6.0", "1.6.0") == 0 && arc_version_compare("1.5.9", "1.6.0") < 0 &&
            arc_version_compare("1.10.0", "1.9.3") > 0 && arc_version_compare("2.0", "1.99.99") > 0 &&
            arc_version_compare("1.6.0-rc1", "1.6.0") == 0 && arc_version_compare(ARC_VERSION, arc_version()) == 0,
        "version compare");
  char err[1024];
  CHECK(!arc_at2_open(NULL, NULL, err, sizeof err) && arc_last_error_code() == ARC_E_ARG && err[0], "no folder: %s", err);
  CHECK(!strcmp(err, arc_last_error()), "err buffer = arc_last_error");
  CHECK(!arc_at2_open("/nonexistent/arc-v2", NULL, err, sizeof err) && arc_last_error_code() == ARC_E_MODEL &&
            strstr(err, "/nonexistent/arc-v2"),
        "missing folder: %d %s", arc_last_error_code(), err);
  c.components = ARC_AT2_LINKER;
  CHECK(!arc_at2_open("/nonexistent", &c, err, sizeof err) && arc_last_error_code() == ARC_E_ARG && strstr(err, "ARC_AT2_TAGS"),
        "linker without tags: %s", err);
  c.components = 64;
  CHECK(!arc_at2_open("/nonexistent", &c, err, sizeof err) && arc_last_error_code() == ARC_E_ARG, "unknown component bits");
  arc_at2_config_default(&c);
  c.precision = 9;
  CHECK(!arc_at2_open("/nonexistent", &c, err, sizeof err) && arc_last_error_code() == ARC_E_ARG, "bad precision");
  arc_at2_config_default(&c);
  c.components = ARC_AT2_ASR;
  c.n_blobs = 1;
  arc_at2_blob b0 = {"MANIFEST.json", "{}", 2};
  c.blobs = &b0;
  CHECK(!arc_at2_open(NULL, &c, err, sizeof err) && arc_last_error_code() == ARC_E_UNSUPPORTED, "ASR from blobs: %s", err);

  /* MANIFEST.json version check, in a temporary folder */
  char tmp[] = "/tmp/arc_at2_cfg_XXXXXX";
  if (!mkdtemp(tmp)) {
    CHECK(0, "mkdtemp");
    return;
  }
  char p[1200];
  snprintf(p, sizeof p, "%s/MANIFEST.json", tmp);
  write_file(p, "{\"name\": \"test-bundle\", \"model_version\": \"9.0.0\", \"min_libarc\": \"99.0.0\"}");
  CHECK(!arc_at2_open(tmp, NULL, err, sizeof err) && arc_last_error_code() == ARC_E_VERSION && strstr(err, "99.0.0") &&
            strstr(err, ARC_VERSION) && strstr(err, "test-bundle"),
        "too new a bundle: %d %s", arc_last_error_code(), err);
  write_file(p, "{\"min_libarc\": \"one point six\"}");
  CHECK(!arc_at2_open(tmp, NULL, err, sizeof err) && arc_last_error_code() == ARC_E_MODEL, "bad min_libarc: %s", err);
  write_file(p, "{\"model_version\": \"2.0.0\", \"min_libarc\": \"1.0.0\"}");
  CHECK(!arc_at2_open(tmp, NULL, err, sizeof err) && arc_last_error_code() == ARC_E_MODEL && strstr(err, "tags"),
        "old enough, but no tags/: %s", err);
  c.components = ARC_AT2_ASR;
  c.n_blobs = 0;
  c.blobs = NULL;
  int have_ort = strcmp(arc_nft2_backend(), "none") != 0;
  CHECK(!arc_at2_open(tmp, &c, err, sizeof err) && arc_last_error_code() == (have_ort ? ARC_E_MODEL : ARC_E_UNSUPPORTED),
        "ASR only, no asr/ (%s): %d %s", arc_nft2_backend(), arc_last_error_code(), err);
  /* 1step Arc Mini: asr/config.json says "arc-at2-asr-moonshine": the ASR is libarc's own C (no ONNX Runtime), so a
   * folder without its weights is a model error with any build, never "built without ONNX Runtime" */
  char ad[1200], ac[1300];
  snprintf(ad, sizeof ad, "%s/asr", tmp);
  mkdir(ad, 0700);
  snprintf(ac, sizeof ac, "%s/config.json", ad);
  write_file(ac, "{\"format\": \"arc-at2-asr-moonshine\", \"encoder\": {\"subfolder\": \"moonshine\"}}");
  CHECK(!arc_at2_open(tmp, &c, err, sizeof err) && arc_last_error_code() == ARC_E_MODEL && strstr(err, "/asr"),
        "Moonshine ASR, no weights: %d %s", arc_last_error_code(), err);
  unlink(ac);
  rmdir(ad);
  unlink(p);
  /* frontend.npz as numpy >= 2 writes it (zip64 local header: sizes 0xffffffff, the real ones in extra field 0x0001) */
  {
    static const float want[3] = {1.5f, -2.0f, 0.25f};
    char hdr[128];
    int hl = snprintf(hdr, sizeof hdr, "{'descr': '<f4', 'fortran_order': False, 'shape': (3,), }");
    while ((10 + hl + 1) % 64) hdr[hl++] = ' ';
    hdr[hl++] = '\n';
    size_t dn = 10 + (size_t)hl + sizeof want;
    unsigned char z[512];
    size_t k = 0;
    const char* nm = "w.npy";
    unsigned char lh[30] = {0x50, 0x4b, 3, 4, 45, 0, 0, 0, 0, 0};
    memset(lh + 14, 0, 4);
    memset(lh + 18, 0xff, 8);
    lh[26] = (unsigned char)strlen(nm);
    lh[28] = 20;
    memcpy(z + k, lh, 30);
    k += 30;
    memcpy(z + k, nm, strlen(nm));
    k += strlen(nm);
    unsigned char ex[20] = {1, 0, 16, 0};
    for (int i = 0; i < 8; ++i) ex[4 + i] = ex[12 + i] = (unsigned char)(dn >> (8 * i));
    memcpy(z + k, ex, 20);
    k += 20;
    unsigned char np[10] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0, (unsigned char)hl, 0};
    memcpy(z + k, np, 10);
    k += 10;
    memcpy(z + k, hdr, (size_t)hl);
    k += (size_t)hl;
    memcpy(z + k, want, sizeof want);
    k += sizeof want;
    snprintf(p, sizeof p, "%s/z64.npz", tmp);
    FILE* f = fopen(p, "wb");
    if (f) {
      fwrite(z, 1, k, f);
      fclose(f);
    }
    float got[4] = {0};
    int n = arc_npz_f32(p, "w.npy", got, 4);
    CHECK(n == 3 && !memcmp(got, want, sizeof want), "zip64 npz member: %d (%g %g %g)", n, got[0], got[1], got[2]);
    unlink(p);
  }
  rmdir(tmp);
  /* the same check from a blob, no folder */
  arc_at2_blob mb = {"MANIFEST.json", "{\"min_libarc\": \"99.1\"}", strlen("{\"min_libarc\": \"99.1\"}")};
  arc_at2_config_default(&c);
  c.blobs = &mb;
  c.n_blobs = 1;
  CHECK(!arc_at2_open(NULL, &c, err, sizeof err) && arc_last_error_code() == ARC_E_VERSION, "version from a blob: %s", err);

  /* errors are cleared by the next v2 call, and NULL handles are argument errors */
  CHECK(arc_at2_set_names(NULL, NULL, 0) == -1 && arc_last_error_code() == ARC_E_ARG, "set_names(NULL)");
  CHECK(!arc_at2_tag_text(NULL, "x", NULL) && arc_last_error_code() == ARC_E_ARG, "tag_text(NULL)");
  CHECK(arc_at2_stream_push(NULL, NULL, 0) == -1 && arc_last_error_code() == ARC_E_ARG, "push(NULL)");
  CHECK(arc_at2_n_heads(NULL) == 0, "n_heads(NULL)");
  CHECK(!strcmp(arc_error_name(ARC_E_VERSION), "model / library version mismatch"), "error names");
}

/* the result's tags and names as one string, to compare loads */
static void summary(const arc_result* r, char* out, size_t n) {
  out[0] = 0;
  if (!r) return;
  const arc_utt* u = &r->utts[0];
  size_t l = 0;
  l += snprintf(out + l, n - l, "%s|%s|", u->intent.label ? u->intent.label : "-", u->act.label ? u->act.label : "-");
  for (int i = 0; i < u->n_tags && l < n; ++i)
    l += snprintf(out + l, n - l, "%s[%d,%d)", u->tags[i].tag, u->tags[i].word_begin, u->tags[i].word_end);
  for (int i = 0; i < r->n_names && l < n; ++i)
    l += snprintf(out + l, n - l, ";%s=%s:%s", r->names[i].heard, r->names[i].state, r->names[i].entity ? r->names[i].entity : "-");
}

static void* slurp(const char* path, size_t* n) {
  char* d = NULL;
  if (arc_read_file(path, &d, n)) return NULL;
  return d;
}

static const char* TEXT = "remind me to call Jabari Smith at five thirty pm about the Lakers game";

static void with_weights(const char* dir, const char* wav) {
  char err[1024], a[4096], b[4096];
  arc_name_entry kb[] = {{"Jabari Smith", "person", NULL, NULL, 0}, {"Los Angeles Lakers", "team", NULL, NULL, 0}};
  arc_at2* m = arc_at2_open(dir, NULL, err, sizeof err);
  CHECK(m != NULL, "open %s: %s", dir, err);
  if (!m) return;
  arc_at2_info info;
  char lp[1200];
  snprintf(lp, sizeof lp, "%s/tags/linker.safetensors", dir);
  int has_linker = access(lp, R_OK) == 0;   /* 1step Arc Mini ships none */
  CHECK(!arc_at2_model_info(m, &info) &&
            (info.components & (ARC_AT2_TAGS | ARC_AT2_LINKER)) == (has_linker ? ARC_AT2_TAGS | ARC_AT2_LINKER : ARC_AT2_TAGS) &&
            info.n_heads > 0 && info.n_heads_on == info.n_heads && !strcmp(info.libarc_version, ARC_VERSION) && info.model_version[0],
        "model_info");
  printf("model %s version %s (min libarc %s), %d heads, backend %s\n", info.name[0] ? info.name : "-", info.model_version,
         info.min_libarc[0] ? info.min_libarc : "-", info.n_heads, info.backend);
  arc_at2_set_names(m, kb, 2);
  arc_result* full = arc_at2_tag_text(m, TEXT, NULL);
  CHECK(full && full->utts[0].n_tags > 0, "tag_text: %s", arc_last_error());
  summary(full, a, sizeof a);
  const arc_head* hd;
  int nh_full = arc_utt_heads(full, 0, &hd);
  /* text has no audio frames: the frame heads have no rows, every other head is reported */
  CHECK(nh_full > 2 && nh_full <= info.n_heads, "heads reported (%d of %d)", nh_full, info.n_heads);

  /* heads: only ent + intent2 reported; ent spans and the intent unchanged; the rest not computed */
  arc_at2_config c;
  arc_at2_config_default(&c);
  const char* heads[] = {"ent", "intent2"};
  c.heads = heads;
  c.n_heads = 2;
  arc_at2* s = arc_at2_open(dir, &c, err, sizeof err);
  CHECK(s != NULL, "open with heads: %s", err);
  if (s) {
    arc_at2_set_names(s, kb, 2);
    arc_result* r = arc_at2_tag_text(s, TEXT, NULL);
    const arc_head* h2;
    int nh = arc_utt_heads(r, 0, &h2);
    CHECK(nh == 2 && !strcmp(h2[0].head, "ent") && !strcmp(h2[1].head, "intent2"), "2 heads reported, got %d", nh);
    const arc_utt* fu = &full->utts[0];
    const arc_utt* su = &r->utts[0];
    int n_ent = 0;   /* the full run lists the ent spans first; a model may find none in this text, so the scores are compared too */
    while (n_ent < fu->n_tags && !strncmp(fu->tags[n_ent].tag, "entity.", 7)) ++n_ent;
    int ok = su->n_tags == n_ent;
    for (int k = 0; k < nh_full; ++k)
      if (!strcmp(hd[k].head, "ent"))
        ok = ok && hd[k].rows == h2[0].rows && hd[k].n == h2[0].n && !memcmp(hd[k].p, h2[0].p, sizeof(float) * (size_t)hd[k].rows * hd[k].n);
    for (int i = 0; ok && i < su->n_tags; ++i)
      ok = !strcmp(su->tags[i].tag, fu->tags[i].tag) && su->tags[i].word_begin == fu->tags[i].word_begin &&
           su->tags[i].word_end == fu->tags[i].word_end;
    CHECK(ok, "ent spans equal to the all-heads run");
    CHECK(su->intent.label && fu->intent.label && !strcmp(su->intent.label, fu->intent.label) && su->intent.p == fu->intent.p,
          "intent unchanged");
    CHECK(!su->act.label, "act not reported (head off)");
    CHECK(r->n_names == full->n_names, "names still linked (ent computed for the linker)");
    int computed = 0, enabled = 0;
    for (int i = 0; i < arc_at2_n_heads(s); ++i) {
      arc_at2_head_info d;
      arc_at2_head_desc(s, i, &d);
      computed += d.computed;
      enabled += d.enabled;
    }
    CHECK(enabled == 2 && computed == 2, "enabled %d computed %d", enabled, computed);
    arc_result_free(r);
    arc_at2_destroy(s);
  }
  /* skipped heads skip compute: the tag layer gives them no logits */
  {
    char p[1200];
    snprintf(p, sizeof p, "%s/tags", dir);
    arc_at2_tags* t = arc_at2_tags_load(p);
    int nh = arc_at2_tags_n_heads(t);
    unsigned char* on = calloc((size_t)nh, 1);
    int he = arc_at2_tags_head_index(t, "ent");
    on[he] = 1;
    arc_at2_tags_enable(t, on);
    const char* w[] = {"call", "Jabari", "Smith"};
    int *pc, *pw, nk;
    int L = arc_at2_tags_pieces(t, w, 3, &pc, &pw, &nk);
    arc_pool* pool = arc_pool_create(2);
    arc_at2_tag_out o;
    int rc = arc_at2_tags_run(t, pool, NULL, 0, 0, pc, pw, L, 0, &o);
    int others = 0;
    for (int h = 0; h < nh; ++h)
      if (h != he && (o.logits[h] || o.rows[h])) others++;
    CHECK(!rc && o.logits[he] && o.rows[he] == 3 && others == 0, "only ent projected (%d others)", others);
    arc_at2_tag_out_free(&o);
    arc_pool_destroy(pool);
    arc_free(pc), arc_free(pw), free(on);
    arc_at2_tags_free(t);
  }
  /* unknown head */
  const char* bad[] = {"ent", "no_such_head"};
  c.heads = bad;
  CHECK(!arc_at2_open(dir, &c, err, sizeof err) && arc_last_error_code() == ARC_E_ARG && strstr(err, "no_such_head") &&
            strstr(err, "intent2"),
        "unknown head: %s", err);
  /* tags without the linker */
  arc_at2_config_default(&c);
  c.components = ARC_AT2_TAGS;
  s = arc_at2_open(dir, &c, err, sizeof err);
  CHECK(s && arc_at2_set_names(s, kb, 2) == -1 && arc_last_error_code() == ARC_E_STATE, "set_names without linker");
  arc_result* r = s ? arc_at2_tag_text(s, TEXT, NULL) : NULL;
  CHECK(r && r->n_names == 0 && r->utts[0].n_tags == full->utts[0].n_tags, "tags without linker");
  CHECK(s && !arc_at2_transcribe(s, NULL, 0, NULL) && arc_last_error_code() == ARC_E_STATE, "transcribe without ASR component");
  arc_result_free(r);
  arc_at2_destroy(s);
  /* in-memory load */
  arc_at2_config_default(&c);
  c.load = ARC_AT2_LOAD_READ;
  s = arc_at2_open(dir, &c, err, sizeof err);
  CHECK(s != NULL, "open READ: %s", err);
  if (s) {
    arc_at2_set_names(s, kb, 2);
    r = arc_at2_tag_text(s, TEXT, NULL);
    summary(r, b, sizeof b);
    CHECK(!strcmp(a, b), "READ load = mmap load\n  %s\n  %s", a, b);
    arc_result_free(r);
    arc_at2_destroy(s);
  }
  /* blobs, no folder */
  {
    /* calibration.json too when the folder has one (the folder load uses it) */
    const char* files[] = {"tags/tags.json", "tags/tags.safetensors", "tags/tokenizer.model", "tags/linker.safetensors", "calibration.json"};
    arc_at2_blob bl[5];
    int okb = 1, nb = 0;
    for (int i = 0; i < 5; ++i) {
      char p[1200];
      snprintf(p, sizeof p, "%s/%s", dir, files[i]);
      void* d = (i == 3 && !has_linker) ? NULL : slurp(p, &bl[nb].size);
      if (i < 3) okb &= d != NULL;
      if (d) {
        bl[nb].path = files[i];
        bl[nb].data = d;
        nb++;
      }
    }
    arc_at2_config_default(&c);
    c.blobs = bl;
    c.n_blobs = nb;
    s = okb ? arc_at2_open(NULL, &c, err, sizeof err) : NULL;
    CHECK(s != NULL, "open from blobs: %s", err);
    if (s) {
      arc_at2_info bi;
      arc_at2_model_info(s, &bi);
      CHECK(bi.dir == NULL, "blob model has no dir");
      arc_at2_set_names(s, kb, 2);
      r = arc_at2_tag_text(s, TEXT, NULL);
      summary(r, b, sizeof b);
      CHECK(!strcmp(a, b), "blob load = folder load\n  %s\n  %s", a, b);
      CHECK(!arc_at2_transcribe(s, NULL, 0, NULL), "no ASR from blobs");
      arc_result_free(r);
      arc_at2_destroy(s);
    }
    for (int i = 0; i < nb; ++i) arc_free((void*)bl[i].data);
  }
  printf("tags: %s\n", a);
  arc_result_free(full);
  arc_at2_destroy(m);

  /* audio: ONNX Runtime and asr/ */
  char p[1200];
  snprintf(p, sizeof p, "%s/asr/config.json", dir);
  struct stat st;
  int have_asr = !stat(p, &st);
  if (!strcmp(arc_nft2_backend(), "none") || !have_asr || !wav) {
    printf("(audio checks skipped: %s)\n", !have_asr ? "no asr/" : !wav ? "no wav given" : "no ONNX Runtime");
    return;
  }
  size_t n = 0;
  int rate = 0;
  float* pcm = wav_read(wav, &n, &rate);
  CHECK(pcm && rate == 16000, "read %s", wav);
  if (!pcm) return;
  if (n > 16000 * 8) n = 16000 * 8;   /* 8 s is plenty */
  arc_at2_config_default(&c);
  c.components = ARC_AT2_ASR;
  s = arc_at2_open(dir, &c, err, sizeof err);
  CHECK(s != NULL, "open ASR only: %s", err);
  if (s) {
    arc_at2_info ai;
    arc_at2_model_info(s, &ai);
    CHECK(ai.components == ARC_AT2_ASR && ai.n_heads == 0, "ASR-only info");
    r = arc_at2_transcribe(s, pcm, n, NULL);
    CHECK(r && r->utts[0].n_words > 0 && r->utts[0].n_tags == 0 && arc_utt_heads(r, 0, NULL) == 0, "ASR-only transcript");
    if (r) printf("asr only: \"%s\" (%d words)\n", r->utts[0].text, r->utts[0].n_words);
    CHECK(!arc_at2_tag_text(s, "hello", NULL) && arc_last_error_code() == ARC_E_STATE, "tag_text without tags");
    arc_result_free(r);
    /* one stream per handle */
    arc_at2_stream_config sc;
    memset(&sc, 0, sizeof sc);
    arc_at2_stream* st1 = arc_at2_stream_open(s, &sc);
    CHECK(st1 != NULL, "stream open: %s", arc_last_error());
    CHECK(!arc_at2_stream_open(s, &sc) && arc_last_error_code() == ARC_E_STATE, "second stream refused");
    CHECK(!arc_at2_transcribe(s, pcm, n, NULL) && arc_last_error_code() == ARC_E_STATE, "transcribe while streaming refused");
    CHECK(arc_at2_set_lookahead(s, "70,1") == -1 && arc_last_error_code() == ARC_E_STATE, "lookahead change while streaming refused");
    if (st1) {
      CHECK(!arc_at2_stream_push(st1, pcm, 16000) && !arc_at2_stream_finish(st1), "push / finish");
      CHECK(arc_at2_stream_finish(st1) == -1 && arc_last_error_code() == ARC_E_STATE, "finish twice");
      arc_at2_stream_close(st1);
    }
    arc_at2_stream* st2 = arc_at2_stream_open(s, &sc);
    CHECK(st2 != NULL, "stream reopens after close");
    arc_at2_stream_close(st2);
    arc_at2_destroy(s);
  }
  /* Hindi precision pick: an int8-only folder loads the int8 step graph whatever the precision */
  snprintf(p, sizeof p, "%s/hindi/hindi_config.json", dir);
  if (!stat(p, &st)) {
    arc_at2_config_default(&c);
    c.components = ARC_AT2_TAGS | ARC_AT2_HINDI;
    c.precision = ARC_AT2_PRECISION_FP32;
    s = arc_at2_open(dir, &c, err, sizeof err);
    CHECK(s != NULL, "open with Hindi: %s", err);
    if (s) {
      arc_at2_info hi;
      arc_at2_model_info(s, &hi);
      char q[1200];
      snprintf(q, sizeof q, "%s/hindi/hindi_step.onnx", dir);
      int f32 = !stat(q, &st);
      CHECK(hi.hindi_int8 == (f32 ? 0 : 1), "hindi_int8 %d (float file present: %d)", hi.hindi_int8, f32);
      r = arc_at2_tag_text(s, "I will call you at five", NULL);
      CHECK(r && arc_utt_hindi(r, 0), "Hindi line");
      if (r && arc_utt_hindi(r, 0)) printf("hindi: %s\n", arc_utt_hindi(r, 0));
      arc_result_free(r);
      arc_at2_destroy(s);
    }
  }
  free(pcm);
}

int main(int argc, char** argv) {
  no_weights();
  if (argc > 1) with_weights(argv[1], argc > 2 ? argv[2] : NULL);
  printf("test_at2_config: %d ok, %d failed\n%s\n", n_ok, n_bad, n_bad ? "FAIL" : "PASS");
  return n_bad ? 1 : 0;
}
