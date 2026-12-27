/* A model folder and a folder of symbolic links to it (the layout of a Hugging Face cache), with ONNX Runtime.
 *   test_at2_linkdir                    the place of encoder.weights is found in both (no weights needed)
 *   test_at2_linkdir MODEL_DIR WAV      and MODEL_DIR opens and transcribes the same way from both
 * libarc 1.8.3 and 1.8.4 crashed here on Debian: realpath() was not declared, so its pointer was cut to 32 bits. Ubuntu's compiler
 * hides that unless -U_FORTIFY_SOURCE is given.
 * Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE. */
#include "../src/arc_nft2_ort.c"   /* real_weights() is static; first, for its feature macro */

#include <dirent.h>

#include "arc.h"
#include "wav.h"

static int fails;
#define CHECK(c, ...) \
  do { if (!(c)) { ++fails; printf("FAIL " __VA_ARGS__); printf("\n"); } } while (0)

static void touch(const char* p) {
  FILE* f = fopen(p, "w");
  CHECK(f, "cannot write %s", p);
  if (f) fputs("x", f), fclose(f);
}

/* to/x -> from/x for every file, folders made anew */
static void link_tree(const char* from, const char* to) {
  CHECK(!mkdir(to, 0700), "mkdir %s", to);
  DIR* d = opendir(from);
  CHECK(d, "opendir %s", from);
  for (struct dirent* e; d && (e = readdir(d));) {
    if (e->d_name[0] == '.') continue;
    char a[2400], b[2400];
    struct stat st;
    snprintf(a, sizeof a, "%s/%s", from, e->d_name);
    snprintf(b, sizeof b, "%s/%s", to, e->d_name);
    if (!stat(a, &st) && S_ISDIR(st.st_mode)) link_tree(a, b);
    else CHECK(!symlink(a, b), "symlink %s", b);
  }
  if (d) closedir(d);
}

static void remove_tree(const char* p) {
  DIR* d = opendir(p);
  for (struct dirent* e; d && (e = readdir(d));) {
    if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
    char a[2400];
    struct stat st;
    snprintf(a, sizeof a, "%s/%s", p, e->d_name);
    if (!lstat(a, &st) && S_ISDIR(st.st_mode)) remove_tree(a);
    else unlink(a);
  }
  if (d) closedir(d);
  rmdir(p);
}

static char* say(const char* dir, const float* x, int n) {
  char err[1024] = "";
  arc_at2_config c;
  arc_at2_config_default(&c);
  c.threads = 2;
  arc_at2* m = arc_at2_open(dir, &c, err, sizeof err);
  CHECK(m, "open %s: %s", dir, err);
  if (!m) return NULL;
  arc_result* r = arc_at2_transcribe(m, x, n, NULL);
  CHECK(r && r->n_utts > 0, "no words from %s", dir);
  char* t = r && r->n_utts > 0 ? strdup(r->utts[0].text) : NULL;
  arc_result_free(r);
  arc_at2_destroy(m);
  return t;
}

int main(int argc, char** argv) {
  const char* base = getenv("TMPDIR");
  char top[600], real[800], plain[800], links[800], whole[800], a[1000], b[1000], folder[4200], name[4200], want[4200];
  snprintf(top, sizeof top, "%s/arc_linkdir_%ld", base && *base && strlen(base) < 400 ? base : "/tmp", (long)getpid());
  if (mkdir(top, 0700)) return printf("FAIL mkdir %s\n", top), 1;
  snprintf(real, sizeof real, "%s/blobs", top);
  snprintf(plain, sizeof plain, "%s/plain", top);
  snprintf(links, sizeof links, "%s/links", top);
  snprintf(whole, sizeof whole, "%s/whole", top);
  CHECK(!mkdir(real, 0700) && !mkdir(plain, 0700) && !mkdir(links, 0700), "mkdir");
  snprintf(a, sizeof a, "%s/encoder.weights", plain);
  touch(a);
  CHECK(real_weights(plain, folder, name, sizeof folder) == 0, "a plain folder counts as linked");
  CHECK(!symlink(plain, whole), "symlink");
  CHECK(real_weights(whole, folder, name, sizeof folder) == 0, "a link to a whole folder counts as linked weights");
  snprintf(a, sizeof a, "%s/0123abc", real);
  touch(a);
  snprintf(b, sizeof b, "%s/encoder.weights", links);
  CHECK(!symlink(a, b), "symlink");
  CHECK(real_weights(links, folder, name, sizeof folder) == 1, "linked weights are not seen");
  char* rp = realpath(real, NULL);
  snprintf(want, sizeof want, "%s", rp ? rp : "?");
  free(rp);
  CHECK(!strcmp(folder, want) && !strcmp(name, "0123abc"), "wrong place: %s / %s", folder, name);
  CHECK(real_weights("/no/such/folder", folder, name, sizeof folder) == 0, "a missing folder");

  if (argc > 2) {
    char* model = realpath(argv[1], NULL);
    size_t n = 0;
    int rate = 0;
    float* x = wav_read(argv[2], &n, &rate);
    CHECK(model && x && rate == 16000, "cannot read %s or %s", argv[1], argv[2]);
    if (model && x) {
      snprintf(b, sizeof b, "%s/model", top);
      link_tree(model, b);
      char *t1 = say(model, x, (int)n), *t2 = say(b, x, (int)n);
      CHECK(t1 && t2 && *t1 && !strcmp(t1, t2), "plain and linked folder differ");
      printf("test_at2_linkdir: %s opened from both folders: %.60s...\n", argv[1], t1 ? t1 : "");
      free(t1);
      free(t2);
    }
    free(model);
    free(x);
  }
  remove_tree(top);
  printf("test_at2_linkdir: %s\n", fails ? "FAIL" : "PASS");
  return fails != 0;
}
