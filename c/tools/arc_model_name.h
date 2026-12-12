/* arc_model_name.h: resolve a model argument that may be a registry name (models/NAME.json, e.g. at2-v2-int8) to its
 * folder in the model cache, ${ARC_MODEL_HOME:-$HOME/.cache/arc}/NAME, which scripts/fetch_model.sh fills.
 *
 *   char dir[1024];
 *   if (arc_model_resolve(arg, argv[0], dir, sizeof dir)) return 1;   // prints why on stderr
 *
 * An argument with a '/' or naming an existing directory is used as it is. A bare name resolves to the cache; if the
 * cache has no complete copy (scripts/fetch_model.sh writes .complete last), it runs the fetcher when ARC_AUTO_FETCH=1
 * (the script is found at ARC_FETCH_SCRIPT, else ../../scripts or ../../../scripts from the binary), otherwise it prints
 * the command to run. Header-only, POSIX.
 * Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0 with the Whissle terms; see LICENSE. */
#ifndef ARC_MODEL_NAME_H
#define ARC_MODEL_NAME_H

#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

static int arc_model_is_name_(const char* s) {
  if (!s || !*s || *s == '.') return 0;
  for (const char* p = s; *p; ++p)
    if (!((*p >= 'a' && *p <= 'z') || (*p >= 'A' && *p <= 'Z') || (*p >= '0' && *p <= '9') || *p == '.' || *p == '_' || *p == '-'))
      return 0;
  return 1;
}

static int arc_model_exists_(const char* p, int want_dir) {
  struct stat st;
  if (stat(p, &st)) return 0;
  return want_dir ? S_ISDIR(st.st_mode) : S_ISREG(st.st_mode);
}

/* the fetcher next to this binary: ARC_FETCH_SCRIPT, else <bin>/../../scripts/fetch_model.sh (deploy/build/arc-serve)
 * or <bin>/../../../scripts/fetch_model.sh (c/build/nft2/arc-at2) */
static int arc_model_fetcher_(const char* argv0, char* out, size_t n) {
  const char* env = getenv("ARC_FETCH_SCRIPT");
  if (env && *env) { snprintf(out, n, "%s", env); return arc_model_exists_(out, 0) ? 0 : -1; }
  char exe[PATH_MAX];
  if (!argv0 || !strchr(argv0, '/') || !realpath(argv0, exe)) return -1;
  char* slash = strrchr(exe, '/');
  if (!slash) return -1;
  *slash = 0;
  const char* ups[] = {"/../../scripts/fetch_model.sh", "/../../../scripts/fetch_model.sh", NULL};
  for (int i = 0; ups[i]; ++i) {
    char cand[PATH_MAX + 64], real[PATH_MAX];
    snprintf(cand, sizeof cand, "%s%s", exe, ups[i]);
    if (arc_model_exists_(cand, 0)) return snprintf(out, n, "%s", realpath(cand, real) ? real : cand) < (int)n ? 0 : -1;
  }
  return -1;
}

static int arc_model_resolve(const char* arg, const char* argv0, char* out, size_t n) {
  if (!arg || strchr(arg, '/') || arc_model_exists_(arg, 1) || !arc_model_is_name_(arg)) {
    snprintf(out, n, "%s", arg ? arg : "");
    return 0;
  }
  const char* home = getenv("ARC_MODEL_HOME");
  char base[PATH_MAX], mark[PATH_MAX + 32];
  if (home && *home) snprintf(base, sizeof base, "%s", home);
  else if (getenv("HOME")) snprintf(base, sizeof base, "%s/.cache/arc", getenv("HOME"));
  else { fprintf(stderr, "model '%s': set ARC_MODEL_HOME or HOME\n", arg); return -1; }
  if (snprintf(out, n, "%s/%s", base, arg) >= (int)n) { fprintf(stderr, "model '%s': path too long\n", arg); return -1; }
  snprintf(mark, sizeof mark, "%s/.complete", out);
  if (arc_model_exists_(mark, 0)) return 0;

  char script[PATH_MAX];
  int have_script = arc_model_fetcher_(argv0, script, sizeof script) == 0;
  const char* af = getenv("ARC_AUTO_FETCH");
  if (!(af && !strcmp(af, "1")) || !have_script) {
    fprintf(stderr, "model '%s' is not in the cache (%s). Fetch it first:\n  %s %s\n%s", arg, out,
            have_script ? script : "scripts/fetch_model.sh", arg,
            have_script ? "or set ARC_AUTO_FETCH=1 to fetch on first use.\n" : "");
    return -1;
  }
  fprintf(stderr, "model '%s' is not in the cache; fetching it (ARC_AUTO_FETCH=1) with %s\n", arg, script);
  fflush(stderr);
  pid_t pid = fork();
  if (pid < 0) { perror("fork"); return -1; }
  if (pid == 0) {
    dup2(2, 1);   /* the fetcher prints the folder on stdout: keep the caller's stdout clean */
    execl("/bin/sh", "sh", script, arg, (char*)NULL);
    _exit(127);
  }
  int status = 0;
  while (waitpid(pid, &status, 0) < 0)
    if (errno != EINTR) { perror("waitpid"); return -1; }
  if (!WIFEXITED(status) || WEXITSTATUS(status) != 0 || !arc_model_exists_(mark, 0)) {
    fprintf(stderr, "model '%s': the fetch failed; run %s %s to see why\n", arg, script, arg);
    return -1;
  }
  return 0;
}

#endif
