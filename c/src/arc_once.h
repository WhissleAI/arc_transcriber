/* A table built by the first thread that needs it: fn runs once, and no caller goes on before it has finished.
 * Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE. */
#ifndef ARC_ONCE_H
#define ARC_ONCE_H
#include <stdatomic.h>

typedef struct {
  atomic_int state;   /* 0 not built, 1 being built, 2 ready */
} arc_once_flag;
void arc_once(arc_once_flag* f, void (*fn)(void));
#endif
