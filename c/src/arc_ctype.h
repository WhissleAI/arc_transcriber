/* ASCII-only character classes for byte-level text code. The <ctype.h> functions follow the process locale: under a UTF-8
 * locale on macOS / BSD (Python sets LC_CTYPE from the environment), isspace(0xA0) and isspace(0x85) are true and
 * tolower / toupper map Latin-1 bytes, which splits or corrupts UTF-8 words ("Déjà" -> "Déj\xC3" + split, Devanagari
 * "ठ" = E0 A4 A0 likewise). libarc reads UTF-8 byte strings, so every byte >= 0x80 must be "other".
 * Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE. */
#ifndef ARC_CTYPE_H
#define ARC_CTYPE_H

static inline int arc_isspace(int c) { return c == ' ' || c == '\t' || c == '\n' || c == '\v' || c == '\f' || c == '\r'; }
static inline int arc_isdigit(int c) { return c >= '0' && c <= '9'; }
static inline int arc_isupper(int c) { return c >= 'A' && c <= 'Z'; }
static inline int arc_islower(int c) { return c >= 'a' && c <= 'z'; }
static inline int arc_isalpha(int c) { return arc_isupper(c) || arc_islower(c); }
static inline int arc_isalnum(int c) { return arc_isalpha(c) || arc_isdigit(c); }
static inline int arc_isxdigit(int c) { return arc_isdigit(c) || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'); }
static inline int arc_ispunct(int c) { return c > 0x20 && c < 0x7f && !arc_isalnum(c); }
static inline int arc_tolower(int c) { return arc_isupper(c) ? c + ('a' - 'A') : c; }
static inline int arc_toupper(int c) { return arc_islower(c) ? c - ('a' - 'A') : c; }

#endif
