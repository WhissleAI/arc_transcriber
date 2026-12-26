/* The numbers of an English sentence for the Hindi line (arc_at2_hnum.h): what becomes a marker and the text that comes back,
 * and the check of the Hindi's numbers. No model needed: build/test_at2_numbers
 * Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE. */
#include <stdio.h>
#include <string.h>

#include "arc_at2_hnum.h"
#include "arc_base.h"
#include "arc_text.h"

static int bad, done;
static void spans(const char* en, int all, const char* want) {   /* want: "marked words|number|number" */
  char** w;
  int n = arc_split_words(en, &w), no;
  arc_at2_numspan sp[64];
  int k = arc_at2_number_spans((const char* const*)w, n, NULL, 0, all, sp, 64);
  char got[2048] = "";
  char** o = arc_at2_number_mark((const char* const*)w, n, sp, k > 4 ? 4 : k, &no);
  for (int i = 0; i < no; ++i) strcat(strcat(got, i ? " " : ""), o[i]);
  for (int i = 0; i < k; ++i) strcat(strcat(got, "|"), sp[i].text), arc_free(sp[i].text);
  arc_at2_words_free(o, no);
  arc_free_words(w, n);
  done++;
  if (strcmp(got, want)) bad++, printf("FAILED %s\n  want %s\n  got  %s\n", en, want, got);
}
static void check(const char* en, int all, const char* hi, int want) {
  char** w;
  int n = arc_split_words(en, &w);
  arc_at2_numspan sp[64];
  int k = arc_at2_number_spans((const char* const*)w, n, NULL, 0, all, sp, 64), r = arc_at2_number_check(hi, (const char* const*)w, n, sp, k);
  for (int i = 0; i < k; ++i) arc_free(sp[i].text);
  arc_free_words(w, n);
  done++;
  if (r != want) bad++, printf("FAILED check %d (want %d): %s | %s\n", r, want, en, hi);
}
static void open_(const char* en, int want) {
  char** w;
  int n = arc_split_words(en, &w), r = arc_at2_number_open((const char* const*)w, n);
  arc_free_words(w, n);
  done++;
  if (r != want) bad++, printf("FAILED open %d: %s\n", r, en);
}

/* ---- made-up numbers said in every mix of groups, and what their digits are */
static unsigned long long seed = 20261226;
static int rnd(int n) { return (int)((seed = seed * 6364136223846793005ULL + 1442695040888963407ULL) >> 33) % n; }
static const char* const U[] = {"zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen",
                                "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"};
static const char* const T10[] = {"twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"};
static const char* const FRAME[] = {"my card number is %s", "the last digits are %s.", "you can call %s, thanks", "ticket %s is still open", "%s is the code", "I wrote down %s, and then we left", "it is %s"};
enum { K_TENS1, K_TENS, K_TEEN, K_ONE, K_OH, K_ZERO, K_HUND, K_HUND_AND, K_TWICE, K_N };
static void group(int kind, char* say, char* dig) {
  int a = 1 + rnd(9), b = rnd(8), c = rnd(10), v = 0;
  switch (kind) {
    case K_TENS1: sprintf(say, rnd(4) ? "%s %s" : "%s-%s", T10[b], U[a]), v = 10 * (b + 2) + a; break;
    case K_TENS: strcpy(say, T10[b]), v = 10 * (b + 2); break;
    case K_TEEN: strcpy(say, U[10 + c]), v = 10 + c; break;
    case K_ONE: strcpy(say, U[a]), v = a; break;
    case K_OH: strcpy(say, "oh"); break;
    case K_ZERO: strcpy(say, "zero"); break;
    case K_HUND: sprintf(say, "%s hundred", U[a]), v = 100 * a; break;
    case K_HUND_AND: sprintf(say, "%s hundred %s%s %s", U[a], rnd(2) ? "and " : "", T10[b], U[1 + c % 9]), v = 100 * a + 10 * (b + 2) + 1 + c % 9; break;
    default: {
      int tr = rnd(2), d = rnd(11);
      sprintf(say, "%s %s", tr ? "triple" : "double", d == 10 ? "oh" : U[d]);
      sprintf(dig, tr ? "%d%d%d" : "%d%d", d % 10, d % 10, d % 10);
      return;
    }
  }
  sprintf(dig, "%d", v);
}
static void mixes(int count) {
  int right = 0, held = 0, wrong = 0;
  for (int q = 0; q < count; ++q) {
    char num[512] = "", dig[64] = "", en[700], got[256] = "", hi[64] = "x";
    int ng = 2 + rnd(7), prev = -1, commas = rnd(3), pause = 1;
    for (int k = 0; k < ng; ++k) {
      int kind = rnd(K_N);
      /* only what has one reading: "eighty" + "five" is 85, "eight hundred" + "five" is 805, "double" opens a group */
      int open = prev == K_TENS || prev == K_HUND;
      if (!pause && open && (kind == K_ONE || kind == K_HUND || kind == K_HUND_AND || (prev == K_HUND && kind <= K_TEEN))) kind = K_OH;
      char s[64], d[16];
      group(kind, s, d);
      if (k) strcat(num, pause ? ", " : " ");
      strcat(num, s), strcat(dig, d);
      pause = commas && !rnd(3), prev = kind;
    }
    snprintf(en, sizeof en, FRAME[q % 7], num);
    char** w;
    int n = arc_split_words(en, &w);
    arc_at2_numspan sp[64];
    int m = arc_at2_number_spans((const char* const*)w, n, NULL, 0, q & 1, sp, 64);
    for (int k = 0; k < m; ++k) {
      size_t l = strlen(got);
      for (const char* p = sp[k].text; *p; ++p)
        if (*p >= '0' && *p <= '9') got[l++] = *p;
      got[l] = 0;
      if (k < 4) sprintf(hi + strlen(hi), " \1%c", 'A' + k);
    }
    for (int i = 0, k = 0, x; i < n; ++i) {   /* a lone "one" is never marked */
      while (k < m && sp[k].i1 <= i) k++;
      for (x = 1; x < 10; ++x)
        if ((k >= m || i < sp[k].i0) && !strncmp(w[i], U[x], strlen(U[x])) && strlen(w[i]) <= strlen(U[x]) + 1) sprintf(hi + strlen(hi), " %d", x), strcat(got, "*");
    }
    int ok = strchr(got, '*') || !strcmp(got, dig), pass = arc_at2_number_check(hi, (const char* const*)w, n, sp, m);
    if (!pass) held++;
    else if (ok) right++;
    else if (wrong++ < 10) printf("WRONG %s\n  want %s got %s in %d\n", en, dig, got, m);
       for (int k = 0; k < m; ++k) arc_free(sp[k].text);
    arc_free_words(w, n);
  }
  printf("mixes: %d numbers, %d right, %d held back, %d wrong\n", count, right, held, wrong);
  done++;
  if (wrong || held > count / 25) bad++;
}

int main(void) {
  /* written: as written */
  spans("Call 555-015-2601 now.", 0, "Call $ now.|555-015-2601");
  spans("Call (415) 555-0123, please.", 0, "Call $, please.|(415) 555-0123");
  spans("Call +1 415 555 0123.", 0, "Call $.|+1 415 555 0123");
  spans("Ticket 0047439 is open.", 0, "Ticket $ is open.|0047439");
  spans("It was \"$1,250.50\".", 0, "It was \"$\".|$1,250.50");
  spans("At 10:30 am.", 0, "At $ am.|10:30");
  spans("In 2019, 2020 and 2021.", 0, "In $, \xC2\xA3 and \xE2\x82\xAC.|2019|2020|2021");
  spans("About 2 million people.", 0, "About $ people.|2 मिलियन");
  spans("The 3D map of Q1 and T20.", 0, "The 3D map of Q1 and T20.");
  spans("Code AB1234567.", 0, "Code $.|AB1234567");
  /* said one by one: digit for digit, zeros and groups kept */
  spans("five five five, zero one five, two six zero one.", 0, "$.|555, 015, 2601");
  spans("It is oh four seven four three nine.", 0, "It is $.|047439");
  spans("double five five zero one five two six zero one.", 0, "$.|5550152601");
  spans("My code is triple seven double oh four, thanks", 0, "My code is $, thanks|777004");
  spans("five-five-five, oh-one-two-three", 0, "$|555, 0123");
  spans("eight hundred, five five five, one two three four", 0, "$|800, 555, 1234");
  spans("Oh, five people came.", 0, "Oh, five people came.");
  spans("Oh two people came.", 0, "Oh two people came.");
  spans("one two buckle my shoe", 0, "$ buckle my shoe|12");
  spans("card four five three nine one four eight eight zero three four three six four six seven", 0, "card $|4539148803436467");
  spans("card 4539148803436467", 0, "card $|4539148803436467");
  spans("card 4539 1488 0343 6467.", 0, "card $.|4539 1488 0343 6467");
  spans("card forty five thirty nine fourteen eighty eight oh three forty three sixty four sixty seven", 0, "card $|45 39 14 88 03 43 64 67");
  spans("zero eight seven five eight four nine two", 0, "$|08758492");
  spans("zero zero one two", 0, "$|0012");
  /* amounts, years, small numbers */
  spans("under two thousand two hundred fifty four and two thousand two hundred fifty five", 0, "under $ and \xC2\xA3|2254|2255");
  spans("in nineteen ninety five", 0, "in $|1995");
  spans("three million homes", 0, "$ homes|30 लाख");
  spans("one of the two kids", 0, "one of the two kids");
  spans("one of the two kids", 1, "one of the $ kids|2");
  spans("on the twenty sixth of March, the third time", 0, "on the twenty sixth of March, the third time");
  spans("on the twenty sixth of March, the third time", 1, "on the $ of March, the \xC2\xA3 time|26th|3rd");
  spans("nearly a half million", 0, "nearly a half million");
  spans("nearly half a million dollars", 0, "nearly $ dollars|5 लाख");
  spans("one and a half million Christians", 0, "$ Christians|15 लाख");
  spans("two and a half days", 0, "two and a half days");
  spans("a million times", 0, "$ times|10 लाख");
  spans("a thousand dollars", 0, "a thousand dollars");
  spans("a thousand dollars", 1, "$ dollars|1000");
  spans("the last digits are ninety one oh five", 0, "the last digits are $|91 05");
  spans("my card number is forty two seventeen eighty eight oh three", 0, "my card number is $|42 17 88 03");
  spans("card number twelve oh six, eighty eight oh three", 0, "card number $|12 06, 88 03");
  spans("code eighty eight oh three double seven", 0, "code $|88 0377");
  spans("Eighty five seventy two. Jalen gets there", 0, "$. Jalen gets there|85 72");
  spans("in nineteen oh five", 0, "in $|1905");
  spans("in two thousand oh five we met", 0, "in $ we met|2005");
  spans("about one fifty an hour", 0, "about $ an hour|150");
  spans("Gloucestershire are a hundred and nineteen for two", 0, "Gloucestershire are $ for two|119");
  spans("a hundred fourteen days", 0, "$ days|114");
  spans("a thousand and five nights", 0, "$ nights|1005");
  spans("about a hundred people", 0, "about a hundred people");
  spans("for twenty fourteen twenty twenty programs", 0, "for $ programs|2014 2020");
  spans("from twenty fifteen four", 0, "from $|2015 4");
  spans("Yes. Two and two for England", 0, "Yes. Two and two for England");
  spans("My number is two double seven eight one nine oh six five oh so please call", 0, "My number is $ so please call|2778190650");
  spans("It was twenty oh so we left", 0, "It was twenty oh so we left");
  spans("news at six thirty. This is Josh", 0, "news at $. This is Josh|6:30");
  spans("ten fifteen pm", 0, "$ pm|10:15");
  spans("at twelve oh six", 0, "at $|12:06");
  spans("it costs at six fifty a piece", 0, "it costs at $ a piece|650");
  spans("call me at eighty eight oh three", 0, "call me at $|88 03");
  spans("twenty five oh my god", 0, "twenty five oh my god");
  spans("a nine oh run", 0, "a $ run|9-0");
  spans("call me in nineteen ninety five, twenty people came", 0, "call me in $, twenty people came|1995");
  /* the check, both ways */
  check("Call five five five one", 0, "\1A पर कॉल करें", 1);
  check("Call five five five one", 0, "कॉल करें", 0);
  check("Call five five five one", 0, "\1A \1A", 0);
  check("Call five five five one", 0, "\1A पर 5 बार", 0);
  check("two kids", 0, "दो बच्चे", 1);
  check("two kids", 0, "2 बच्चे", 1);
  check("two kids", 0, "बच्चे", 0);
  check("two kids", 0, "तीन बच्चे", 0);
  check("seven to nine, and five to seven", 0, "Q से 9, 5 से 7", 0);
  check("seven to nine, and five to seven", 0, "सात से ९, पाँच से 7", 1);
  check("the twenty sixth", 0, "26 तारीख़", 1);
  check("the twenty sixth", 0, "छब्बीसवें", 1);
  check("the twenty sixth", 0, "बीसवें", 0);
  check("the people around us", 0, "हमारे चारों ओर", 1);
  check("two and a half days", 0, "ढाई दिन", 1);
  check("two and a half days", 0, "2.5 दिन", 1);
  check("a thousand dollars", 0, "1,000 डॉलर", 1);
  check("a thousand dollars", 0, "10,000 डॉलर", 0);
  check("three nothing", 0, "3-0", 1);
  check("a thirty second prayer", 0, "30 सेकंड की प्रार्थना", 1);
  check("the thirty second street", 0, "32वीं स्ट्रीट", 1);
  check("the thirty second street", 0, "33वीं स्ट्रीट", 0);
  check("the last digits are oh oh", 0, "आख़िरी अंक हैं ओह ओह", 0);
  check("the last digits are oh oh", 0, "आख़िरी अंक हैं 0 0", 1);
  check("and then oh oh my god", 0, "और फिर ओह ओह", 1);
  open_("my number is five five", 1);
  open_("my number is five five.", 1);
  open_("my number is 555-", 1);
  open_("it costs twenty and", 1);
  open_("it costs twenty dollars", 0);
  mixes(100000);
  printf("test_at2_numbers: %d / %d ok\n", done - bad, done);
  return bad != 0;
}
