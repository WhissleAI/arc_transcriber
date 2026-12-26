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
  spans("card forty five thirty nine fourteen eighty eight oh three forty three sixty four sixty seven", 0, "card $|4539148803436467");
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
  open_("my number is five five", 1);
  open_("my number is five five.", 1);
  open_("my number is 555-", 1);
  open_("it costs twenty and", 1);
  open_("it costs twenty dollars", 0);
  printf("test_at2_numbers: %d / %d ok\n", done - bad, done);
  return bad != 0;
}
