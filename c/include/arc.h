/* libarc: Arc Mini (Arc v1.1's on-device backbone; "edge" in v1.1.0) in C11, no dependencies beyond libc, libm and
 * threads.
 *
 * One model for the transcript with inline tags (names, numbers, contacts) and word times, names linked to a list,
 * numbers with values, utterance-level tags (device-directed, intent, dialogue act), sound events and per-frame speech
 * activity. Reads the release folder as published (WhissleAI/arc-transcriber, mini/ at revision v1.2.0, the same weights as v1.1.1;
 * edge/ at v1.1.0): config.json, tags.json, model.q4.safetensors, heads.safetensors and moonshine-streaming-tiny/.
 * Verified against arc_audio 1.2.0 (see c/docs/v1.md).
 *
 *   arc_engine* e = arc_create("arc-v1/mini", 4, err, sizeof err);
 *   arc_result* r = arc_transcribe(e, pcm, n, NULL);          // 16 kHz mono float
 *   for (int i = 0; i < r->n_utts; ++i) puts(r->utts[i].text);
 *   arc_result_free(r);
 *   arc_destroy(e);
 *
 * Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE. */
#ifndef ARC_H
#define ARC_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ARC_SAMPLE_RATE 16000

/* ABI version: the binary interface of this header (struct layouts, enum / #define values, function signatures).
 * It changes when an existing declaration changes (a field added to a struct an array of which the library returns
 * counts); new functions alone do not change it. A binding generated from this header should compare it with
 * arc_abi_version() of the library it loads. ARC_VERSION is for people (logs). */
#define ARC_ABI_VERSION 2
#define ARC_VERSION "1.8.5"
int arc_abi_version(void);
const char* arc_version(void);

typedef struct arc_engine arc_engine;

/* An inline tag over words [word_begin, word_end) of the utterance text (split on spaces). */
typedef struct {
  const char* tag;      /* "ENTITY_PERSON", "NUMBER_TIME", "CONTACT_PHONE", ... */
  int word_begin, word_end;
  const char* text;     /* those words */
} arc_tag;

/* A word with its time (cross-attention alignment) and its inline tag, if any. */
typedef struct {
  const char* text;
  float start, end;     /* seconds */
  const char* tag;      /* "ENTITY_PERSON", ... or NULL */
  int tag_begin;        /* 1: first word of its tag */
  /* Arc Transcriber Space (arc_nft2_*); else conf -1, disfl NULL, n_alts 0 */
  float conf;           /* the RNNT's probability of the word's least likely token (unbiased: a word the names bias
                         * wrote reads low), -1: none */
  const char* disfl;    /* NULL, "filler" (um, uh, "you know"), "repeat" (the earlier copy of a repeated word / pair),
                         * "fragment" (a cut-off word before the word it starts) */
  int n_alts;           /* other spellings heard for this word, most likely first (the runner-up token; with
                         * arc_nft2_options.nbest, the words other hypotheses have here) */
  const char* const* alts;
  const float* alt_p;
} arc_word;

/* A typed quantity read from the words as said ("forty five percent" -> percent 45; "two kilometers" -> distance 2
 * km; "give rover 45 more per cent" -> percent 45, relative +1). */
typedef struct {
  const char* type;     /* "number", "percent", "distance", "duration", "speed", "temperature", "degrees", "mass",
                         * "power", "energy", "voltage", "current", "multiplier" */
  double value;
  int is_int;
  const char* unit;     /* "%", "km", "m", "mi", "ft", "s", "min", "h", "km/h", "mph", "C", "F", "deg", "kg", "W",
                         * "x" ... or NULL (a plain number) */
  int relative;         /* +1 "more" / "extra", -1 "less" / "fewer", 0 */
  int word_begin, word_end;   /* words [begin, end) of the utterance */
  float start, end;
  const char* text;     /* those words */
  const char* written;  /* "75%", "2 km", "40" */
} arc_quantity;

/* A label with its probability. */
typedef struct {
  const char* label;    /* "discourse.intent.calendar_set" */
  float p;
} arc_label;

typedef struct {
  float start, end;     /* seconds */
  const char* text;     /* the transcript, punctuated and cased */
  int n_tags;
  const arc_tag* tags;
  /* utterance-level readout of the trunk (filled when the trunk ran; p < 0: not available) */
  float device_directed;     /* discourse.assistant.device_directed */
  float command_complete;    /* discourse.assistant.command_complete */
  arc_label intent;          /* best discourse.intent.* */
  arc_label act;             /* best discourse.act.* */
  float directed_head;       /* the separate device-directed head on the encoder features (beta) */
  int n_words;               /* words with times (arc_options.words / names / numbers), else 0 */
  const arc_word* words;
  /* n-best: the final decode's finished beams, best first, distinct texts (alts[0] is the decoded text before the
   * loop fix; 1 with greedy decoding). Their scores are the beam search's length-normalised log-probabilities.
   * Arc Transcriber Space with arc_nft2_options.nbest > 1: the RNNT beam's texts that read differently from text (case,
   * punctuation aside), best first; alt_scores = their share of the beam (softmax over the beam's scores, 0..1). */
  int n_alts;
  const char* const* alts;
  const float* alt_scores;
  /* Arc Transcriber Space (arc_nft2_*): the Arc decoder's own text (words come from the RNNT; their tags and casing
   * from this text), and directed_head >= the model's threshold (1 / 0; -1: not computed) */
  const char* decoder_text;
  int directed;
  /* Arc Transcriber Space read-outs (arc_nft2_*; else conf -1, clean_text NULL, 0, playback_leak -1) */
  float conf;                 /* mean word confidence, -1: none */
  const char* clean_text;     /* the text without the words tagged disfluent */
  int n_quantities;
  const arc_quantity* quantities;
  int n_dropped;              /* words the guard removed (no speech under them, a low-confidence repeat or tail) */
  float playback_leak;        /* streams fed a reference (arc_nft2_stream_feed_ref): the share of this utterance's
                               * audio explained by the device's own playback (0..1), -1: no reference */
  int playback;               /* 1: playback_leak >= the stream's threshold (the words are the device's own audio) */
  const char* tagger_json;    /* Arc Tagger read-out of the words (arc_nft2_set_tagger), JSON, or NULL */
} arc_utt;

/* A name heard in the transcript and, when it is one of the list's (arc_set_names), linked to it (Arc's "names"). */
typedef struct {
  float start, end;
  const char* tag;           /* "entity.mention.person", "entity.mention.team", ... */
  const char* heard;         /* the words, tidied ("Theo Brandt") */
  const char* entity;        /* the list's name when linked, else NULL */
  int kb_index;              /* its index in the list, -1 */
  const char* state;         /* "linked", "not_in_list" (a name, not one of the list's), "abstain" (unsure) */
  float p;                   /* confidence of the decision (rescorer), -1: none */
  const char* model_entity;  /* the pointer head's own choice (NULL: a new name), when it ran */
  float model_p;             /* its probability, -1: the head did not run */
  const char* src;           /* "decoder" (an inline tag) or "snap" (a capitalised phrase that matches the list) */
  const char* via;           /* NULL, "snap" (linked by text similarity), "text" (fuzzy text policy) */
  float snap_score;          /* -1 unless via / src snap */
  float span_p;              /* mean span probability of the tag head over the name, -1: none */
  int show;                  /* 1: worth showing (not only stop words / numbers) */
  int n_words;
  const arc_word* words;     /* the name's words (text, times) */
  /* Arc Transcriber Space with arc_nft2_options.almost: state "almost" = heard words that SOUND like a list entry
   * (candidate) but were not linked; candidate_p is the sound-alike link probability. NULL / -1 / -1 otherwise. */
  const char* candidate;
  int candidate_kb_index;
  float candidate_p;
} arc_name;

/* A number in the transcript with its value (Arc's "numbers"). */
typedef struct {
  float start, end;
  const char* kind;          /* "score", "duration", "ordinal", "time_of_day", "money", ... or NULL */
  const char* unit;          /* "minute", "points", "USD", "pm", ... or NULL */
  const char* heard;         /* the words, tidied ("102 to 98") */
  int has_value, has_value2;
  double value, value2;      /* duration in seconds, time of day in seconds after midnight, score as value-value2 */
  int value_int, value2_int; /* 1: an integer value */
  const char* state;         /* "read_text" (from the words), "read" (from the value heads), "no_words" */
  const char* kind_head;     /* the tag head's kind over the span, or NULL */
  int has_value_model;
  double value_model;        /* the value heads' reading, when it composed */
} arc_number;

typedef struct {
  const char* label;    /* "scene.silence", "meta.clipping", ... */
  float start, end, p;
} arc_event;

typedef struct {
  int n_utts;
  const arc_utt* utts;
  int n_events;
  const arc_event* events;
  int n_names;
  const arc_name* names;
  int n_numbers;
  const arc_number* numbers;
  float audio_s, wall_ms;
} arc_result;

/* dir: the mini/ folder. threads: worker threads (0 = all cores). NULL + message on failure. */
arc_engine* arc_create(const char* dir, int threads, char* err, size_t err_len);
void arc_destroy(arc_engine* e);
/* Worker threads for the next calls (0 = all cores). One thread costs the least CPU per second of audio (no spinning
 * between kernels); more threads finish sooner. Not while a call is running. */
int arc_set_threads(arc_engine* e, int threads);

/* Decoder context: names (with kinds: person team organization place work_product event_name legal_ref
 * game_entity game_map other; NULL = other), free terms, a topic and earlier text. Any may be NULL / 0. Kept until
 * changed. auto_prev: feed back what was transcribed in the last minute. */
int arc_set_context(arc_engine* e, const char* const* names, const char* const* kinds, int n_names,
                    const char* const* terms, int n_terms, const char* topic, const char* previous_text,
                    int auto_prev);

/* The list names are linked to (Arc's predict(names=...)): name, kind (person team organization place work_product
 * event_name legal_ref game_entity game_map other; NULL = other), group (a team the name belongs to, may be NULL) and
 * aliases. Also replaces the decoder bias list with the names, their last words and aliases (bias_forms). Kept until
 * changed; n = 0 clears it. */
typedef struct {
  const char* name;
  const char* kind;
  const char* group;
  const char* const* aliases;
  int n_aliases;
} arc_name_entry;
int arc_set_names(arc_engine* e, const arc_name_entry* names, int n);

/* Replaces the decoder bias list (set from the context's names by arc_set_context) with these phrases: names or any
 * vocabulary expected (command words). Used when arc_options.bias_names is 1. */
int arc_set_bias(arc_engine* e, const char* const* phrases, int n);
/* How hard the bias pulls (arc_audio bias.py DEFAULT: start_bonus 2.0 for a listed phrase's first token, cont_bonus
 * 1.5 for the next token of a phrase in progress, on log-softmaxed scores). A short list picked for this utterance
 * (live context) can take a stronger pull than a long standing one. Kept until changed; applies to later decodes. */
int arc_set_bias_strength(arc_engine* e, float start_bonus, float cont_bonus);
/* 1: a listed phrase that is begun but not finished gives its bonus back, so that only whole phrases gain (no half names).
 * 0 (default): as before. Applies to later decodes. */
int arc_set_bias_whole(arc_engine* e, int on);

/* Shallow fusion with a token n-gram LM over the decoder's own ids (an "ARCLM1" file; format: docs/LIBARC.md#n-gram-lm).
 * A relative re-ranker: among the candidates the audio already finds plausible, each text piece is charged
 * weight * (its LM log-probability - the LM's favourite's), capped; tags and the end of the utterance are left to the
 * audio. It helps text worded like the LM's training text and can hurt other wording (the decoder already has its own
 * LM): measure on your audio. weight: 0.2-0.5 typical, 0 = loaded but off (output identical to no LM). topk:
 * candidates per step (0 = 16, at most 64). path NULL removes the LM. Applies to finals and stream partials decoded
 * after the call; the file is memory-mapped, so engines loading the same file share it. Returns 0, or -1 with
 * arc_last_error() (unreadable or malformed file, another tokenizer's vocabulary); the old LM then stays. */
int arc_set_lm(arc_engine* e, const char* path, float weight, int topk);
/* Change the weight of the loaded LM (0 = off); -1 if weight > 0 and no LM is loaded. Cheap: per request is fine. */
int arc_set_lm_weight(arc_engine* e, float weight);
float arc_lm_weight(const arc_engine* e);   /* the current weight; 0 when no LM is loaded */

typedef struct {
  const char* domain;   /* one of Arc's domains ("assistant", "meeting", ... "unknown"); NULL = "unknown" */
  int one_utterance;    /* 1: decode the whole clip as one utterance (a held-key command), no segmentation */
  int beams;            /* 0 = the release setting (4) */
  int trunk;            /* 1: also run the trunk for utterance tags (device-directed, intent, act) */
  int events;           /* 1: sound / channel events */
  int bias_names;       /* 1: bias the decoder towards the context's names (Arc's predict does when given names) */
  int words;            /* 1: word timestamps (arc_utt.words) */
  int names;            /* 1: names in the transcript linked to the list set by arc_set_names (implies trunk, words) */
  int numbers;          /* 1: numbers with values (implies trunk, words) */
} arc_options;

/* Memory: the trunk's recurrent state (5 SSM layers, ~1.3 MB) carried from one call to the next, as Arc's stream()
 * carries it between feed() calls, so device-directed, intent, act, events and segmentation see what came before.
 * The transcript decoder has no hidden state across utterances; its continuity is the text context (previous_text).
 * on: 1 carries the state (starting from what was saved or loaded), 0 runs each clip from zero (the default). */
int arc_memory(arc_engine* e, int on);
/* Forgets the carried state. */
void arc_memory_reset(arc_engine* e);
/* Seconds of audio the carried state has seen since it was last reset (0: empty). */
double arc_memory_seconds(arc_engine* e);
/* The carried state to / from a file, tagged with the model it belongs to (a state from another model is refused).
 * 0 on success; -1 on failure (arc_last_error), and the engine's memory is left as it was. */
int arc_memory_save(arc_engine* e, const char* path);
int arc_memory_load(arc_engine* e, const char* path);

/* Per-frame probabilities (10 Hz) for a clip, for an app's reactions: frame tags (meta.speech ...), the utterance
 * readout as it accumulates (device_directed, discourse.act.*, intent.*), the instant queries as "ev_at:<id>" /
 * "ev_imm:<id>" / "ev_rec:<id>" (discourse.assistant.command_complete, speaker.change) and the sound / channel events (meta.clipping, meta.channel.telephone, scene.silence ...). Encoder and trunk only (no
 * decoder), so a few tens of ms for a short clip. Stateless (memory is not used). NULL on failure. */
typedef struct {
  int n_frames, n_labels;
  const char* const* labels;   /* n_labels tag ids */
  const float* p;              /* [n_frames, n_labels], row-major */
} arc_frames;
arc_frames* arc_frames_compute(arc_engine* e, const float* pcm, size_t n, const char* domain);
void arc_frames_free(arc_frames* f);

/* Verification: how well each text matches a clip, as the decoder's teacher-forced log P(text | audio) (natural log,
 * EOS included) with the encoder run once over the whole clip as one utterance (the encoder states of the last
 * arc_transcribe of the same samples are reused) and the decoder sharing work between texts with a common prefix.
 * Only the domain of the context is in the prompt (no names, no earlier text): the score says what the audio
 * supports, not what the list expects. The decoder writes names inside inline tags, so a text may mark one span with
 * braces ("read {Treasure Island.}"): without ARC_SCORE_TAGS the braces are dropped; with it the span is also
 * scored inside ENTITY_PERSON and ENTITY_WORK tags and logp is the best of the three. Sums are not length-fair:
 * n_tokens (may be NULL) gives each text's scored token count. 0, or -1 (arc_last_error). */
#define ARC_SCORE_TAGS 1
/* ... or only inside ENTITY_PERSON (a text without braces: plain): one sequence per text, a cheap first pass */
#define ARC_SCORE_PERSON 2
int arc_score(arc_engine* e, const float* pcm, size_t n, const char* const* texts, int n_texts, int flags, float* logp,
              int* n_tokens);

/* A whole clip (16 kHz mono float, any length). NULL on failure (arc_last_error). */
arc_result* arc_transcribe(arc_engine* e, const float* pcm, size_t n, const arc_options* opt);
void arc_result_free(arc_result* r);

/* The date a number of kind "date" names (arc_audio's date / iso fields): its heard words then cover the month too
 * ("March third", "the third of March", "March third, twenty twenty four"). year / month / day 0: not said; iso
 * "2024-03-03", "--03-03" (month and day), "2024-03", "2024", or NULL for a day alone. Returns NULL when numbers[i]
 * carries no date. Valid until arc_result_free. (A function rather than arc_number fields, so the ABI stays 2.) */
typedef struct {
  int year, month, day;
  const char* iso;
} arc_date;
const arc_date* arc_number_date(const arc_result* r, int i);

/* Speakers (arc_audio's "diarization", "speakers" and each transcript line's "speaker"), from Arc's own heads: the
 * diarization slot head with the engine's speaker state machine (a speaker switches after 5 frames, 2 for the first),
 * or, in the domains config.json names for it ("fused": nhl cricket esports court_appellate; "voice": meeting news
 * talk), the diar embedding head with arc_audio's TrackBank (tracks confirmed after 20 frames, switched after 10). Filled
 * when the trunk ran (arc_options.trunk). Valid until arc_result_free. (Functions rather than arc_result fields, so the
 * ABI stays 2.)
 *
 * A turn: speaker "S1", "S2" ... (slot k + 1) or, with the TrackBank, "T1", "T2" ..., over [start, end) seconds (10 Hz
 * frames). */
typedef struct {
  const char* speaker;
  float start, end;
} arc_speaker_turn;
/* the most likely label of an exclusive tag group for a speaker: group "speaker.role", label "speaker.role.host" */
typedef struct {
  const char* group;
  const char* label;
  float p;
} arc_speaker_group;
/* a speaker the slot state machine found (engine.py speaker_summary): id "S1" ..., the speaker read-out (the speaker
 * query over the speaker's pooled frames) per group and its ungrouped shipped tags, and the last frame it spoke in */
typedef struct {
  const char* id;
  float last_seen;          /* seconds */
  int n_groups;
  const arc_speaker_group* groups;
  int n_tags;
  const arc_label* tags;
} arc_speaker;
/* the speakers (by index); -1 when there is no speaker read-out (trunk off, or weights without one) */
int arc_speakers(const arc_result* r, const arc_speaker** speakers);
/* the diarization turns in time order; -1 as arc_speakers */
int arc_diarization(const arc_result* r, const arc_speaker_turn** turns);
/* the speaker of utterance i: the turn it overlaps most (arc_transcriber's lines), or NULL (none overlaps) */
const char* arc_utt_speaker(const arc_result* r, int i);
/* The diarization for the next calls: "auto" (or NULL: by domain, as above), "slots", "fused" or "voice" (arc_audio's
 * predict(diarization=...)). "fused" / "voice" need the diar embedding head (Arc Mini has it). 0, or -1. */
int arc_set_diarization(arc_engine* e, const char* mode);
const char* arc_last_error(void);

/* Add-on heads of the 1step Mini library: small ONNX heads on the first layers of 1step Mini that name things the
 * transcript model does not (voice style, everyday sounds). They hear the sound by itself, beside any model or none.
 * A heads folder holds voice.onnx and NAME.onnx + NAME.json for each head (scripts/fetch_model.sh at2-heads-voice).
 * Needs the ONNX Runtime build; without it arc_heads_open fails with ARC_E_UNSUPPORTED. One handle per thread.
 * Errors are reported by arc_last_error() / arc_last_error_code(). */
typedef struct arc_heads arc_heads;
typedef struct {
  const char* head;   /* "sound", "style": the file name; valid until arc_heads_close */
  const char* tag;    /* "siren", "whisper" */
  float start, end;   /* seconds: the piece that was heard (4 s or 10 s long, as the head was trained) */
  float p;            /* 0..1 */
  float cutoff;       /* the head's cutoff for this tag; -1: switched off (never marked) */
  int marked;         /* 1: p is at or above the cutoff */
} arc_head_mark;
arc_heads* arc_heads_open(const char* dir, int threads);   /* NULL on failure */
/* pcm: 16 kHz mono float, any length. all = 0: only marks; 1: every tag of every piece. *marks is free()d by the
 * caller. Pieces under 0.3 s or silent give nothing. 0, or -1. */
int arc_heads_listen(arc_heads* h, const float* pcm, size_t n, int all, arc_head_mark** marks, int* n_marks);
void arc_heads_close(arc_heads* h);

/* Errors. A call that can fail returns 0 / -1 (int) or NULL (pointer); on failure arc_last_error() gives a message and
 * arc_last_error_code() its category. Both are thread-local: read them on the thread that made the call, right after
 * it (the next call on that thread may overwrite them; the arc_at2_* calls clear them on entry). Create / open calls
 * also copy the message into their err buffer. The arc_at2_* calls always set a category; the older calls give
 * ARC_E_OTHER for any failure. */
enum {
  ARC_OK = 0,
  ARC_E_ARG = 1,          /* a bad argument (NULL handle, unknown head, out-of-range value) */
  ARC_E_MODEL = 2,        /* a model file missing, unreadable or malformed */
  ARC_E_VERSION = 3,      /* the model bundle needs a newer libarc (MANIFEST.json min_libarc) */
  ARC_E_UNSUPPORTED = 4,  /* not built in (no ONNX Runtime) or not possible this way (ASR from blobs) */
  ARC_E_STATE = 5,        /* not now: a component not loaded, a stream already open or finished */
  ARC_E_NOMEM = 6,
  ARC_E_RUNTIME = 7,      /* inference failed (an ONNX Runtime error, ...) */
  ARC_E_OTHER = 8
};
int arc_last_error_code(void);
const char* arc_error_name(int code);   /* a short English name for a code */
/* Compares two "MAJOR.MINOR.PATCH" versions: -1, 0, 1 (suffixes such as "-rc1" are ignored). */
int arc_version_compare(const char* a, const char* b);

/* ================================================================ load options, streaming
 *
 * arc_create_ex(dir, threads, ARC_NO_DECODER, ...) loads Arc's encoder, trunk and heads without the transcript
 * decoder and its tokenizer (less memory, faster load): arc_transcribe and arc_score then fail, and streams run in
 * ARC_STREAM_HEADS or ARC_STREAM_EXTERNAL mode. */
#define ARC_NO_DECODER 1
/* ARC_TRANSCRIPT_ONLY: the transcript model alone (config.json "transcription" / "alignment" + the Moonshine folder), no
 * trunk or heads: arc_transcribe gives text and word times; trunk / events / names / numbers options are ignored. The
 * ASR of a 1step Arc Mini v2-layout folder (asr/, opened by arc_at2_open) is such an engine. (1.7.0) */
#define ARC_TRANSCRIPT_ONLY 2
arc_engine* arc_create_ex(const char* dir, int threads, int flags, char* err, size_t err_len);
/* 1 when the engine has the transcript decoder (not created with ARC_NO_DECODER) */
int arc_has_decoder(const arc_engine* e);

/* A stream: push audio as it arrives (any chunk size) and get records back through one callback, run inside the push
 * call on the caller's thread. Utterances are cut by Arc's own segmenter (pauses, at most 15 s) in every mode.
 *
 *   ARC_STREAM_FULL      Arc's transcript: PARTIAL records while an utterance is open (greedy, over the streamed
 *                        encoder states), then FINAL (the same decode as arc_transcribe: identical text and tags).
 *   ARC_STREAM_HEADS     no transcript decoder: FINAL records carry the utterance's times and tags, no text.
 *   ARC_STREAM_EXTERNAL  heads plus the text of another recogniser (arc_stream_words / arc_stream_text): its words
 *                        are grouped into Arc's utterances by time, PARTIAL records follow its interim words.
 *
 * In every mode an utterance's tags (device_directed, command_complete, intent, act) come from the trunk utterance
 * it overlaps most and directed_head from the device-directed head over its frames. FINAL is sent as soon as the
 * text is final; when the trunk utterance has not closed by then (it closes 0.5 s after speech, read 0.3 s late),
 * FINAL has tags_final = 0 and its tags so far, and a TAGS record with the settled tags follows.
 *
 * Timing: FRAME records are final as they come, the read-out delay (delay_ms) plus about 0.1 s after the frame. An
 * utterance's tags are those of its last speech frame; the read-out declares the utterance over after 0.5 s without
 * speech (Arc's rule), so at its first non-speech frame a TAGS record with tags_final = 0 gives them provisionally
 * (they change only if the speech resumes), and the settled ones follow. */
typedef enum { ARC_STREAM_FULL = 0, ARC_STREAM_HEADS = 1, ARC_STREAM_EXTERNAL = 2 } arc_stream_mode;
/* ENDPOINT: Arc's segmenter closed an utterance (id, utt->start / end, no text yet). In EXTERNAL mode it is the moment
 * to ask the recogniser for its final words (SpeechAnalyzer.finalize(through: end), Android stopListening()): Apple's
 * transcriber, for one, holds a long phrase's final text until told to finalise. */
typedef enum {
  ARC_OUT_PARTIAL = 1, ARC_OUT_FINAL = 2, ARC_OUT_TAGS = 3, ARC_OUT_EVENT = 4, ARC_OUT_FRAME = 5, ARC_OUT_ENDPOINT = 6
} arc_out_kind;

/* One 100 ms frame of the trunk's read-out (it runs 0.3 s behind the audio, plus the encoder's 0.24 s look-ahead). */
typedef struct {
  float t;                   /* frame start, seconds */
  float speech;              /* meta.speech */
  int in_utterance;          /* inside an utterance of the trunk's read-out */
  float device_directed;     /* that utterance's read-out so far (-1 outside one) */
  float command_complete;    /* ev_at:discourse.assistant.command_complete in this frame (-1 outside an utterance) */
  /* every column arc_frames_compute gives for the domain, in its order: frame tags, the utterance read-out so far,
   * the instant queries ("ev_at:<id>", "ev_imm:<id>", "ev_rec:<id>") and the sound / channel events */
  int n_labels;
  const char* const* labels;   /* the stream's (valid until it is closed) */
  const float* p;              /* this frame's (valid during the callback) */
} arc_frame;

typedef struct {
  arc_out_kind kind;
  int id;                    /* PARTIAL / FINAL / TAGS / ENDPOINT: the utterance's number in the stream (0, 1, ...) */
  const arc_utt* utt;        /* PARTIAL: the text so far (and the tags so far); FINAL / TAGS: the utterance */
  int tags_final;            /* FINAL: 1 when its tags are settled (else a TAGS record follows) */
  const arc_event* event;    /* EVENT: a sound / channel event that has ended */
  const arc_frame* frame;    /* FRAME */
  double audio_s;            /* audio pushed so far when this record was made */
} arc_stream_out;
typedef void (*arc_stream_fn)(const arc_stream_out* out, void* user);

typedef struct {
  arc_stream_mode mode;
  const char* domain;        /* as arc_options.domain; NULL = "unknown" */
  arc_stream_fn on_output;
  void* user;
  int frames;                /* 1: FRAME records */
  int events;                /* 1: EVENT records (sound / channel events) */
  int partial_ms;            /* FULL: a partial every ... ms of audio while an utterance is open (0: 400; -1: none) */
  float partial_window_s;    /* FULL: partials decode at most the last ... s of the utterance (0: 7) */
  int beams;                 /* FULL: beams of the final decode (0: the release's 4; 1 greedy) */
  int bias_names;            /* FULL: as arc_options.bias_names */
  float word_wait_s;         /* EXTERNAL: an utterance's FINAL waits for the recogniser's final words to reach 0.3 s
                              * past its end (arc_stream_covered or timed final words), or the end of the audio.
                              * 0 (the default): no limit. > 0: give up ... s after it ends; words that come later
                              * then go out as an utterance of their own (out of time order). A recogniser that holds
                              * its finals until told to (Apple's) needs the ENDPOINT's finalise, or the FINALs wait. */
  int delay_ms;              /* the read-out delay: how far the trunk reads ahead of the frame it labels. One Arc was
                              * trained with: 0 (= the default, 300), 100, 200, 300, 500, 800, or ARC_DELAY_NONE.
                              * Shorter: every tag sooner, judged on less of what follows. */
} arc_stream_config;
#define ARC_DELAY_NONE (-1)

typedef struct arc_stream arc_stream;
arc_stream* arc_stream_open(arc_engine* e, const arc_stream_config* c);   /* NULL on failure (arc_last_error) */
/* 16 kHz mono float. 0, or -1 (arc_last_error). */
int arc_stream_push(arc_stream* s, const float* pcm, size_t n);
/* EXTERNAL: words of another recogniser, times in seconds from the stream's first sample. final = 0: an interim
 * hypothesis (replaces the previous one); 1: final words. A word with start < 0 has no times (Android's
 * SpeechRecognizer): such words go to the utterance open now, or else to the last one, spread over its time.
 * Final words that fall in no utterance of Arc's (a gap between two, after the last) come out in time order as
 * utterances of their own (FINAL without an ENDPOINT before it), or join the next one when they end within 0.8 s of
 * its start. */
typedef struct {
  const char* text;
  float start, end;
} arc_ext_word;
int arc_stream_words(arc_stream* s, const arc_ext_word* w, int n, int final);
/* EXTERNAL: the recogniser has finalised everything up to t seconds (the end of its final result, words or not), so
 * utterances that end before t - 0.3 s get no more words: their FINAL need not wait (arc_audio's mark_covered). */
int arc_stream_covered(arc_stream* s, float t);
/* EXTERNAL: a recogniser's text without times (split on spaces), as arc_stream_words with start = -1. */
int arc_stream_text(arc_stream* s, const char* text, int final);
/* The Moonshine encoder's 20 ms states of pcm[n] (padded to at least 0.2 s), [T, 320] row-major, malloc'd (free with
 * arc_free_floats); NULL on error. Thread safety as every arc_engine call. (1.7.0) */
float* arc_encode_states(arc_engine* e, const float* pcm, size_t n, int* T);
/* 1step Arc Mini's tag-layer input: the 20 ms states pooled 4x as [mean, max] = [T80, 640] at 80 ms (the last group
 * averages / maxes only its real frames), malloc'd (arc_free_floats). Feed it to arc_at2_tag_words with an arc_at2
 * opened on the same folder (ARC_AT2_TAGS). *D = 640. (1.7.0) */
float* arc_encode_frames80(arc_engine* e, const float* pcm, size_t n, int* T80, int* D);
void arc_free_floats(float* p);
/* Close the open utterance now (push-to-talk released, an external end of speech): its FINAL comes without waiting
 * for the pause. */
int arc_stream_end_turn(arc_stream* s);
/* End of the audio: everything still open is closed and sent. */
int arc_stream_finish(arc_stream* s);
void arc_stream_close(arc_stream* s);
/* Speakers so far (as arc_speakers / arc_diarization on the stream's audio; the turn still open is included, up to the
 * last frame read out; after arc_stream_finish they are what arc_transcribe gives). Valid until the next call on s. -1:
 * no speaker read-out. Callable inside the callback. */
int arc_stream_speakers(arc_stream* s, const arc_speaker** speakers);
int arc_stream_diarization(arc_stream* s, const arc_speaker_turn** turns);
/* the speaker of [start, end) seconds (a FINAL utterance's times): the turn so far that overlaps it most, or NULL.
 * Valid until the next call on s. */
const char* arc_stream_speaker(arc_stream* s, float start, float end);

/* ================================================================ Arc Transcriber Space (NFT2)
 *
 * The NFT2 backbone (the nft2/ folder of WhissleAI/arc-transcriber-space): a cache-aware streaming FastConformer with
 * its own RNNT decoder gives the words (biased towards the names list); Arc's decoder reads the same encoder (layer 9
 * tap, through Arc's adapters) with a context prompt and its inline tags are moved onto the RNNT words; Arc's net
 * links names to the list. What arc_audio's Arc.predict(wav, domain, transcript="nft2", names, context) returns:
 * utterances with words (RNNT times, decoder casing / punctuation, inline tags), names (tag, heard, entity, state,
 * p), numbers, sound events and the device-directed head (arc_utt.directed_head, .directed).
 *
 * The encoder and RNNT nets run on ONNX Runtime (build with make ARC_ORT=/path/to/onnxruntime); everything else is
 * libarc's C. Without ONNX Runtime arc_nft2_create fails with a message. One model runs one call at a time.
 *
 *   arc_nft2* m = arc_nft2_create("arc-transcriber-space/nft2", 4, err, sizeof err);
 *   arc_name_entry kb[] = {{"Tycho", "lunar_feature", NULL, NULL, 0}, {"Apollo 12", "mission", NULL, NULL, 0}};
 *   arc_nft2_set_names(m, kb, 2);
 *   arc_result* r = arc_nft2_transcribe(m, pcm, n, NULL);   // domain "assistant", context dom "space"
 *   ... r->utts[i].words[j].tag, r->names[k].entity / state
 *   arc_result_free(r);
 *   arc_nft2_destroy(m); */
typedef struct arc_nft2 arc_nft2;

/* dir: the nft2/ folder (config.json, adapters.safetensors, model.q4.safetensors, tags.json, decoder/,
 * encoder_onnx/). threads: encoder threads and libarc's pool (0 = 4). NULL + message on failure. */
arc_nft2* arc_nft2_create(const char* dir, int threads, char* err, size_t err_len);
void arc_nft2_destroy(arc_nft2* m);
/* The encoder / RNNT backend compiled in: "onnxruntime 1.23.2", or "none". */
const char* arc_nft2_backend(void);

/* The names list (kinds: lunar_feature site celestial spacecraft vehicle mission crew person place organization
 * product team law; aliases optional; see the names-list guide). Used three ways: RNNT biasing over every name and
 * alias, the decoder's kb prompt (names in order, about 56 tokens; unless the context has its own kb) and linking.
 * Kept until changed; n = 0 clears it. */
int arc_nft2_set_names(arc_nft2* m, const arc_name_entry* names, int n);

/* The decoder's context prompt (ctxprompt.build_prompt_v2): [dom][session][kb][prev]. */
typedef struct {
  const char* slot;      /* "S1" */
  const char* role;      /* "device_user" or NULL */
} arc_nft2_ses_speaker;
typedef struct {
  const char* value;     /* as written ("3", "1969") */
  const char* kind;      /* "count", "date" ... or NULL ("number") */
  int minutes;           /* age in minutes, -1 = not given */
} arc_nft2_ses_number;
typedef struct {
  const char* surface;   /* "Tycho" */
  const char* type;      /* person team org place law product term id (typed marker), other text, or NULL */
  int minutes;           /* -1 = not given */
} arc_nft2_ses_entity;
typedef struct {
  const char* dom;       /* topic words; NULL: the model's default ("space"); "": none */
  const char* prev;      /* earlier text, as said */
  int auto_prev;         /* 1: when prev is NULL, the last minute of this model's own transcripts */
  const char* const* kb;        /* an explicit kb (names / terms) and their kinds; n_kb = 0: the names list */
  const char* const* kb_kind;   /* may be NULL */
  int n_kb;
  const arc_nft2_ses_speaker* speakers;   /* session memory, most salient first; any may be 0 */
  int n_speakers;
  const arc_nft2_ses_number* numbers;
  int n_numbers;
  const arc_nft2_ses_entity* entities;
  int n_entities;
} arc_nft2_context;
/* Copies the context; NULL clears it (the model's default dom stays). Kept until changed. */
int arc_nft2_set_context(arc_nft2* m, const arc_nft2_context* c);

typedef struct {
  const char* domain;   /* Arc's domain; NULL = "assistant" (the app's) */
  int no_bias;          /* 1: RNNT words not biased towards the names list */
  int no_events;        /* 1: no sound events */
  int no_guard;         /* 1: keep every RNNT word (no no-speech gate, no tail / repetition guard) */
  int almost;           /* 1: name records with state "almost" for heard words that sound like a list entry */
  int nbest;            /* > 1: an RNNT beam of this width gives n-best texts (arc_utt.alts) and word alternatives;
                         * the words stay the greedy decode's. 0: off */
  /* streams only */
  int live;             /* 1: the open utterance is decoded as it arrives (one encoder chunk = 560 ms at a time, no
                         * re-decoding): PARTIAL, ENTITY and EOT events (arc_nft2_stream_events) */
  float playback_threshold;   /* with a reference (arc_nft2_stream_feed_ref): playback_leak at or above this marks an
                               * utterance as the device's own audio (arc_utt.playback); 0 = 0.7 */
  int playback_drop;    /* 1: such utterances are left out of the results (their FINAL event says so) */
  int echo_decode;      /* 1: utterances are decoded from the echo-cancelled audio (default: the microphone's) */
} arc_nft2_options;

/* Arc Tagger (arc-tagger-c, arctag.h) on each final: its JSON read-out of the utterance's words (entities, numbers, PII,
 * safety, intent, dialogue act, emotion, ...) in arc_utt.tagger_json. model_dir: the tagger's model folder; domain: its
 * profile ("kids" for children's turns in an app, "assistant", ...; NULL = "kids"); int8: 1 for arctag_int8.onnx. The
 * library must be built with ARC_WITH_ARCTAG (make ARC_WITH_ARCTAG=/path/to/arc-tagger-c); otherwise -1 and err says so.
 * model_dir NULL switches it off. */
int arc_nft2_set_tagger(arc_nft2* m, const char* model_dir, const char* domain, int int8, char* err, size_t errlen);

/* A whole clip (16 kHz mono float). Up to 20 s it is one utterance; longer clips are
 * cut by Arc's segmenter and each utterance decoded with 0.15 s of audio either side. NULL on failure
 * (arc_last_error). */
arc_result* arc_nft2_transcribe(arc_nft2* m, const float* pcm, size_t n, const arc_nft2_options* o);

/* Audio as it arrives: Arc's segmenter cuts utterances (0.4 s pauses, at most 15 s) and each closed utterance is
 * decoded at once. feed returns those utterances (words, tags; names / events come with flush), or a result with
 * n_utts 0. flush closes the open utterance and returns the whole stream: every utterance, names linked over all of
 * them, numbers, events and the device-directed head (as arc_nft2_transcribe on the same audio and utterances). The
 * stream keeps its audio until closed. Names and context are the model's at the time each utterance closes. */
typedef struct arc_nft2_stream arc_nft2_stream;
arc_nft2_stream* arc_nft2_stream_open(arc_nft2* m, const arc_nft2_options* o);
arc_result* arc_nft2_stream_feed(arc_nft2_stream* s, const float* pcm, size_t n);
arc_result* arc_nft2_stream_flush(arc_nft2_stream* s);
void arc_nft2_stream_close(arc_nft2_stream* s);

/* The device's own playback (TTS, sounds) as it is sent to the speaker, for echo cancellation, the per-utterance
 * playback_leak score and barge-in. t: the stream time (s, the microphone's clock: samples fed so far / 16000) at which
 * pcm[0] reaches the speaker; t < 0: right after the previous reference audio. Feed it before or while it plays; an echo
 * path up to 512 ms after t is learnt (a per-frequency NLMS filter). */
int arc_nft2_stream_feed_ref(arc_nft2_stream* s, const float* pcm, size_t n, double t);

/* Replace the names list mid-stream: the RNNT bias of the open utterance switches at once (live decoding restarts its
 * bias state), finals and linking use the new list from the next utterance that closes (= arc_nft2_set_names). */
int arc_nft2_stream_set_names(arc_nft2_stream* s, const arc_name_entry* names, int n);

/* Close the open utterance now (push-to-talk release, the app's own end of speech): its final is decoded at once and
 * returned (as feed). The stream stays open. */
arc_result* arc_nft2_stream_end_turn(arc_nft2_stream* s);

/* Stream events, produced by the last feed / feed_ref / end_turn / flush call (valid until the next call on s). */
enum {
  ARC_EV_PARTIAL = 1,   /* the open utterance's words so far (options.live); text, n_stable */
  ARC_EV_ENTITY = 2,    /* a list name, a sound-alike ("almost") or a quantity in the stable words (options.live) */
  ARC_EV_EOT = 3,       /* end-of-turn probability now (options.live: every feed while an utterance is open; and at
                         * each final) */
  ARC_EV_BARGE_IN = 4,  /* speech that is not the playback, while the device plays (needs a reference) */
  ARC_EV_FINAL = 5      /* an utterance closed (its words are in the returned arc_result) */
};
typedef struct {
  int type;             /* ARC_EV_* */
  float t;              /* stream time (s) of the audio the event is based on */
  int utt;              /* the utterance's index in the stream (0-based; the open one gets the next index) */
  const char* text;     /* PARTIAL / FINAL: the words; ENTITY: the heard words */
  int n_stable;         /* PARTIAL: leading words that no later PARTIAL changes (the last word may still grow) */
  const char* kind;     /* ENTITY: "name", "almost", "quantity"; FINAL: NULL, or "playback" (playback_leak >= threshold)
                         * / "dropped" (and options.playback_drop) */
  const char* entity;   /* ENTITY name / almost: the list entry; quantity: its written form ("75%") */
  int kb_index;         /* ENTITY name / almost: the entry's index in the list, else -1 */
  float p;              /* ENTITY: 1 for a list spelling, the sound-alike p for almost, 1 for a quantity; EOT: the
                         * probability; BARGE_IN: 1 - playback_leak of the last 0.3 s; FINAL: playback_leak or -1 */
  float start, end;     /* the words' times (s) */
  const char* qtype;    /* ENTITY quantity: "percent", "distance", ...; else NULL */
  double value;         /* ENTITY quantity: its value */
  const char* unit;     /* ENTITY quantity: its unit or NULL */
  int relative;         /* ENTITY quantity: +1 "more", -1 "less", 0 */
} arc_nft2_event;
const arc_nft2_event* arc_nft2_stream_events(arc_nft2_stream* s, int* n);

/* ================================================================ Arc Transcriber v2 (at2)
 *
 * The v2 model folder holds asr/ (the streaming FastConformer RNNT, ONNX Runtime; c/docs/at2_contract.md) and tags/
 * (the tag layer and names linker, libarc's C; tools/export_at2_tags.py). One trunk reads the encoder frames and the
 * words and gives every v2 head: word spans (entities, numbers, contacts, toxicity, claims) as arc_utt.tags and
 * arc_word.tag, utterance labels (intent, act, emotion, ...), frame events, and names linked to the list (arc_name).
 * The v1 / NFT2 API is unchanged: pick the constructor with arc_model_kind(dir).
 *
 * Loading: arc_at2_open(dir, &config, ...) picks the components (ASR, tags, names linker, Hindi), the tag heads, the
 * precision, threads, lookahead, mmap or in-memory load, or loads the C parts from memory buffers (see "Load config"
 * below). arc_at2_create(dir, threads, ...) = arc_at2_open with arc_at2_config_default and those threads.
 *
 * Thread safety. An arc_at2 is not thread-safe: make one call at a time on it (transcribe, tag_text, tag_words,
 * set_names, set_hindi, set_lookahead, streams), and at most one arc_at2_stream open on it at a time (a second
 * arc_at2_stream_open fails with ARC_E_STATE, and so do the one-shot calls while a stream is open). For concurrency,
 * open one arc_at2 per thread (or per live stream) — mmapped weights are shared between them by the OS — or serialise
 * calls with your own lock. Distinct arc_at2 handles never share mutable state. Results (arc_result) are independent
 * of the handle once returned and may be read and freed from any thread. Stream callbacks run on the thread that
 * called push / end_turn / finish, inside that call; do not call into the same handle or stream from a callback.
 * Errors: arc_last_error() / arc_last_error_code() on the calling thread (above).
 *
 *   arc_at2* m = arc_at2_create("arc-transcriber-v2", 4, err, sizeof err);
 *   arc_at2_set_names(m, kb, n);
 *   arc_result* r = arc_at2_transcribe(m, pcm, n, NULL);      // needs asr/ (make ARC_ORT=...)
 *   arc_result* t = arc_at2_tag_text(m, "call Jabari Smith", NULL);   // typed text: tags/ only, no ONNX Runtime
 *   const arc_head* h; int nh = arc_utt_heads(r, 0, &h);   // every head of utterance 0 */
enum { ARC_MODEL_UNKNOWN = 0, ARC_MODEL_V1 = 1, ARC_MODEL_NFT2 = 2, ARC_MODEL_AT2 = 3 };
int arc_model_kind(const char* dir);   /* what dir holds: arc_create / arc_nft2_create / arc_at2_create */

typedef struct arc_at2 arc_at2;
/* dir: the v2 folder (tags/ required; asr/ optional: without it, or without ONNX Runtime, only the text and external-
 * words calls work). NULL + message in err on failure. */
arc_at2* arc_at2_create(const char* dir, int threads, char* err, size_t err_len);
void arc_at2_destroy(arc_at2* m);
/* The names list for linking (arc_name records), encoded once; n = 0 clears it. 0 / -1. */
int arc_at2_set_names(arc_at2* m, const arc_name_entry* names, int n);
/* 1: look for the list in all the words, not only in words already tagged as names: every run of 1 to 5 words that sounds
 * like an entry (medicines, conditions, products, part names, legal terms, people ...) is offered to the linker, and a
 * strict rule that gets stricter with the size of the list decides. The transcript is never changed: each arc_name keeps
 * the words as heard (heard, words) beside the entry (entity); state "abstain" = unsure, candidate says what it may be;
 * src "list"; tag "LIST_TERM" when the words are no tagged name. 0 = off, as before. Not called: as the package says (its linker file
 * may turn the search on and carry its own cut-offs; without that mark it is off). Tested with
 * lists up to 3000: above 500 only a whole entry (or alias) links, a part of one comes back as "abstain" with its
 * candidate; above 3000 everything does. 0 / -1. */
int arc_at2_set_names_search(arc_at2* m, int on);
/* 1step Arc Mini, experimental, medicine lists only: finished utterances are also LISTENED to for the names and aliases of
 * arc_at2_set_names' list. A second reading favours them; a whole listed name found there becomes a link (arc_name, src
 * "listen") beside the words as heard, only where these sound like it. The transcript is never changed. state "abstain":
 * a second entry sounds nearly as close (candidate: the closer one) - ask. Live (unfinished) text is not listened to.
 * start / cont: the pull on a name's first token / on each next one (2 and 3 were tested); 0, 0 = off (default: output
 * identical to before). Costs a second transcript decode per finished utterance. Needs the tag layer, not the names
 * linker. Kept until changed. 0 / -1. */
int arc_at2_set_listen(arc_at2* m, float start, float cont);
/* One utterance of 16 kHz mono float PCM: the words, tags, heads and names. opt: names (link to the list, default 1
 * when a list is set), events (frame events, default 1); NULL = defaults. NULL on failure (arc_last_error). */
arc_result* arc_at2_transcribe(arc_at2* m, const float* pcm, size_t n, const arc_options* opt);
/* Typed text (split on spaces): the text path (no audio heads). */
arc_result* arc_at2_tag_text(arc_at2* m, const char* text, const arc_options* opt);
/* Another recogniser's words with the v2 encoder frames H [T, 1024] (H NULL: words only). A 1step Arc Full that reads
 * early encoder layers (tags.json "early") gets only the last layer here, so its sound-event, emotion, style and
 * speaker-change heads run without that branch and are weaker; arc_at2_transcribe and streams use it. (1.8.0) */
arc_result* arc_at2_tag_words(arc_at2* m, const float* H, int T, const arc_ext_word* words, int n, const arc_options* opt);

/* Word times (1.8.3). A streaming recogniser writes a word some time after it is said, so without a correction the starts
 * of 1step Arc Full and Large are late (docs/v2/README.md has the measured figures). A package whose calibration.json
 * has a "word_times" section gets its times corrected in results and streams; a package without it keeps them as they
 * were. The delay depends on the lookahead: one
 * the package has no values for is left as it is. Tags, names and Hindi do not depend on word times. arc_at2_word_times:
 * 1 when the times are corrected with the lookahead in use. */
int arc_at2_word_times(const arc_at2* m);
/* The stretch of sound [*from, *to] (s) that very likely holds words first..last (inclusive) whole, for muting: wider
 * than the words' own times, on into the pauses around them, by margins measured for this model. words: ALL n words of
 * the recording in order, with the times this model reported; audio_s: its length (<= 0: unknown). It can cut into the
 * words next to it, and it is no guarantee: some words are still not covered whole. 0; -1 on a bad argument
 * (ARC_E_ARG) or when the package has no measured margins (ARC_E_UNSUPPORTED): then do not mute by word times. */
int arc_at2_word_cover(const arc_at2* m, const arc_ext_word* words, int n, int first, int last, float audio_s, float* from, float* to);
/* What the tags hear at the end of a clip (1.8.5): "none" = the clip as it is, nothing added. Up to 1.8.4 the tags of 1step
 * Arc Full and Large were read with half a second of silence behind the clip ("silence_0.5s"), which changed their scores,
 * most of all the voice's. A calibration made on scores of one way does not fit the other: compare before using it. NULL
 * when m is NULL or has no speech part. The words of Full and Large are still read with the silence. */
const char* arc_at2_clip_end(const arc_at2* m);

/* One v2 head's read-out for an utterance (heads and labels: docs/v2/tags.md). */
typedef struct {
  const char* head;     /* "ent", "intent2", "emo", "events", ... */
  const char* kind;     /* "word", "wbin", "cls", "soft", "soft_mb", "mbin", "bin", "reg", "frame", "sec", "fbin" */
  int n;                /* columns */
  const char* const* labels;   /* n */
  int rows;             /* 1 (utterance heads), words, encoder frames (80 ms) or seconds (sec) */
  const float* p;       /* [rows, n]: softmax (word, cls, soft) or sigmoid probabilities; reg: values in the label's
                         * units (de-normalised) */
  const char* label;    /* cls: the best label, else NULL */
  float label_p;        /* its probability, else -1 */
} arc_head;
/* The v2 heads of utterance i (valid while r lives): their count, 0 for a v1 / NFT2 result. */
int arc_utt_heads(const arc_result* r, int i, const arc_head** heads);
/* ---------------------------------------------------------------------------------------------------------------
 * Hindi translation (Arc Transcriber v2): an utterance-level English -> Hindi head that reads the model's own states,
 * the per-word re-tokenised ASR pieces and the tag trunk's outputs (CLS, word states, audio states), at the end of
 * an utterance. Two ONNX graphs (c/tools/export_at2_hindi.py); needs libarc built with ARC_ORT. Opt-in: an engine
 * fills arc_utt.hindi only when a Hindi model folder is configured.
 *
 *   arc_at2_hindi_config c; arc_at2_hindi_config_default(&c);   // beam 4, 4 threads, fp32
 *   arc_at2_hindi* h = arc_at2_hindi_create("model/hindi", &c, err, sizeof err);
 *   arc_at2_hindi_input in = {cls, words, n_words, pieces, piece_word, n_pieces, audio, n_audio};
 *   char* hi = arc_at2_hindi_translate(h, &in, 0);   // free(hi)
 * --------------------------------------------------------------------------------------------------------------- */
typedef struct arc_at2_hindi arc_at2_hindi;
typedef struct {
  int beam;              /* 1 greedy, else beam search width (default 4) */
  int threads;           /* ONNX Runtime intra-op threads (default 4) */
  int int8;              /* 1: hindi_step.int8.onnx (8-bit weights); 0: fp32 (default) */
  float len_pen;         /* beam: score / length^len_pen (default 1) */
  int no_repeat_ngram;   /* never repeat an emitted n-gram (default 3; 0 off) */
  int max_len;           /* target tokens at most (default 160; also 3 x max(words, 4) + 10) */
  int num_placeholders;  /* engines: spoken numbers -> placeholder markers, decoded each exactly once and restored as
                          * Hindi-style numbers (digits, lakh / crore) (default 1) */
} arc_at2_hindi_config;
typedef struct {
  const float* cls;        /* [d_trunk] the trunk's CLS state */
  const float* words;      /* [n_words, d_trunk] the trunk's word states */
  int n_words;
  const int* pieces;       /* [n_pieces] ASR SentencePiece ids, each word tokenised alone (arc_at2_word_pieces) */
  const int* piece_word;   /* [n_pieces] the word index of each piece */
  int n_pieces;
  const float* audio;      /* [n_audio, d_trunk] the trunk's audio states (80 ms frames); NULL / 0 on the text path */
  int n_audio;
  /* placeholder markers (arc_at2_hindi_n_markers groups: 4 number markers $ £ € ¥, then 6 entity markers): NULL =
   * unconstrained; else need[g] = 1 if marker g must be emitted (exactly once; the end is banned until all are out)
   * and 0 if it may not be emitted at all */
  const int* need;
} arc_at2_hindi_input;
void arc_at2_hindi_config_default(arc_at2_hindi_config* c);
arc_at2_hindi* arc_at2_hindi_create(const char* dir, const arc_at2_hindi_config* c, char* err, size_t err_len);
void arc_at2_hindi_free(arc_at2_hindi* h);
/* Target ids (pruned vocabulary, no EOS); beam <= 0: the config's. Returns the count (only cap written), -1 on error. */
int arc_at2_hindi_translate_ids(arc_at2_hindi* h, const arc_at2_hindi_input* in, int beam, int* out, int cap);
/* The Hindi text (UTF-8, malloc'd: free()), NULL on error (arc_last_error). */
char* arc_at2_hindi_translate(arc_at2_hindi* h, const arc_at2_hindi_input* in, int beam);
/* Target ids -> text (NLLB pieces, U+2581 = space); malloc'd (free()). */
char* arc_at2_hindi_decode(const arc_at2_hindi* h, const int* ids, int n);
/* The marker groups (10) and, for decoded ids, the text with number marker k replaced by num_text[k] (k < n_num;
 * other markers dropped), spaces before Hindi / Latin punctuation removed; n_num = 0: the ids without markers.
 * malloc'd (free()). */
int arc_at2_hindi_n_markers(const arc_at2_hindi* h);
char* arc_at2_hindi_restore(const arc_at2_hindi* h, const int* ids, int n, const char* const* num_text, int n_num);
/* The utterance in Hindi, filled at the utterance's end by an engine with a Hindi model configured, else NULL. Valid
 * until arc_result_free. (A function rather than an arc_utt field, so the ABI stays 2.) */
const char* arc_utt_hindi(const arc_result* r, int i);
/* Why arc_utt_hindi is NULL although Hindi is on: "numbers_differ" (the Hindi did not have the numbers of the English),
 * "too_many_numbers" (more than four in a stretch that cannot be cut); NULL otherwise. Valid until arc_result_free. */
const char* arc_utt_hindi_why(const arc_result* r, int i);

/* Opt-in extras of an arc_at2 engine (all off by default).
 * arc_at2_set_hindi: on = load <v2 dir>/hindi (c: NULL = arc_at2_hindi_config_default) and translate every final
 * utterance of arc_at2_transcribe / arc_at2_tag_words / arc_at2_tag_text (arc_utt_hindi); off = unload. 0 / -1 (err).
 * arc_at2_keep_trunk: keep the tag trunk's output rows in each result (arc_utt_trunk). */
int arc_at2_set_hindi(arc_at2* m, int on, const arc_at2_hindi_config* c, char* err, size_t err_len);
void arc_at2_keep_trunk(arc_at2* m, int on);
/* Heads that are read from the sound alone. By default the tag layer reads every head from the sound and the heard words together; for the
 * heads named here a second pass of the tag layer runs without the words (the encoder is not run again) and its answer replaces the first
 * one. heads NULL or n 0: off (the default), no second pass. Only utterances that have both sound and words are affected. 0, or -1 with
 * ARC_E_ARG for an unknown head or one that belongs to words. Not while a stream is open. */
int arc_at2_set_sound_only(arc_at2* m, const char* const* heads, int n);

/* Seconds of voiced sound in 16 kHz mono audio: 20 ms steps within 30 dB of the clip's loud level (95th percentile), above -55 dBFS and
 * repeating at a pitch of 60 to 400 Hz. Silence and steady noise give 0; mains hum, singing and instruments can count as voiced, so use it
 * together with "words were heard". marks (may be NULL): one byte per step, n / 320 of them. No model is needed. -1: out of memory. */
float arc_voiced_seconds(const float* pcm, size_t n, unsigned char* marks);

/* The tag layer's word-channel pieces of words (each word tokenised alone), for a Hindi head run in the
 * host; *pieces / *piece_word malloc'd (arc_free_ints). Returns the piece count, -1 on error. */
int arc_at2_word_pieces(arc_at2* m, const char* const* words, int nw, int** pieces, int** piece_word, int* n_words);
void arc_free_ints(int* p);
/* Calibration (c/docs/at2_calibration.md): when the v2 folder holds calibration.json (or tags/calibration.json), every
 * result uses it: probabilities are temperature-scaled (arc_head.p, span and name p, arc_utt_word_tag_p), word tags need
 * their calibrated p at or above the head's threshold, heads the file switches off never fire (toxicity in the v2
 * release); with arc_at2_config.abstain = 1, arc_utt.intent / act are also left empty when the label's calibrated p is
 * below its threshold (off by default: on the test set abstaining cost act / intent2 macro-F1).
 * arc_at2_set_calibration(m, 0) gives the raw model (exactly the output without the file); returns 1 when calibration is
 * in use after the call, 0 when not (no file, or off), -1 on error. arc_at2_calibration: the same, without changing it. */
int arc_at2_set_calibration(arc_at2* m, int on);
int arc_at2_calibration(const arc_at2* m);
/* Per head k of utterance i (the order of arc_utt_heads): the uncalibrated probabilities [rows, n] (= arc_head.p when
 * not calibrated), the n decision thresholds on arc_head.p's scale (> 1: never fires; NULL: no rule, i.e. argmax / 0.5),
 * and whether the head's label is shown (0: abstain, or hidden by the live display policy). Valid while r lives. */
const float* arc_utt_head_raw(const arc_result* r, int i, int k);
const float* arc_utt_head_thresholds(const arc_result* r, int i, int k);
int arc_utt_head_shown(const arc_result* r, int i, int k);
/* The calibrated probability of word w's tag (arc_word.tag) in utterance i, -1 when the word has no tag. */
float arc_utt_word_tag_p(const arc_result* r, int i, int w);
/* The ASR lookahead: "70,1" (160 ms chunks) or "70,6" (560 ms); NULL = asr/config.json's default_lookahead. Takes
 * effect at the next arc_at2_transcribe (the ASR is reopened). 0 / -1. */
int arc_at2_set_lookahead(arc_at2* m, const char* lookahead);
/* The tag trunk's output for utterance i (after its final LayerNorm; the Hindi head's input): rows [1 + T + W, D] =
 * CLS, T audio frames (80 ms, H[:T_audio]), W words. Returns D, or 0 when not kept (valid until arc_result_free). */
int arc_utt_trunk(const arc_result* r, int i, const float** rows, int* T, int* W);

/* ---------------------------------------------------------------------------------------------------------------
 * Live streaming with Arc Transcriber v2 (needs asr/ and ONNX Runtime): one continuous audio stream in any chunk size;
 * the cache-aware ASR runs chunk by chunk as audio arrives (lookahead "70,6" = 560 ms chunks, "70,1" = 160 ms), an
 * utterance closes after endpoint_ms without a new word (or max_utt_s, or arc_at2_stream_end_turn / _finish), and
 * each closed utterance goes through the tag layer, the names linker and (arc_at2_set_hindi on) the Hindi head.
 *
 *   arc_at2_stream_config c = {.lookahead = "70,6", .hindi = ARC_AT2_HINDI_FINAL, .on_output = cb, .user = u};
 *   arc_at2_stream* s = arc_at2_stream_open(m, &c);
 *   arc_at2_stream_push(s, pcm, n);   // as audio arrives (16 kHz mono float); callbacks come from inside
 *   arc_at2_stream_finish(s);         // tail pad, last chunk, last FINAL
 *   arc_at2_stream_close(s);
 *
 * Records: PARTIAL (the open utterance's words so far; RNNT words are not revised, only the last word can still grow),
 * LIVE (every live_every_s of audio while an utterance is open, when hindi = LIVE or live_tags: provisional tags on the
 * words so far and, hindi = LIVE, a greedy re-translation with a local-agreement-2 stable prefix; 1step Arc Mini sends LIVE
 * for hindi = LIVE only, right after a PARTIAL whose words changed, at most once a second within an utterance), FINAL (the
 * utterance's arc_result: words with times, tags, heads, names, and arc_utt_hindi), TAGS (tags_every_ms: the tag layer and
 * linker on the open utterance's words and streamed frames so far, with per-word stability; the heads stay tentative
 * until the FINAL, which is computed as before). Times are stream seconds.
 * TAGS and LIVE records go through a display policy unless raw_partial_tags: a word's tag shows only at or above its
 * calibrated threshold; a shown label changes only when another beats its probability by hold_margin for hold_updates
 * consecutive updates (and a shown tag goes back to none only below threshold - hold_margin); a word ending commit_s or
 * more behind the live edge locks until the FINAL; the utterance labels (intent2, act, emo, subject) stay hidden
 * (arc_utt_head_shown 0, arc_utt.intent / act empty) until utt_min_words words or a utt_pause_s pause, then change
 * with the same hysteresis. The FINAL is never held back: it is the utterance's own read-out.
 * --------------------------------------------------------------------------------------------------------------- */
typedef struct arc_at2_stream arc_at2_stream;
enum { ARC_AT2_HINDI_OFF = 0, ARC_AT2_HINDI_FINAL = 1, ARC_AT2_HINDI_LIVE = 2 };
enum { ARC_AT2_OUT_PARTIAL = 1, ARC_AT2_OUT_LIVE = 2, ARC_AT2_OUT_FINAL = 3, ARC_AT2_OUT_TAGS = 4 };
typedef struct {
  int kind;                    /* ARC_AT2_OUT_* */
  int id;                      /* utterance number, from 0 */
  float start, end;            /* first word's start, last word's end (s) */
  const char* text;            /* the words joined by one space */
  const arc_ext_word* words;   /* n_words, stream times */
  int n_words;
  const arc_result* r;         /* FINAL: the utterance; LIVE: provisional tags on the words so far (NULL when off) */
  const char* hindi;           /* LIVE: the latest re-translation; FINAL: the final translation (NULL: none) */
  const char* hindi_stable;    /* LIVE: the committed prefix (local agreement of two consecutive updates); FINAL: = hindi */
  float audio_s;               /* audio pushed so far (s) */
  float ms;                    /* FINAL / LIVE / TAGS: wall ms of the tag layer + linker (+ Hindi) for this record */
  const unsigned char* stable; /* TAGS: per word, 1 once its displayed tag (arc_word.tag, none included) is locked
                                * (commit_s behind the live edge) or settled (shown 2+ updates, no challenger); with
                                * raw_partial_tags: the same label for 2 consecutive updates or >= 1 s behind the live
                                * edge; else NULL */
} arc_at2_stream_out;
typedef struct {
  const char* lookahead;       /* "70,6" (default) or "70,1"; a change reopens the ASR (seconds) */
  int endpoint_ms;             /* silence (no new word) that closes an utterance; default 640 */
  float max_utt_s;             /* an utterance longer than this is closed; default 25 */
  int hindi;                   /* ARC_AT2_HINDI_*: needs arc_at2_set_hindi on (else off) */
  int hindi_beam;              /* FINAL translation beam; 0 = the Hindi config's */
  float live_every_s;          /* LIVE period in audio seconds; default 1.0 */
  int live_tags;               /* LIVE records with tags even when hindi is not LIVE */
  int tags_every_ms;           /* TAGS records (tags, names, heads on the open utterance): at most every this many ms of
                                * audio, when new encoder frames came in; 0 = auto (every chunk at 70,6, 400 ms at 70,1),
                                * < 0 = off */
  int no_names, no_events;     /* skip the names linker / frame events */
  void (*on_output)(const arc_at2_stream_out* out, void* user);
  void* user;
  /* the TAGS / LIVE display policy (above); 0 = the model folder's calibration.json "stream" values, else built-in
   * defaults; a negative value = 0 (commit_s < 0: never lock; hold_updates < 0: 1) */
  int raw_partial_tags;        /* 1: TAGS / LIVE records as the model reads them, no display policy */
  float hold_margin;           /* m */
  int hold_updates;            /* k */
  float commit_s;              /* L */
  int utt_min_words;           /* N */
  float utt_pause_s;
  int first_show;              /* 1: a word's first above-threshold tag shows at once (the hold applies to later
                                * changes); 2: at once only when its p clears the threshold by hold_margin; -1: no;
                                * 0: default */
} arc_at2_stream_config;
arc_at2_stream* arc_at2_stream_open(arc_at2* m, const arc_at2_stream_config* c);   /* NULL on failure (arc_last_error) */
int arc_at2_stream_push(arc_at2_stream* s, const float* pcm, size_t n);             /* 0 / -1 */
int arc_at2_stream_end_turn(arc_at2_stream* s);   /* close the open utterance now (FINAL); 0 / -1 */
int arc_at2_stream_finish(arc_at2_stream* s);     /* end of audio: tail pad, last chunk, last FINAL; 0 / -1 */
void arc_at2_stream_close(arc_at2_stream* s);
/* wall seconds spent inside push / end_turn / finish so far, and audio seconds pushed (real-time factor = ratio) */
void arc_at2_stream_stats(const arc_at2_stream* s, double* compute_s, double* audio_s);

/* ---------------------------------------------------------------------------------------------------------------
 * Load config (arc_at2_open). Initialise with arc_at2_config_default, then change what you need:
 *
 *   arc_at2_config c; arc_at2_config_default(&c);
 *   c.components = ARC_AT2_ASR | ARC_AT2_TAGS;          // transcript + tags, no names linker, no Hindi
 *   const char* heads[] = {"ent", "intent2"}; c.heads = heads; c.n_heads = 2;   // only these heads are computed
 *   arc_at2* m = arc_at2_open("arc-transcriber-v2", &c, err, sizeof err);
 *
 * components: ARC_AT2_* bits; ARC_AT2_COMPONENTS_DEFAULT (0) = tags + linker, and the ASR opened on first use when the
 * folder has asr/ and libarc has ONNX Runtime (arc_at2_create's behaviour). A component you name is loaded now, and a
 * failure to load it fails arc_at2_open (ARC_AT2_ASR without ONNX Runtime: ARC_E_UNSUPPORTED). ARC_AT2_LINKER and
 * ARC_AT2_HINDI need ARC_AT2_TAGS. ASR alone gives words, times and text with no tags. A call that needs a component
 * left out fails with ARC_E_STATE.
 *
 * heads / n_heads: the tag heads to report and compute (names as arc_at2_head_desc gives them: "ent", "num",
 * "intent2", "emo", "events", ...); NULL / 0 = all. A head left out is not computed (its projection is skipped) and is
 * absent from arc_utt_heads, arc_utt.tags, arc_utt.intent / act and the events. The trunk itself always runs. The names
 * linker reads "ent" and the Hindi number placeholders read "num": those are computed when needed but reported only if
 * listed. An unknown name fails with ARC_E_ARG and lists the model's heads.
 *
 * precision: where a component ships both an 8-bit and a float file, which one to load (the other is used when only
 * one exists): today that is the Hindi step graph (hindi_step.onnx / hindi_step.int8.onnx). AUTO = float when present.
 * The int8 bundle's ASR encoder and tag weights are 8-bit as shipped; arc_at2_model_info says what was loaded.
 *
 * load: ARC_AT2_LOAD_MMAP (default) maps libarc's weight files (tags/, linker): pages load on first touch and are shared
 * between handles and processes; ARC_AT2_LOAD_READ reads them into private memory at open (no file stays mapped; slower
 * open, steady latency afterwards). ONNX Runtime loads the ASR and Hindi graphs its own way in both modes.
 *
 * blobs / n_blobs: files served from memory instead of the folder, by path relative to it ("MANIFEST.json",
 * "tags/tags.json", "tags/tags.safetensors", "tags/tokenizer.model", "tags/linker.safetensors"). Weights are used in
 * place (zero copy): the buffers must stay valid and unchanged until arc_at2_destroy. dir may be NULL when every file
 * needed is a blob; files not in the table are read from dir. ASR and Hindi cannot load from blobs (ARC_E_UNSUPPORTED).
 *
 * Versions: when the folder (or a blob) has MANIFEST.json, its "min_libarc" is checked against ARC_VERSION at open: an
 * older libarc fails with ARC_E_VERSION and says which version it needs. A bundle without a manifest, or without the
 * field, loads as before (model_version "unknown").
 * --------------------------------------------------------------------------------------------------------------- */
#define ARC_AT2_ASR 1      /* asr/: the streaming RNNT (ONNX Runtime): arc_at2_transcribe, arc_at2_stream_* */
#define ARC_AT2_TAGS 2     /* tags/: the tag layer (libarc C): every head, arc_at2_tag_text / _tag_words */
#define ARC_AT2_LINKER 4   /* tags/linker_q4.safetensors or tags/linker.safetensors: names linked to arc_at2_set_names' list (the first one that is there; a damaged one is not replaced by the other) */
#define ARC_AT2_HINDI 8    /* hindi/: the Hindi line (ONNX Runtime), arc_utt_hindi */
#define ARC_AT2_COMPONENTS_DEFAULT 0
enum { ARC_AT2_PRECISION_AUTO = 0, ARC_AT2_PRECISION_INT8 = 1, ARC_AT2_PRECISION_FP32 = 2 };
enum { ARC_AT2_LOAD_MMAP = 0, ARC_AT2_LOAD_READ = 1 };
typedef struct {
  const char* path;     /* relative to the model folder, '/' separated: "tags/tags.safetensors" */
  const void* data;
  size_t size;
} arc_at2_blob;
typedef struct {
  int components;              /* ARC_AT2_* bits, or ARC_AT2_COMPONENTS_DEFAULT */
  const char* const* heads;    /* tag heads to compute and report; NULL / 0 = all */
  int n_heads;
  int precision;               /* ARC_AT2_PRECISION_* */
  int threads;                 /* libarc's pool and ONNX Runtime intra-op threads; 0 = 4 */
  const char* lookahead;       /* ASR: "70,1" (160 ms chunks) or "70,6" (560 ms); NULL = asr/config.json's default
                                * (streams default to "70,6" when neither this nor the stream config names one) */
  int hindi_beam;              /* Hindi beam width; 0 = 4; 1 = greedy */
  int hindi_num_placeholders;  /* spoken numbers kept exact through Hindi (markers); -1 = default (on), 0 off, 1 on */
  int load;                    /* ARC_AT2_LOAD_* */
  const arc_at2_blob* blobs;   /* files from memory (above); NULL / 0 = none */
  int n_blobs;
  int calibration;             /* calibration.json (or tags/calibration.json, or a blob): 0 = use it when present
                                * (default), 1 = require it (ARC_E_MODEL when absent), -1 = the raw model */
  int abstain;                 /* 1: arc_utt.intent / act and arc_utt_head_shown abstain when a cls / soft label's
                                * calibrated p is below its threshold; 0 (default): finals always carry the best label
                                * (the live display policy still uses the thresholds for its chips) */
} arc_at2_config;
void arc_at2_config_default(arc_at2_config* c);
/* NULL c = defaults. NULL + message (err, arc_last_error) + arc_last_error_code on failure. */
arc_at2* arc_at2_open(const char* dir, const arc_at2_config* c, char* err, size_t err_len);

/* What an arc_at2 has loaded. Strings live as long as the handle. 0 / -1. */
typedef struct {
  const char* dir;             /* the folder, NULL when opened from blobs only */
  const char* name;            /* MANIFEST.json "name", "" when absent */
  const char* model_version;   /* MANIFEST.json "model_version", "unknown" when absent */
  const char* min_libarc;      /* MANIFEST.json "min_libarc", "" when absent */
  const char* libarc_version;  /* ARC_VERSION of this library */
  int components;              /* ARC_AT2_* loaded now */
  int asr_on_first_use;        /* 1: default components and the ASR not opened yet (it opens at the first audio call) */
  const char* lookahead;       /* the ASR lookahead set ("default" = asr/config.json's) */
  int hindi_int8;              /* 1 / 0: the Hindi step graph loaded is 8-bit / float; -1 no Hindi */
  int load;                    /* ARC_AT2_LOAD_* */
  int threads;
  int n_heads;                 /* tag heads in the model */
  int n_heads_on;              /* reported (arc_at2_config.heads) */
  const char* backend;         /* "onnxruntime 1.23.2", or "none" (text tagging only) */
} arc_at2_info;
int arc_at2_model_info(const arc_at2* m, arc_at2_info* out);

/* The model's tag heads (all of them, whether enabled or not), for catalogues and UIs. */
typedef struct {
  const char* name;            /* "ent" */
  const char* kind;            /* as arc_head.kind */
  int n;                       /* labels */
  const char* const* labels;
  int enabled;                 /* reported (in arc_at2_config.heads, or all) */
  int computed;                /* computed (enabled, or needed by the linker / Hindi) */
} arc_at2_head_info;
int arc_at2_n_heads(const arc_at2* m);   /* 0 when the tag layer is not loaded */
int arc_at2_head_desc(const arc_at2* m, int i, arc_at2_head_info* out);   /* 0 / -1 */

#ifdef __cplusplus
}
#endif
#endif
