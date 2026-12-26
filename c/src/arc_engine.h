/* libarc internals shared by arc_api.c (transcript) and arc_engine.c (trunk, heads, readout, results).
 * Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE. */
#ifndef ARC_ENGINE_H
#define ARC_ENGINE_H

#include "arc.h"
#include "arc_base.h"
#include "arc_store.h"
#include "arc_moon.h"
#include "arc_text.h"
#include "arc_tok.h"
#include "arc_align.h"

typedef struct arc_trunk arc_trunk;   /* arc_trunk.c */

/* A word of the transcript with its time (align.py) and inline tag (tagdec.annotate). */
typedef struct {
  char* w;
  double start, end;
  int tag;          /* tag id 32600.. or -1 */
  int tag_begin;
  /* NFT2 read-outs (zero: none) */
  int has_conf;
  float conf;
  const char* disfl;   /* static */
  int n_alts;
  char** alts;         /* malloc'd */
  float* alt_p;
  const char* tag_name;   /* a tag by name (v2 labels, owned elsewhere), in place of tag; NULL: none */
} arc_wordb;

typedef struct {
  int f0, f1;
  float start, end;
  arc_wordb* aw;    /* aligned words (when asked for) */
  int n_aw;
  char* text;
  arc_span* spans;
  int n_spans;
  char** words;
  int n_words;
  float dd, cc, dir_head;   /* -1: not computed */
  const char* intent;
  float intent_p;
  const char* act;
  float act_p;
  char* decoder_text;  /* NFT2: the Arc decoder's text (malloc'd) */
  int directed;        /* NFT2: directed_head >= the threshold (1 / 0), -1: not computed */
  int n_alts;          /* the final decode's distinct beams (arc_utt.alts) */
  char** alts;
  float* alt_scores;
  /* NFT2 read-outs */
  int has_post;        /* conf / clean_text / quantities filled */
  float conf;
  char* clean_text;
  struct arc_qty* qty;
  int n_qty;
  int n_dropped;
  float leak;          /* playback leak, -1: none */
  int playback;
  char* tagger_json;
  const char* speaker;   /* the diarization turn it overlaps most (in the result's arena), or NULL */
  char* hindi;           /* Arc Transcriber v2: the utterance in Hindi (malloc'd; arc_at2_hindi_translate), or NULL */
} arc_utt_build;
/* frees an utterance build's NFT2 read-outs and its words' (arc_result_finish / streams) */
void arc_utt_post_free(arc_utt_build* u);

/* A simple arena: everything a result points at lives in one, freed together. */
typedef struct arc_arena arc_arena;
arc_arena* arc_arena_new(void);
void* arc_arena_alloc(arc_arena* a, size_t n);   /* zeroed, 16-byte aligned */
char* arc_arena_strdup(arc_arena* a, const char* s);
void arc_arena_free(arc_arena* a);

typedef struct {
  int n;
  const arc_head* h;   /* in the result's arena */
  const float* trunk;  /* [1 + T + W, D] the tag trunk's rows after its final norm (arc_at2_keep_trunk), or NULL */
  int T, W, D;
  const float* const* raw;    /* per head (parallel to h): the uncalibrated probabilities, or NULL (h[k].p is raw) */
  const float* const* thr;    /* per head: n decision thresholds on h[k].p's scale (> 1: never), or NULL */
  const unsigned char* shown; /* per head: 0 = abstain / hidden (cls, soft), else 1; NULL: all shown */
  const float* word_p;        /* per word: the calibrated p of its tag, -1: no tag; NULL: none */
  int n_word_p;
  const char* hindi_why;      /* why there is no Hindi (arc_utt_hindi_why), or NULL */
  const int* hindi_num;       /* the numbers in the Hindi: byte ranges [a, b) */
  int n_hindi_num;
  int hindi_open;             /* > 0: from byte hindi_open - 1 on, the Hindi hangs on a number that is still being said */
} arc_utt_heads_b;

typedef struct {
  arc_utt_build* u;
  int n;
  arc_event* ev;
  int n_ev, cap_ev;
  arc_arena* arena;
  arc_name* names;       /* in the arena */
  int n_names;
  arc_number* numbers;   /* in the arena */
  int n_numbers;
  arc_date* dates;       /* in the arena, one per number (year = month = day = 0: none), or NULL */
  int has_speakers;      /* the trunk ran and these weights have a speaker read-out */
  arc_speaker* speakers; /* in the arena (engine.py speaker_summary) */
  int n_speakers;
  arc_speaker_turn* turns;   /* in the arena (engine.py diarization) */
  int n_turns;
  arc_utt_heads_b* heads;    /* Arc Transcriber v2: per utterance, in the arena, or NULL */
} arc_result_build;

arc_result_build* arc_result_new(int n_utts);
/* Packs the build into one arc_result (frees the build). */
arc_result* arc_result_finish(arc_result_build* b, float audio_s, float wall_ms);
const arc_utt_heads_b* arc_result_heads(const arc_result* r);   /* v2 heads per utterance, or NULL */
void arc_result_add_event(arc_result_build* b, const char* label, float start, float end, float p);

struct arc_engine {
  char* dir;
  arc_json* cfg;
  arc_moon* moon;
  arc_tok* tok;
  /* transcript settings (config.json "transcription") */
  arc_seg_cfg seg;
  double pad_s, tokens_per_s, len_mult;
  int loop_guard, beams;
  int n_off, off_id[64];
  float off_val[64];
  int n_sup, sup[200];
  arc_moon_procs procs;
  arc_lm* lm;            /* arc_set_lm: owned, freed by arc_destroy; procs.lm points to it */
  /* the encoder states of the last decoded segment, for arc_score on the same samples */
  float* enc_H;
  int enc_T;
  uint64_t enc_key;
  /* context */
  char** ctx_kb;
  char** ctx_ty;
  int ctx_n;
  char* ctx_dom;
  char* ctx_prev;
  int auto_prev, has_ctx;
  /* name bias (bias.py Trie over bias_forms(names)) */
  int nb_seq, *nb_off, *nb_ids;
  float* nb_w;
  int nb_maxlen;
  int nb_refund;   /* arc_set_bias_whole: only whole phrases gain */
  float nb_start, nb_cont;   /* bias strength (arc_set_bias_strength; 0 = bias.py DEFAULT 2.0 / 1.5) */
  arc_moon_bias bias;
  struct {
    double s, e;
    char* text;
  } hist[64];
  int n_hist;
  arc_align_cfg align;
  /* trunk, heads, ontology (arc_engine.c) */
  arc_trunk* trunk;
  /* backbone variants (0 / NULL for Arc Mini) */
  const char* aux_file;   /* the device-directed / event heads' file ("heads.safetensors"; NFT2: adapters.safetensors) */
  int word_external;      /* the transcript's words are an external recogniser's (NFT2's RNNT): word channel and
                           * pointer src 0, name_policy "external" */
  int space_names;        /* arc_space engine rules: decoder-only name types through an existing mention row
                           * (DEC_FALLBACK) and the generic-word guard */
  double len_base;        /* transcription len_base (4) */
};

arc_engine* arc_engine_create_nft2(const char* dir, int threads);   /* arc_api.c; NULL + arc_seterr */
/* arc_api.c, for streams: the final decode of one segment (as arc_transcribe), a greedy read of encoder states,
 * and the auto_prev history */
int arc_decode_segment(arc_engine* e, const float* seg, int n_in, double t_now, int beams, int bias, int words,
                       double t0, arc_utt_build* u);
int arc_decode_states(arc_engine* e, const float* H, int T, int n_samples, double t_now, int bias, arc_utt_build* u);
void arc_hist_add(arc_engine* e, double start, double end, const char* text);

/* Per-stage outputs for parity checks (scripts/check_parity.py): pooled features [N, 640], tapped features
 * [N, 640], event probabilities [N, 50], and each query's per-frame probabilities over its shipped columns. */
typedef struct {
  int N;
  float *X, *XT, *ev;
  int nq;
  struct {
    const char* q;
    int ncols;
    float* p;   /* [N, ncols] */
    const char** ids;   /* the columns' tag ids (owned by the engine; the array by the stages) */
  } fr[9];
} arc_stages;
int arc_engine_stages(arc_engine* e, const float* pcm, size_t n, const char* domain, arc_stages* out);
void arc_stages_free(arc_stages* s);

/* A weight matrix [O, K] of a store: packed 4-bit used in place, else float32 (0 / -1). */
int arc_w_load(arc_store* s, const char* name, int64_t n, arc_w* w);
/* y[T, O] = x[T, K] W^T + b */
void arc_w_linear(arc_pool* p, const float* x, int T, int K, const arc_w* w, int O, const float* b, float* y);

int arc_engine_load_trunk(arc_engine* e, const char* dir);
/* The names list for linking (arc_set_names). */
int arc_engine_set_names(arc_engine* e, const arc_name_entry* names, int n);
void arc_engine_set_pool(arc_engine* e, arc_pool* p);
void arc_engine_free_trunk(arc_engine* e);
/* Features over the whole clip, the trunk, the utterance readout and events into R. */
int arc_engine_run(arc_engine* e, const float* pcm, size_t n, const arc_options* o, arc_result_build* R);
/* The same from pooled 10 Hz features computed elsewhere (another backbone): X [N, 640] for the trunk (float16-
 * rounded), Xe [N, 640] for the device-directed and event heads, XT [Nt, 640] the tapped features (NULL: no
 * events). */
int arc_engine_run_feats(arc_engine* e, const float* X, const float* Xe, const float* XT, int N, int Nt,
                         const arc_options* o, arc_result_build* R);

/* For arc_link.c: tag ontology and head access. */
int arc_engine_tag_index(arc_engine* e, const char* id);   /* -1 if absent */
const char* arc_engine_tag_name(arc_engine* e, int i);
const char* arc_engine_tag_group(arc_engine* e, int i);    /* its exclusive group, or NULL */
const float* arc_engine_tag_key(arc_engine* e, int i);     /* the tag head's key [512] */
/* span_in probabilities (Readout.probs) over rows H [T, 512]: [T, ncols] (arc_free it); cols: the tag indices */
float* arc_engine_span_probs(arc_engine* e, const float* H, int T, int dom, int* ncols, const int** cols);

#include "arc_link.h"
/* The WordStore from the transcript's aligned words; arc_link_run reads names and numbers into R. */
void arc_wstore_init(arc_wstore* ws, const arc_result_build* R);
void arc_wstore_free(arc_wstore* ws);
int arc_link_run(arc_link* l, const arc_link_ctx* c, const arc_wstore* ws, arc_result_build* R);

/* Streaming read-out (arc_engine.c): encoder frames in, 10 Hz frames, events and trunk utterances out, the same
 * per-frame computations as arc_engine_run. fn gets each trunk frame (frame) and each event that ended (event). */
typedef struct {
  float start, end;
  float p[512];          /* utterance probabilities over the trunk's utt columns, at the last speech frame */
} arc_live_utt;
typedef void (*arc_live_fn)(void* user, const arc_frame* frame, const arc_event* event);
typedef struct arc_live arc_live;
/* delay: the read-out delay in 100 ms frames (one of the trained ones, config delays_s; -1: 3). events: 1 the event
 * head, -1 also every column of arc_frames_compute in each frame (frame.labels / p) */
arc_live* arc_live_new(arc_engine* e, const char* domain, int trunk, int events, int delay, arc_live_fn fn, void* user);
/* pauses so far (an utterance of the read-out reached its first non-speech frame) and the open utterance's frames */
long arc_live_pauses(const arc_live* L);
int arc_live_open(const arc_live* L, long* f0, long* f1);
void arc_live_free(arc_live* L);
int arc_live_tap(arc_live* L);   /* the encoder layer whose input the event head reads */
/* encoder frames [n, 320] and tap frames; final: the stream has ended (flush) */
int arc_live_push(arc_live* L, const float* H, long n, const float* tap, long n_tap, int final);
long arc_live_frames(const arc_live* L);         /* 10 Hz feature frames complete */
long arc_live_trunk_frames(const arc_live* L);   /* trunk frames read out */
/* the device-directed head over frames [a, b): its probability, -2 while frames are missing, -1 none */
float arc_live_directed(arc_live* L, long a, long b);
/* tags of the trunk utterance overlapping [start, end) most into u (dd, cc, intent, act); *settled 1 when final */
int arc_live_tags(arc_live* L, float start, float end, arc_utt_build* u, int* settled);
/* the speakers so far into arena a (engine.py speaker_summary; the diarization turns, the open one included): 0, or -1
 * (no speaker read-out) */
int arc_live_speakers(arc_live* L, arc_arena* a, const arc_speaker** sp, int* nsp, const arc_speaker_turn** tu, int* ntu);
/* the turn overlapping [start, end) most (arc_transcriber output.py lines_of), or NULL */
const char* arc_turn_speaker(const arc_speaker_turn* tu, int n, double start, double end);

#endif
