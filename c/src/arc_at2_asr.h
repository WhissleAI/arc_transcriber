/* Arc Transcriber v2 ASR in libarc: the cache-aware streaming FastConformer RNNT (24 layers, d 1024, 128 mels) run
 * chunk by chunk through the NFT2 encoder backend (arc_nft2_be.h, ONNX Runtime), with libarc's own log-mel front end,
 * chunking and greedy RNNT. What it gives the tag and Hindi parts is fixed in c/docs/at2_contract.md.
 * Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE. */
#ifndef ARC_AT2_ASR_H
#define ARC_AT2_ASR_H

#include <stddef.h>

typedef struct arc_at2_asr arc_at2_asr;

typedef struct {
  char* text;        /* UTF-8, the word-start mark removed */
  int p0, p1;        /* its pieces [p0, p1) in arc_at2_hyp.ids */
  float start, end;  /* seconds: frames[p0] * 0.08, (frames[p1 - 1] + 1) * 0.08 */
} arc_at2_word;

typedef struct {
  int T, d_model;    /* encoder frames (80 ms each) and their width */
  float* H;          /* [T, d_model], time-major: the streamed final encoder output (the tag layer's enc); T includes
                        the frames of the tail padding (config tail_pad_s). The frames of the chunk in which the clip ends
                        (up to T_audio) are read without that padding: the words were read with it, before */
  int n_early;       /* early encoder layers kept (arc_at2_asr_early), 0 for models without them */
  float* E;          /* [T, n_early * d_model]: those layers' outputs, frame for frame with H; NULL when n_early is 0 */
  int T_audio;       /* the frames covering the clip: the full-sequence encoder length; H[:T_audio] is the tag input */
  float duration;    /* seconds of input audio (word times are clamped to it) */
  int n_mel, n_mels;
  float* mel;        /* [n_mel, n_mels]: the log-mel frames the encoder saw */
  int n_tok;
  int* ids;          /* [n_tok] greedy RNNT piece ids */
  int* frames;       /* [n_tok] encoder frame of each piece */
  float* logp;       /* [n_tok] log softmax of each emitted piece */
  int n_words;
  arc_at2_word* words;
  char* text;        /* the words joined by one space */
  int n_chunks;
} arc_at2_hyp;

/* dir: the asr/ model folder (config.json, encoder.weights, encoder_*.onnx, decoder.onnx, joint_enc.onnx,
 * joint_net.onnx, frontend.npz, tokens.txt). lookahead: "70,1", "70,6", or NULL for config.json's default_lookahead.
 * threads: encoder intra-op threads. NULL + message in err on failure. */
arc_at2_asr* arc_at2_asr_create(const char* dir, const char* lookahead, int threads, char* err, size_t err_len);
void arc_at2_asr_destroy(arc_at2_asr* a);

/* One utterance: 16 kHz mono float PCM -> the hypothesis (arc_at2_hyp_free it). NULL + arc_geterr() on failure.
 * The audio, plus tail_pad_s of silence, is fed chunk by chunk exactly as a live stream would be (first chunk, then
 * pre-encode cache + new frames, layer caches carried over); the front end runs over the whole clip first. */
arc_at2_hyp* arc_at2_asr_run(arc_at2_asr* a, const float* pcm, size_t n);
void arc_at2_hyp_free(arc_at2_hyp* h);

/* the model's piece strings (UTF-8, word start = U+2581) */
int arc_at2_asr_vocab(const arc_at2_asr* a);
const char* arc_at2_asr_piece(const arc_at2_asr* a, int id);
const char* arc_at2_asr_lookahead(const arc_at2_asr* a);   /* the opened lookahead, "70,1" ... */
/* chunk geometry of the opened lookahead (mel frames) */
void arc_at2_asr_geometry(const arc_at2_asr* a, int* first, int* shift, int* pre, int* d_model, int* n_mels);

/* the early encoder layers (0-based layer numbers) the model folder exports next to the last one (config.json
 * "early_layers"); returns their count, 0 for none */
int arc_at2_asr_early(const arc_at2_asr* a, const int** layers);

/* Live streaming over one continuous audio stream (no per-utterance reset): audio in any chunk size, the log-mel front
 * end computed incrementally (a frame once its 512-sample window is in), full encoder chunks run as soon as their mel
 * frames are in, greedy RNNT over each chunk's new frames. arc_at2_asr_stream_finish appends tail_pad_s of silence and
 * runs the short last chunk, so a finished stream of one clip gives exactly arc_at2_asr_run's tokens and H
 * (with the last frames read without the silence, as there).
 * Frame / token indices are absolute (from the stream start); arc_at2_asr_stream_trim drops what callers no longer
 * need (H before a frame, tokens before an index), so memory stays bounded in long sessions. */
typedef struct arc_at2_asr_stream arc_at2_asr_stream;
arc_at2_asr_stream* arc_at2_asr_stream_open(arc_at2_asr* a);
void arc_at2_asr_stream_close(arc_at2_asr_stream* s);
int arc_at2_asr_stream_push(arc_at2_asr_stream* s, const float* pcm, size_t n);   /* 0 / -1 (arc_geterr) */
int arc_at2_asr_stream_finish(arc_at2_asr_stream* s);                              /* tail pad + last chunk; 0 / -1 */
/* encoder frames so far (absolute count) and H row of absolute frame t (t >= the trim point), NULL if trimmed */
int arc_at2_asr_stream_frames(const arc_at2_asr_stream* s);
/* the frames that cover the audio pushed; the same as _frames until the stream is finished */
int arc_at2_asr_stream_audio_frames(const arc_at2_asr_stream* s);
const float* arc_at2_asr_stream_H(const arc_at2_asr_stream* s, int t);
/* the early layers' row [n_early * d_model] of frame t; NULL if trimmed or the model has none. Rows are contiguous in t */
const float* arc_at2_asr_stream_E(const arc_at2_asr_stream* s, int t);
/* tokens so far (absolute count); token i's id and encoder frame (i >= the trim point) */
int arc_at2_asr_stream_tokens(const arc_at2_asr_stream* s);
int arc_at2_asr_stream_token(const arc_at2_asr_stream* s, int i, int* frame);
double arc_at2_asr_stream_audio_s(const arc_at2_asr_stream* s);   /* input seconds pushed (without the tail pad) */
void arc_at2_asr_stream_trim(arc_at2_asr_stream* s, int frame, int token);
/* tokens [t0, t1) -> words (the contract's rule: a U+2581 piece opens a word), times in stream seconds, clamped to the
 * audio pushed. *words malloc'd (arc_at2_asr_words_free). Returns the word count. */
int arc_at2_asr_stream_words(const arc_at2_asr_stream* s, int t0, int t1, arc_at2_word** words);
void arc_at2_asr_words_free(arc_at2_word* w, int n);

#endif
