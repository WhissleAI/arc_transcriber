/* SentencePiece BPE encoder for Arc Transcriber v2 (the ASR's tokenizer.model): the tag layer's word channel
 * re-tokenises each transcript word alone, as sentencepiece's encode(word) does (pieces_for in the model code).
 * Exact for the BPE models SentencePiece trains (bpe_model.cc: best-scoring adjacent pair merged first, ties to the
 * left; unknown characters id unk, consecutive unknowns merged into one). The nmt_nfkc normaliser is not applied:
 * words from the RNNT are already in the vocabulary's character set; typed text should be NFKC-normalised by the
 * caller (ASCII is exact). Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE. */
#ifndef ARC_AT2_SPM_H
#define ARC_AT2_SPM_H

typedef struct arc_at2_spm arc_at2_spm;

arc_at2_spm* arc_at2_spm_load(const char* path);   /* tokenizer.model; NULL + arc_seterr */
void arc_at2_spm_free(arc_at2_spm* s);
int arc_at2_spm_size(const arc_at2_spm* s);
int arc_at2_spm_is_bpe(const arc_at2_spm* s);
/* text -> ids (a dummy prefix "▁" in front, spaces as "▁"). Returns the count (may exceed cap: then only cap are
 * written), -1 on error. */
int arc_at2_spm_encode(const arc_at2_spm* s, const char* text, int* ids, int cap);
const char* arc_at2_spm_piece(const arc_at2_spm* s, int id);   /* as stored ("▁the"), NULL out of range */

#endif
