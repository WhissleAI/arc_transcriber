"""Arc Transcriber v2 Hindi head, inference only: a clean reimplementation of the lexical bridge (ASR pieces + trunk
word states -> decoder memory) and the NLLB-style decoder, with parameter names that load the release checkpoint's
`hindi` state dict as is. Used by export_at2_hindi.py (ONNX) and at2_hindi_ort.py (parity); not a training module.

  memory slots = [ piece slots | CLS | audio slots (trunk audio states avg-pooled x pool) ]
     piece slot = E[piece] * sqrt(d) + sinusoidal position + W_w(trunk state of the piece's word) + type
  -> K pre-norm encoder layers -> LayerNorm
  decoder = pre-norm transformer decoder (self-attention, cross-attention, ReLU FFN), target vocab pruned to 10,948 ids

Every slot is carried with a validity mask, so one graph serves the text path (no audio: a masked dummy slot) and the
audio path (and an empty transcript: a masked dummy piece).
Part of arc_transcriber (Whissle Inc.), CC BY-NC 4.0; see LICENSE.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

BOS, PAD, EOS, UNK = 0, 1, 2, 3
NEG = -1e9


def sinus_table(n, d, pad=PAD):
    """fairseq-style sinusoidal table (sin half | cos half), row `pad` zero; position p is row pad + 1 + p"""
    half = d // 2
    f = torch.exp(torch.arange(half, dtype=torch.float32) * -(math.log(10000) / (half - 1)))
    a = torch.arange(n, dtype=torch.float32)[:, None] * f[None]
    t = torch.cat([torch.sin(a), torch.cos(a)], 1)
    t[pad] = 0
    return t


class Attn(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h, self.dh = h, d // h
        self.k_proj, self.v_proj, self.q_proj, self.out_proj = (nn.Linear(d, d) for _ in range(4))

    def split(self, x):                    # (B, L, d) -> (B, h, L, dh)
        B, L, _ = x.shape
        return x.view(B, L, self.h, self.dh).transpose(1, 2)

    def kv(self, x):
        return self.split(self.k_proj(x)), self.split(self.v_proj(x))

    def attend(self, x, k, v, bias=None):
        """x (B, Lq, d) queries; k, v (B or 1, h, Lk, dh); bias additive, broadcastable to (B, h, Lq, Lk)"""
        q = self.split(self.q_proj(x)) * (1.0 / math.sqrt(self.dh))
        s = q @ k.transpose(-1, -2)
        if bias is not None:
            s = s + bias
        o = s.softmax(-1) @ v
        B, H, L, D = o.shape
        return self.out_proj(o.transpose(1, 2).reshape(B, L, H * D))


class EncLayer(nn.Module):
    def __init__(self, d, h, ff):
        super().__init__()
        self.self_attn = Attn(d, h); self.self_attn_layer_norm = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, ff); self.fc2 = nn.Linear(ff, d); self.final_layer_norm = nn.LayerNorm(d)

    def forward(self, x, bias):
        y = self.self_attn_layer_norm(x)
        k, v = self.self_attn.kv(y)
        x = x + self.self_attn.attend(y, k, v, bias)
        return x + self.fc2(F.relu(self.fc1(self.final_layer_norm(x))))


class LexBridge(nn.Module):
    def __init__(self, d_trunk=512, d=1024, n_tok=1024, layers=4, heads=16, ff=4096, pool=4, max_pos=1024):
        super().__init__()
        self.pool, self.n_tok, self.d = pool, n_tok, d
        self.emb = nn.Embedding(n_tok + 1, d)
        self.register_buffer("pos", sinus_table(max_pos + PAD + 1, d), persistent=False)
        self.w_in = nn.Sequential(nn.LayerNorm(d_trunk), nn.Linear(d_trunk, d))
        self.a_in = nn.Sequential(nn.LayerNorm(d_trunk), nn.Linear(d_trunk, d))
        self.c_in = nn.Sequential(nn.LayerNorm(d_trunk), nn.Linear(d_trunk, d))
        self.typ = nn.Embedding(3, d)
        self.layers = nn.ModuleList([EncLayer(d, heads, ff) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)

    def forward(self, cls, words, pieces, piece_word, audio, audio_mask):
        """cls (B, dt); words (B, W, dt) trunk word states; pieces (B, L) ASR piece ids; piece_word (B, L) word index of
        each piece, -1 = padding; audio (B, T, dt) trunk audio states; audio_mask (B, T) bool.
        -> memory (B, M, d), mask (B, M) bool, M = L + 1 + ceil(T / pool)"""
        B, L = pieces.shape
        pm = piece_word >= 0
        x = self.emb(pieces.clamp(min=0, max=self.n_tok)) * math.sqrt(self.d)
        x = x + self.pos[PAD + 1:PAD + 1 + L][None] + self.typ.weight[2]
        idx = piece_word.clamp(min=0, max=words.shape[1] - 1)
        wg = torch.gather(words, 1, idx[..., None].expand(-1, -1, words.shape[-1]))
        x = x + self.w_in(wg)
        c = self.c_in(cls)[:, None] + self.typ.weight[0]
        T = audio.shape[1]; k = self.pool; Tp = (T + k - 1) // k
        a = F.pad(audio, (0, 0, 0, Tp * k - T)); m = F.pad(audio_mask, (0, Tp * k - T))
        mf = m.to(a.dtype)[..., None]
        a = (a * mf).view(B, Tp, k, -1).sum(2) / mf.view(B, Tp, k, 1).sum(2).clamp(min=1.0)
        a = self.a_in(a) + self.typ.weight[1]
        am = m.view(B, Tp, k).any(2)
        x = torch.cat([x, c, a], 1)
        mask = torch.cat([pm, torch.ones(B, 1, dtype=torch.bool, device=cls.device), am], 1)
        bias = torch.where(mask, 0.0, NEG).to(x.dtype)[:, None, None, :]
        for l in self.layers:
            x = l(x, bias)
        return self.norm(x), mask


class DecLayer(nn.Module):
    def __init__(self, d, h, ff):
        super().__init__()
        self.self_attn = Attn(d, h); self.self_attn_layer_norm = nn.LayerNorm(d)
        self.encoder_attn = Attn(d, h); self.encoder_attn_layer_norm = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, ff); self.fc2 = nn.Linear(ff, d); self.final_layer_norm = nn.LayerNorm(d)


class Decoder(nn.Module):
    def __init__(self, vocab=10948, d=1024, layers=12, heads=16, ff=4096, max_pos=256):
        super().__init__()
        self.d, self.h, self.dh = d, heads, d // heads
        self.embed_tokens = nn.Embedding(vocab, d)
        self.register_buffer("pos", sinus_table(max_pos + PAD + 1, d), persistent=False)
        self.layers = nn.ModuleList([DecLayer(d, heads, ff) for _ in range(layers)])
        self.layer_norm = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def cross_kv(self, mem):
        """-> (n_layers, B, h, M, dh) keys and values: computed once per utterance"""
        kv = [l.encoder_attn.kv(mem) for l in self.layers]
        return torch.stack([k for k, _ in kv]), torch.stack([v for _, v in kv])

    def step(self, ids, t, self_k, self_v, mem_k, mem_v, mem_bias):
        """one token per row. ids (N, 1); t (1,) position; self_k/v (n_layers, N, h, P, dh) the past; mem_k/v
        (n_layers, 1 or N, h, M, dh); mem_bias (1 or N, M) additive. -> log-probs (N, V), new self_k / self_v (P + 1)"""
        x = self.embed_tokens(ids) * math.sqrt(self.d) + self.pos[PAD + 1 + t][:, None, :]
        nk, nv = [], []
        mb = mem_bias[:, None, None, :]
        for i, l in enumerate(self.layers):
            y = l.self_attn_layer_norm(x)
            k, v = l.self_attn.kv(y)
            k = torch.cat([self_k[i], k], 2); v = torch.cat([self_v[i], v], 2)
            nk.append(k); nv.append(v)
            x = x + l.self_attn.attend(y, k, v)
            y = l.encoder_attn_layer_norm(x)
            x = x + l.encoder_attn.attend(y, mem_k[i], mem_v[i], mb)
            x = x + l.fc2(F.relu(l.fc1(l.final_layer_norm(x))))
        lg = self.lm_head(self.layer_norm(x))[:, -1]
        return lg.float().log_softmax(-1), torch.stack(nk), torch.stack(nv)


class HindiHead(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        dc = cfg["decoder"]
        assert cfg.get("bridge_kind") == "lex" and dc.get("act", "relu") == "relu" and not dc.get("layernorm_embedding")
        self.cfg = dict(cfg)
        self.bridge = LexBridge(cfg.get("d_trunk", 512), dc["d"], cfg["n_tok"], cfg.get("bridge_layers", 4), dc["heads"],
                                dc["ff"], cfg.get("pool", 4))
        self.dec = Decoder(dc["vocab"], dc["d"], dc["layers"], dc["heads"], dc["ff"], dc.get("max_pos", 256))

    @classmethod
    def from_checkpoint(cls, path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        h = cls(ck["hindi_cfg"])
        sd = {k: v.float() for k, v in ck["hindi"].items()}
        miss, unexp = h.load_state_dict(sd, strict=False)
        assert not miss and not unexp, (miss[:5], unexp[:5])
        return h.eval()


class BridgeGraph(nn.Module):
    """ONNX graph 1: trunk states + pieces -> cross-attention keys / values of every decoder layer + memory bias"""

    def __init__(self, head):
        super().__init__()
        self.bridge, self.dec = head.bridge, head.dec

    def forward(self, cls, words, pieces, piece_word, audio, audio_mask):
        mem, mask = self.bridge(cls, words, pieces, piece_word, audio, audio_mask)
        k, v = self.dec.cross_kv(mem)
        return k, v, torch.where(mask, 0.0, NEG).to(mem.dtype)


class StepGraph(nn.Module):
    """ONNX graph 2: one decoder step with the self-attention cache"""

    def __init__(self, head):
        super().__init__()
        self.dec = head.dec

    def forward(self, ids, t, self_k, self_v, mem_k, mem_v, mem_bias):
        return self.dec.step(ids, t, self_k, self_v, mem_k, mem_v, mem_bias)
