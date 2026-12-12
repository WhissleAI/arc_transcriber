// Headless check of WS /v1/realtime on an Arc Transcriber v2 server: streams a WAV (16 kHz mono PCM16) in 100 ms
// packets at real-time pace (or --fast), prints finals with their tags, names, utterance heads and Hindi, then a JSON
// summary: real-time factor (the server's compute / audio) and end-of-utterance latency (wall time from sending the
// audio of an utterance's last word to receiving its final; the word's end is the RNNT's timestamp, which trails the
// sound, so eou_speech_ms also measures from the last voiced 20 ms frame of the WAV, -40 dBFS, before the next word).
// Live tags (transcript.partial_tags; toxicity left out, as on the page): the time from a word first appearing to its tag first appearing, tag changes after a
// word was first shown (flicker), changes after it was marked stable, and utterance-chip (intent, act, emotion, topic)
// changes per utterance. Nothing is played aloud.
//   node deploy/demo/stream_wav.mjs file.wav [--url ws://127.0.0.1:8090/v1/realtime] [--lookahead 70,6] [--hindi final|live|off]
//        [--names names.json] [--fast] [--quiet] [--raw-tags] [--calibrated 0] [--hold-margin m] [--hold-updates k]
//        [--commit-s L] [--utt-min-words N] [--utt-pause-s s] [--first-show 1|-1]
import { readFileSync } from 'node:fs';

const args = process.argv.slice(2);
const opt = (k, d) => { const i = args.indexOf(k); return i >= 0 && i + 1 < args.length ? args[i + 1] : d; };
const file = args.find((a, i) => !a.startsWith('--') && (i === 0 || !args[i - 1].startsWith('--') || ['--fast', '--quiet', '--raw-tags'].includes(args[i - 1])));
if (!file) { console.error('usage: node stream_wav.mjs file.wav [--url ...] [--lookahead 70,6] [--hindi final|live|off] [--names f] [--fast]'); process.exit(2); }
const url = opt('--url', 'ws://127.0.0.1:8090/v1/realtime');
const fast = args.includes('--fast'), quiet = args.includes('--quiet');

function readWav(p) {
  const b = readFileSync(p);
  if (b.toString('ascii', 0, 4) !== 'RIFF' || b.toString('ascii', 8, 12) !== 'WAVE') throw new Error('not a WAV');
  let off = 12, fmt = null;
  while (off + 8 <= b.length) {
    const id = b.toString('ascii', off, off + 4), sz = b.readUInt32LE(off + 4);
    if (id === 'fmt ') fmt = { ch: b.readUInt16LE(off + 10), rate: b.readUInt32LE(off + 12), bits: b.readUInt16LE(off + 22) };
    if (id === 'data') {
      if (!fmt || fmt.bits !== 16 || fmt.rate !== 16000) throw new Error('16 kHz PCM16 WAV expected');
      const n = Math.floor(sz / 2 / fmt.ch), out = new Int16Array(n);
      for (let i = 0; i < n; i++) out[i] = b.readInt16LE(off + 8 + i * 2 * fmt.ch);
      return out;
    }
    off += 8 + sz + (sz & 1);
  }
  throw new Error('no data chunk');
}

const pcm = readWav(file);
const q = new URLSearchParams({ lookahead: opt('--lookahead', '70,6'), hindi: opt('--hindi', 'final') });
if (opt('--hindi-every')) q.set('hindi_every', opt('--hindi-every'));
// live display policy (server defaults come from the model's calibration.json): --raw-tags, --calibrated 0, --hold-margin m,
// --hold-updates k, --commit-s L, --utt-min-words N, --utt-pause-s s, --first-show 1|-1
if (args.includes('--raw-tags')) q.set('partial_tags_raw', '1');
for (const k of ['calibrated', 'hold_margin', 'hold_updates', 'commit_s', 'utt_min_words', 'utt_pause_s', 'first_show']) {
  const v = opt('--' + k.replace(/_/g, '-'));
  if (v !== undefined) q.set(k, v);
}
const ws = new WebSocket(`${url}?${q}`);
ws.binaryType = 'arraybuffer';
const sentAt = [];   // [samples sent, performance.now()]
const lat = [], latSpeech = [], finals = [];
// the last voiced 20 ms frame (RMS above -40 dBFS) in [t0, t1) seconds
function lastVoiced(t0, t1) {
  const f = 320;
  let last = -1;
  for (let a = Math.max(0, Math.floor(t0 * 16000)); a + f <= Math.min(pcm.length, Math.floor(t1 * 16000)); a += f) {
    let e = 0;
    for (let i = a; i < a + f; i++) e += (pcm[i] / 32768) ** 2;
    if (Math.sqrt(e / f) > 0.01) last = a + f;
  }
  return last;
}
// live tags bookkeeping: per word "utt:index"
const wordSeen = new Map(), wordText = new Map(), firstTag = new Map(), shown = new Map(), stableAt = new Map();
const flips = new Map(), flipsAfterStable = new Map(), chipSeq = new Map();
let ptags = 0, ptagMs = [], finalFlips = 0;
const shownLabel = (x) => (x && x.shown !== false ? x.label : undefined);   // hidden: calibrated abstain / live display
const chipKey = (m) => [m.intent?.label, m.act?.label, shownLabel(m.heads?.emo), shownLabel(m.heads?.subject)].join('|');
function noteTags(m, final) {
  const now = performance.now();
  (m.words || []).forEach((w, i) => {
    const k = `${m.utterance}:${i}`;
    if (wordText.get(k) !== w.word) return;   // the word changed under us: not the one first seen
    const lab = w.tag && !/toxic/.test(w.tag) ? w.tag : '';   // toxicity is hidden on the page by default
    if (final && shown.has(k) && shown.get(k) !== lab) finalFlips++;
    if (!final && lab && !firstTag.has(k)) firstTag.set(k, now);
    if (shown.has(k) && shown.get(k) !== lab) {
      flips.set(k, (flips.get(k) || 0) + 1);
      if (stableAt.has(k)) flipsAfterStable.set(k, (flipsAfterStable.get(k) || 0) + 1);
    }
    shown.set(k, lab);
    if (!final && w.stable && !stableAt.has(k)) stableAt.set(k, now);
    if (final && lab && !firstTag.has(k)) firstTag.set(k, now);
  });
  const seq = chipSeq.get(m.utterance) || [];
  const c = chipKey(m);
  if (!seq.length || seq[seq.length - 1] !== c) seq.push(c);
  chipSeq.set(m.utterance, seq);
}
function notePartial(m) {
  const now = performance.now();
  (m.words || []).forEach((w, i) => {
    const k = `${m.utterance}:${i}`;
    if (wordText.get(k) !== w.word) { wordText.set(k, w.word); wordSeen.set(k, now); firstTag.delete(k); shown.delete(k); stableAt.delete(k); }
  });
}
let lives = 0, partials = 0, stats = null, created = null, firstPartialMs = null, t0 = 0;
const wallAtSample = (s) => { for (const [n, t] of sentAt) if (n >= s) return t; return sentAt.length ? sentAt[sentAt.length - 1][1] : 0; };

ws.onmessage = (ev) => {
  const m = JSON.parse(ev.data);
  if (m.type === 'session.created') { created = m; start(); }
  else if (m.type === 'transcript.partial_tags') { ptags++; ptagMs.push(m.ms); noteTags(m, false); }
  else if (m.type === 'transcript.partial') { partials++; notePartial(m); if (firstPartialMs === null) firstPartialMs = performance.now() - t0; if (!quiet) console.log(`  partial ${m.utterance}: ${m.text}`); }
  else if (m.type === 'transcript.live') { lives++; if (!quiet && m.hindi) console.log(`  live ${m.utterance}: [${m.hindi.stable}] ${m.hindi.text}`); }
  else if (m.type === 'transcript.final') {
    const l = performance.now() - wallAtSample(Math.round(m.end * 16000));
    lat.push(l); finals.push(m); stats = m.stats;
    notePartial(m);   // words the partials never showed count from now
    noteTags(m, true);
    const v = lastVoiced(m.start, m.end + 0.5);
    if (v > 0) latSpeech.push(performance.now() - wallAtSample(v));
    console.log(`FINAL ${m.utterance} [${m.start.toFixed(2)}-${m.end.toFixed(2)}] eou ${l.toFixed(0)} ms (tags+hindi ${m.ms} ms): ${m.text}`);
    for (const t of m.tags) console.log(`    tag ${t.tag}: ${t.text}`);
    for (const n of m.names) console.log(`    name "${n.heard}" -> ${n.entity ?? '-'} (${n.state}${n.via ? ' via ' + n.via : ''})`);
    const h = m.heads || {};
    console.log(`    intent ${m.intent?.label ?? '-'}  act ${m.act?.label ?? '-'}  emo ${h.emo?.label ?? '-'}`);
    if (m.hindi) console.log(`    hindi: ${m.hindi}`);
  } else if (m.type === 'session.stats') stats = m.stats;
  else if (m.type === 'session.closed') { stats = m.stats; }
  else if (m.type === 'error') console.log('ERROR', m.message);
};
function liveTagSummary() {
  const tagLat = [], stLat = [];
  let tagged = 0, onlyAtFinal = 0;
  for (const f of finals) (f.words || []).forEach((w, i) => {
    const k = `${f.utterance}:${i}`;
    if (!w.tag || /toxic/.test(w.tag)) return;
    tagged++;
    if (firstTag.has(k) && wordSeen.has(k)) tagLat.push(firstTag.get(k) - wordSeen.get(k));
    if (stableAt.has(k) && wordSeen.has(k)) stLat.push(stableAt.get(k) - wordSeen.get(k));
  });
  const words = finals.reduce((a, f) => a + (f.words || []).length, 0);
  const sum = (m) => [...m.values()].reduce((a, b) => a + b, 0);
  const med = (a) => { const b = [...a].sort((x, y) => x - y); return b.length ? Math.round(b[Math.floor(b.length / 2)]) : null; };
  const chips = [...chipSeq.values()].map((q) => q.length - 1);
  return {
    updates: ptags, update_ms_mean: ptagMs.length ? +(ptagMs.reduce((a, b) => a + b, 0) / ptagMs.length).toFixed(1) : null,
    tagged_words: tagged, words,
    word_to_tag_ms_median: med(tagLat), word_to_tag_ms_mean: tagLat.length ? Math.round(tagLat.reduce((a, b) => a + b, 0) / tagLat.length) : null,
    tagged_words_first_shown_live: tagLat.length,
    word_to_stable_ms_median: med(stLat),
    flicker_changes_per_word: +(sum(flips) / Math.max(1, words)).toFixed(3),
    words_with_a_change: flips.size, changes_at_final: finalFlips, changes_after_stable: sum(flipsAfterStable),
    chip_changes_per_utt: chips.length ? +(chips.reduce((a, b) => a + b, 0) / chips.length).toFixed(2) : null,
  };
}
ws.onclose = () => {
  const mean = lat.length ? lat.reduce((a, b) => a + b, 0) / lat.length : 0;
  const sorted = [...lat].sort((a, b) => a - b);
  console.log(JSON.stringify({
    file, lookahead: created?.lookahead, hindi: created?.hindi, threads: created?.threads, fast,
    audio_s: +(pcm.length / 16000).toFixed(2), finals: finals.length, partials, lives,
    tags: finals.reduce((a, f) => a + f.tags.length, 0), names_linked: finals.reduce((a, f) => a + f.names.filter((n) => n.entity).length, 0),
    hindi_lines: finals.filter((f) => f.hindi).length, rtf: stats?.rtf, compute_s: stats?.compute_s,
    eou_ms_mean: Math.round(mean), eou_ms_median: Math.round(sorted[Math.floor(sorted.length / 2)] ?? 0), eou_ms_max: Math.round(sorted[sorted.length - 1] ?? 0),
    eou_speech_ms_mean: latSpeech.length ? Math.round(latSpeech.reduce((a, b) => a + b, 0) / latSpeech.length) : null,
    eou_speech_ms_max: latSpeech.length ? Math.round(Math.max(...latSpeech)) : null,
    live_tags: liveTagSummary(),
    first_partial_ms: firstPartialMs === null ? null : Math.round(firstPartialMs),
  }));
};

function start() {
  if (opt('--names')) {
    const t = readFileSync(opt('--names'), 'utf8').trim();
    ws.send(JSON.stringify({ type: 'session.update', session: { names: t.startsWith('[') ? JSON.parse(t) : t } }));
  }
  t0 = performance.now();
  const step = 1600;
  let off = 0;
  const send = () => {
    if (off >= pcm.length) {
      // a second of trailing silence, as a speaker pausing, then finish
      ws.send(new Int16Array(16000).buffer);
      sentAt.push([off + 16000, performance.now()]);
      ws.send(JSON.stringify({ type: 'input_audio_buffer.finish' }));
      return;
    }
    const chunk = pcm.slice(off, off + step);
    ws.send(chunk.buffer);
    off += chunk.length;
    sentAt.push([off, performance.now()]);
    if (fast) setImmediate(send);
    else setTimeout(send, Math.max(0, t0 + (off / 16000) * 1000 - performance.now()));
  };
  send();
}
