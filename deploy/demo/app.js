// Arc Transcriber v2 live demo: mic (AudioWorklet -> 16 kHz PCM16) or a sample WAV -> WS /v1/realtime -> words,
// tags, linked names, utterance heads and Hindi. Served by arc-serve (--static deploy/demo --samples examples).
// Live tags arrive already steadied by the server's display policy (calibrated thresholds, hysteresis, words locked
// behind the live edge, chips held until the utterance has a few words); ?raw=1 on the page URL shows the raw read-outs.
'use strict';
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

let ws = null, source = null, names = null, sessionCfg = null;
let sent = [];            // [samples sent, performance.now()] for latency
let samplesSent = 0, speechStart = null, lat = [], tagMs = [];
let audioCtx = null, micStream = null, worklet = null, sampleTimer = null;

// ---------------------------------------------------------------- tag rendering
function tagClass(tag) {
  const t = tag || '';
  if (t === 'claim') return 't-claim';
  if (/^entity\.contact|pii|^entity\.personal|email|phone|address|ssn|card/i.test(t) && !/mention/.test(t)) return 't-pii';
  if (/tox|insult|profan|threat|hate/i.test(t)) return 't-tox';
  if (/^entity\.number|number/.test(t)) return 't-num';
  if (/person|doctor_name/.test(t)) return 't-person';
  if (/organization|company|team|clinic|hotel/.test(t)) return 't-org';
  if (/place|location|country|city|state|continent/.test(t)) return 't-place';
  return 't-ent';
}
const short = (tag) => (tag === 'claim' ? 'claim' : String(tag).split('.').pop().replace(/_/g, ' '));

// words [{word,start,end}], tags [{tag, word_begin, word_end}], names [{heard, entity, state, start, end}]
function renderWords(words, tags, nameRecs) {
  const n = words.length;
  // one span per word start: the first tag over a word wins (claims only when nothing else covers it)
  const open = new Array(n).fill(null);
  const covered = new Array(n).fill(false);
  const showTox = $('tox').checked;
  const sorted = [...(tags || [])].filter((t) => showTox || !/toxic/.test(t.tag)).sort((a, b) => (a.tag === 'claim') - (b.tag === 'claim'));
  for (const t of sorted) {
    const a = t.word_begin, b = t.word_end - 1;   // word_end is exclusive
    if (a < 0 || a >= n) continue;
    let free = true;
    for (let i = a; i <= Math.min(b, n - 1); i++) if (covered[i]) free = false;
    if (!free) continue;
    for (let i = a; i <= Math.min(b, n - 1); i++) covered[i] = true;
    const p = words[a] && words[a].tag_p != null ? words[a].tag_p : null;   // calibrated probability of the tag
    open[a] = { end: Math.min(b, n - 1), tag: t.tag, tent: t.stable === false, p };
  }
  // names by time overlap: the word range of each record
  const nameAt = new Array(n).fill(null);
  for (const r of nameRecs || []) {
    let a = -1, b = -1;
    for (let i = 0; i < n; i++) {
      const w = words[i];
      if (w.end > r.start + 0.01 && w.start < r.end - 0.01) { if (a < 0) a = i; b = i; }
    }
    if (a >= 0) nameAt[a] = { end: b, rec: r };
  }
  let html = '';
  for (let i = 0; i < n;) {
    const sp = open[i];
    if (sp) {
      const nm = nameAt[i];
      const inner = words.slice(i, sp.end + 1).map((w) => esc(w.word)).join(' ');
      const linked = nm && nm.rec.entity;
      html += `<span class="t ${tagClass(sp.tag)}${linked ? ' lnk' : ''}${sp.tent ? ' tent' : ''}" title="${esc(sp.tag)}${sp.p != null ? ' p=' + (+sp.p).toFixed(2) : ''}${sp.tent ? ' (tentative)' : ''}">${inner}<small>${esc(short(sp.tag))}</small></span>`;
      if (nm) html += linkBadge(nm.rec, sp.tent);
      i = sp.end + 1;
    } else {
      const nm = nameAt[i];
      html += esc(words[i].word);
      if (nm) html += linkBadge(nm.rec);
      i++;
    }
    html += ' ';
  }
  return html;
}
function linkBadge(r, tent) {
  if (r.entity) return `<span class="link${tent ? ' tent' : ''}" title="${esc(r.state)}${r.via ? ' via ' + esc(r.via) : ''}${r.p != null ? ' p=' + r.p : ''}">&rarr; ${esc(r.entity)}</span>`;
  return names ? `<span class="link nil" title="${esc(r.state)}">not in list</span>` : '';
}
// "intent2.calendar.event_cancel" -> "calendar event cancel", "content.subject.sports" -> "sports"
const pretty = (l) => String(l ?? '').replace(/^intent2\.|^content\.subject\.|^act\./, '').replace(/[._]/g, ' ');
// a head's label is shown unless the server says otherwise (calibrated abstain, or the live display holding it back)
const shown = (x) => x && x.shown !== false;
function chips(m, tentative) {
  const h = m.heads || {};
  let s = '';
  if (m.intent) s += `<span class="chip intent" title="intent2 p=${m.intent.p}">intent <b>${esc(pretty(m.intent.label))}</b></span>`;
  if (m.act && m.act.label !== '<none>') s += `<span class="chip act" title="p=${m.act.p}">act <b>${esc(pretty(m.act.label))}</b></span>`;
  if (shown(h.emo)) s += `<span class="chip emo" title="p=${h.emo.p}">emotion <b>${esc(pretty(h.emo.label))}</b></span>`;
  if (shown(h.subject)) s += `<span class="chip" title="p=${h.subject.p}">topic <b>${esc(pretty(h.subject.label))}</b></span>`;
  return tentative ? s.replace(/class="chip/g, 'class="chip tent') : s;
}
function headsPanel(m) {
  const h = m.heads || {};
  const pick = ['intent2', 'act', 'emo', 'subject', 'intent_lg', 'slurp', 'role', 'gender', 'ta_rate', 'ta_pitch', 'n_spk', 'pausing'];
  let s = '';
  for (const k of pick) if (shown(h[k]) && h[k].label && h[k].label !== '<none>') s += `<span class="chip">${k} <b>${esc(pretty(h[k].label))}</b> ${(+h[k].p).toFixed(2)}</span>`;
  for (const k of ['pii_ask', 'claim', 'claim_cw', 'tt_sarcasm', 'tt_informal', 'syn', 'overlap']) if (h[k] && h[k].p != null && (h[k].on ?? h[k].p >= 0.5)) s += `<span class="chip">${k} ${(+h[k].p).toFixed(2)}</span>`;
  if (h.safety) for (const [k, v] of Object.entries(h.safety)) s += `<span class="chip">safety ${esc(k)} ${(+v).toFixed(2)}</span>`;
  if (h.dim) s += `<span class="chip">arousal ${(+h.dim.arousal || 0).toFixed(2)} valence ${(+h.dim.valence || 0).toFixed(2)}</span>`;
  $('heads').innerHTML = s || '-';
}

// ---------------------------------------------------------------- messages
function onMessage(ev) {
  const m = JSON.parse(ev.data);
  if (m.type === 'session.created') {
    sessionCfg = m;
    setConn('on', `connected · ${m.lookahead === '70,1' ? '160' : '560'} ms chunks · Hindi ${m.hindi}`);
    $('cfg').textContent = `${m.chunk_ms} ms / ${m.threads}`;
    if (names) ws.send(JSON.stringify({ type: 'session.update', session: { names } }));
    startSource();
  } else if (m.type === 'session.updated') {
    $('namesInfo').textContent = `${m.names} names in use`;
  } else if (m.type === 'transcript.partial') {
    if ($('first').dataset.utt !== String(m.utterance) && m.words && m.words.length) {   // the utterance's first words
      $('first').dataset.utt = String(m.utterance);
      const endSample = Math.round(m.words[0].end * 16000);
      const hit = sent.find(([s]) => s >= endSample);
      if (hit) $('first').textContent = `${Math.round(performance.now() - hit[1])} ms`;
    }
    if (!liveTags || liveTags.utterance !== m.utterance) liveTags = null;
    curWords = m.words;
    showLive(m.words, null, null);
  } else if (m.type === 'transcript.partial_tags') {
    liveTags = m;
    showLive(curWords, null, null);
  } else if (m.type === 'transcript.live') {
    showLive(curWords, null, null, m.hindi);
    stats(m.stats);
  } else if (m.type === 'transcript.final') {
    addFinal(m);
    stats(m.stats);
  } else if (m.type === 'session.stats') {
    stats(m.stats);
  } else if (m.type === 'session.closed') {
    stats(m.stats);
  } else if (m.type === 'error') {
    console.warn('server:', m.message);
  }
}
let liveHindi = null, liveTags = null, curWords = [];
// the open utterance: its words so far with the latest live tags laid over the words they still match (the last word
// can still grow); tags faded until stable, chips tentative until the final
function showLive(words, _tags, _names, hindi) {
  words = words || [];
  $('empty').hidden = true;
  $('live').hidden = !words.length;
  let tags = [], nameRecs = [];
  if (liveTags) {
    const lw = liveTags.words || [];
    let ok = 0;
    while (ok < words.length && ok < lw.length && lw[ok].word === words[ok].word) ok++;
    tags = (liveTags.tags || []).filter((t) => t.word_end <= ok);
    nameRecs = (liveTags.names || []).filter((r) => tags.some((t) => words[t.word_begin] && Math.abs(words[t.word_begin].start - r.start) < 0.05));
    for (const r of nameRecs) {
      const t = tags.find((t) => words[t.word_begin] && Math.abs(words[t.word_begin].start - r.start) < 0.05);
      if (t && t.stable === false) r._tent = true;
    }
    $('liveChips').innerHTML = chips(liveTags, true);
  } else $('liveChips').innerHTML = '';
  $('liveWords').innerHTML = renderWords(words, tags, nameRecs);
  if (hindi) liveHindi = hindi;
  if (liveHindi) {
    const st = liveHindi.stable || '', full = liveHindi.text || '';
    const tent = full.startsWith(st) ? full.slice(st.length) : full;
    $('liveHindi').innerHTML = `${esc(st)}<span class="tent">${esc(tent)}</span>`;
  } else $('liveHindi').innerHTML = '';
}
function addFinal(m) {
  $('empty').hidden = true;
  $('live').hidden = true;
  liveHindi = null;
  liveTags = null;
  curWords = [];
  $('liveChips').innerHTML = '';
  $('liveHindi').innerHTML = '';
  const endSample = Math.round(m.end * 16000);
  let tSent = null;
  for (const [s, t] of sent) if (s >= endSample) { tSent = t; break; }
  if (tSent !== null) {
    const l = performance.now() - tSent;
    lat.push(l);
    $('eou').textContent = `${Math.round(l)} ms`;
    $('eouAvg').textContent = `${Math.round(lat.reduce((a, b) => a + b, 0) / lat.length)} / ${Math.round(Math.max(...lat))} ms`;
  }
  tagMs.push(m.ms);
  $('tagms').textContent = `${Math.round(m.ms)} ms`;
  const d = document.createElement('div');
  d.className = 'utt';
  d._m = m;
  d.innerHTML = `<div class="meta">${m.start.toFixed(2)}–${m.end.toFixed(2)} s ${chips(m)}</div>` +
    `<div class="words">${renderWords(m.words || [], m.tags, m.names)}</div>` +
    `<div class="hindi">${esc(m.hindi || '')}</div>`;
  $('utts').appendChild(d);
  headsPanel(m);
  d.scrollIntoView({ block: 'nearest' });
}
function rerender() {
  for (const d of $('utts').children) if (d._m) d.querySelector('.words').innerHTML = renderWords(d._m.words || [], d._m.tags, d._m.names);
}
function stats(s) {
  if (!s) return;
  $('rtf').textContent = s.rtf != null ? `${(+s.rtf).toFixed(2)}${s.rtf > 1 ? ' (falling behind)' : ''}` : '-';
  $('audio').textContent = `${(+s.audio_s).toFixed(1)} s`;
}
function setConn(cls, text) { const c = $('conn'); c.className = `pill ${cls}`; c.textContent = text; }

// ---------------------------------------------------------------- connection and sources
function connect(kind, keepSource) {
  if (keepSource) { if (ws) { const w = ws; ws = null; w.close(); } } else stopAll();
  source = kind;
  sent = []; samplesSent = 0;
  $('first').dataset.utt = '';
  const q = new URLSearchParams({ lookahead: $('chunk').value, hindi: $('hindi').value, endpoint_ms: $('endpoint').value });
  // pass-through of the live display policy for experiments: ?raw=1, ?hold_margin=..., ?hold_updates=..., ...
  const page = new URLSearchParams(location.search);
  if (page.get('raw') === '1') q.set('partial_tags_raw', '1');
  for (const k of ['calibrated', 'hold_margin', 'hold_updates', 'commit_s', 'utt_min_words', 'utt_pause_s', 'first_show']) if (page.has(k)) q.set(k, page.get(k));
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  ws = new WebSocket(`${proto}://${location.host}/v1/realtime?${q}`);
  ws.binaryType = 'arraybuffer';
  setConn('busy', 'connecting (a chunk-size change reloads the model, a few seconds)');
  ws.onmessage = onMessage;
  const me = ws;
  ws.onclose = () => {
    if (ws && ws !== me) return;   // an older session closing after a reconnect
    setConn('off', 'disconnected');
    stopSource();
    ws = null;
    source = null;
    setButtons();
  };
  ws.onerror = () => setConn('off', 'connection failed (is arc-serve running?)');
  setButtons();
}
function sendPcm(buf) {
  if (!ws || ws.readyState !== 1) return;
  ws.send(buf);
  samplesSent += buf.byteLength / 2;
  sent.push([samplesSent, performance.now()]);
  if (sent.length > 3000) sent.splice(0, 1000);
}
async function startSource() {
  if (source === 'mic') {
    if (!micStream || !audioCtx) { ws.close(); return; }
    if (worklet) return;   // a settings change: the same capture feeds the new session
    const src = audioCtx.createMediaStreamSource(micStream);
    worklet = new AudioWorkletNode(audioCtx, 'pcm16-capture');
    worklet.port.onmessage = (e) => sendPcm(e.data);
    src.connect(worklet);   // not connected to the destination: nothing is played back
  } else if (source === 'sample') {
    const name = $('sample').value;
    const r = await fetch(`/samples/${encodeURIComponent(name)}`);
    const bytes = await r.arrayBuffer();
    const ctx = new OfflineAudioContext(1, 16000, 16000);
    const decoded = await ctx.decodeAudioData(bytes);   // resampled to 16 kHz, never played
    const x = decoded.getChannelData(0);
    const pcm = new Int16Array(x.length + 16000);   // + 1 s of trailing silence
    for (let i = 0; i < x.length; i++) { const v = Math.max(-1, Math.min(1, x[i])); pcm[i] = v < 0 ? v * 32768 : v * 32767; }
    let off = 0;
    const t0 = performance.now();
    const step = 1600;
    const fast = $('fast').checked;
    const tick = () => {
      if (!ws || ws.readyState !== 1) return;
      if (off >= pcm.length) { ws.send(JSON.stringify({ type: 'input_audio_buffer.finish' })); return; }
      sendPcm(pcm.slice(off, off + step).buffer);
      off += step;
      sampleTimer = setTimeout(tick, fast ? 0 : Math.max(0, t0 + (off / 16000) * 1000 - performance.now()));
    };
    tick();
  }
  speechStart = performance.now();
}
function stopSource() {
  if (sampleTimer) clearTimeout(sampleTimer), (sampleTimer = null);
  if (worklet) worklet.disconnect(), (worklet = null);
  if (micStream) micStream.getTracks().forEach((t) => t.stop()), (micStream = null);
  if (audioCtx) audioCtx.close(), (audioCtx = null);
}
function stopAll() {
  stopSource();
  if (ws && ws.readyState === 1) {
    try { ws.send(JSON.stringify({ type: 'input_audio_buffer.finish' })); } catch (e) { /* closing */ }
    const w = ws;
    setTimeout(() => w.close(), 4000);
  }
  ws = null;
  source = null;
  setButtons();
}
function setButtons() {
  const micOn = source === 'mic' && ws;
  $('mic').textContent = micOn ? 'Stop mic' : 'Start mic';
  $('mic').className = micOn ? 'stop' : 'go';
  $('play').textContent = source === 'sample' && ws ? 'Stop sample' : 'Stream sample';
}

// ---------------------------------------------------------------- names list
function parseNames(text) {
  const t = text.trim();
  if (!t) return null;
  if (t.startsWith('[')) return JSON.parse(t);
  if (t.startsWith('{')) { const o = JSON.parse(t); return o.names || o.entities || Object.values(o).flat(); }
  return t.split(/\r?\n/).map((s) => s.trim()).filter(Boolean);
}
function useNames(text) {
  try {
    names = parseNames(text);
  } catch (e) {
    $('namesInfo').textContent = 'not valid JSON';
    return;
  }
  $('namesInfo').textContent = names ? `${names.length} names` : 'no list';
  $('namesText').value = text;
  if (ws && ws.readyState === 1) ws.send(JSON.stringify({ type: 'session.update', session: { names: names || [] } }));
}

// ---------------------------------------------------------------- wiring
// the audio context is made inside the click (browsers start it suspended otherwise), the mic asked for before the
// session opens; the permission prompt is the browser's own
$('mic').onclick = async () => {
  if (source === 'mic' && ws) return stopAll();
  stopAll();
  try {
    audioCtx = new AudioContext();
    const ready = audioCtx.audioWorklet.addModule('worklet.js');
    micStream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true } });
    await ready;
    await audioCtx.resume();
  } catch (e) {
    stopSource();
    setConn('off', e && e.name === 'NotAllowedError' ? 'microphone permission denied' : `no microphone (${e && e.message})`);
    return;
  }
  connect('mic', true);
};
$('play').onclick = () => (source === 'sample' && ws ? stopAll() : connect('sample'));
$('namesFile').onchange = async (e) => { const f = e.target.files[0]; if (f) useNames(await f.text()); };
$('namesEdit').onclick = () => ($('namesBox').hidden = !$('namesBox').hidden);
$('namesApply').onclick = () => useNames($('namesText').value);
$('tox').onchange = () => rerender();
$('clear').onclick = () => { $('utts').innerHTML = ''; lat = []; tagMs = []; $('empty').hidden = false; };
for (const id of ['chunk', 'hindi', 'endpoint']) $(id).onchange = () => { if (ws && source) connect(source, source === 'mic'); };
fetch('/samples/').then((r) => r.json()).then((list) => {
  const wavs = list.filter((f) => f.endsWith('.wav'));
  $('sample').innerHTML = wavs.map((f) => `<option>${esc(f)}</option>`).join('') || '<option value="">(none)</option>';
  const nl = list.find((f) => f === 'example_names.json');
  if (nl) $('namesInfo').innerHTML = `no list <a href="#" id="loadEx">use example_names.json</a>`;
  const a = $('loadEx');
  if (a) a.onclick = async (e) => { e.preventDefault(); useNames(await (await fetch('/samples/example_names.json')).text()); };
}).catch(() => { $('sample').innerHTML = '<option value="">(no samples)</option>'; });
