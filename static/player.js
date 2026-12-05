"use strict";

/*
 * Read-aloud player bar (Spotify / YouTube style) on top of the browser's speechSynthesis.
 *
 * speechSynthesis has no duration, seeking or reliable pause, so the player:
 *   - splits the text into sentence-sized chunks (also avoids Chrome cutting off long utterances),
 *   - picks a Hindi voice for chunks with Devanagari and an Indian-English voice otherwise,
 *   - tracks progress in characters (word "boundary" events when the voice provides them,
 *     otherwise an estimate from the speaking rate, calibrated as chunks finish),
 *   - implements pause / seek / speed by cancelling and speaking again from the right word.
 *
 * API: Player.play(id, title, text) · Player.toggle() · Player.stop() · Player.onChange(fn)
 *      Player.state -> { id, playing, paused }
 */
const Player = (() => {
  const synth = window.speechSynthesis;
  const RATES = [0.75, 1, 1.25, 1.5, 2];
  const DEVANAGARI = /[ऀ-ॿ]/;

  const el = (id) => document.getElementById(id);
  const bar = el("player");
  const ui = {
    title: el("plTitle"), now: el("plNow"), play: el("plPlay"), prev: el("plPrev"), next: el("plNext"),
    cur: el("plCur"), dur: el("plDur"), track: el("plBar"), fill: el("plFill"), knob: el("plKnob"),
    rate: el("plRate"), close: el("plClose"), voice: el("plVoice"),
  };

  let text = "";
  let chunks = [];        // [{start, end, text}]
  let id = null;
  let rateIdx = 1;
  let pos = 0;            // character position of the current playback point
  let playing = false;    // speaking right now
  let paused = false;     // stopped part-way, can resume
  let gen = 0;            // generation counter: ignore events from cancelled utterances
  let charsPerSec = 14;   // calibrated while speaking
  let chunkIdx = 0, chunkFrom = 0, chunkStartedAt = 0, boundaryPos = -1;
  let raf = 0;
  const listeners = [];

  // ------------------------------------------------------------------ helpers
  function splitChunks(t) {
    const out = [];
    const re = /[^.!?।|\n]+[.!?।|\n]*\s*/g;
    let m;
    while ((m = re.exec(t))) {
      let start = m.index;
      const end = m.index + m[0].length;
      // break very long sentences at spaces (~180 chars)
      while (end - start > 200) {
        const cut = t.lastIndexOf(" ", start + 180);
        const at = cut > start + 40 ? cut + 1 : start + 180;
        out.push({ start, end: at });
        start = at;
      }
      if (t.slice(start, end).trim()) out.push({ start, end });
    }
    if (!out.length && t.trim()) out.push({ start: 0, end: t.length });
    return out.map((c) => ({ ...c, text: t.slice(c.start, c.end) }));
  }

  function voiceFor(chunkText) {
    const voices = synth.getVoices();
    const hindi = DEVANAGARI.test(chunkText);
    const want = hindi ? ["hi-IN", "hi"] : ["en-IN", "en-GB", "en-US", "en"];
    for (const lang of want) {
      const v = voices.find((x) => x.lang.replace("_", "-").toLowerCase().startsWith(lang.toLowerCase()));
      if (v) return { voice: v, lang: v.lang };
    }
    return { voice: null, lang: hindi ? "hi-IN" : "en-IN" };
  }

  function rate() { return RATES[rateIdx]; }
  function hasHindiVoice() { return synth.getVoices().some((v) => v.lang.toLowerCase().startsWith("hi")); }
  function fmt(chars) {
    const s = Math.max(0, Math.round(chars / (charsPerSec * rate())));
    return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
  }
  function chunkAt(p) {
    const i = chunks.findIndex((c) => p < c.end);
    return i === -1 ? chunks.length - 1 : i;
  }
  function wordStart(p) {
    // step back to the beginning of the word containing p
    while (p > 0 && !/\s/.test(text[p - 1])) p--;
    return p;
  }

  // ------------------------------------------------------------------ playback core
  function speakFrom(p) {
    synth.cancel();
    const myGen = ++gen;
    if (!chunks.length) return;
    p = Math.max(0, Math.min(p, text.length));
    if (p >= chunks[chunks.length - 1].end) return finish();
    chunkIdx = chunkAt(p);
    playChunk(myGen, wordStart(Math.max(p, chunks[chunkIdx].start)));
  }

  function playChunk(myGen, from) {
    if (myGen !== gen) return;
    if (chunkIdx >= chunks.length) return finish();
    const c = chunks[chunkIdx];
    chunkFrom = Math.max(from, c.start);
    const u = new SpeechSynthesisUtterance(text.slice(chunkFrom, c.end));
    const { voice, lang } = voiceFor(c.text);
    u.voice = voice; u.lang = lang; u.rate = rate();
    boundaryPos = -1;
    u.onstart = () => { if (myGen === gen) chunkStartedAt = performance.now(); };
    u.onboundary = (e) => { if (myGen === gen && e.name === "word") boundaryPos = chunkFrom + e.charIndex; };
    u.onend = () => {
      if (myGen !== gen) return;
      // calibrate the estimate with how long this chunk really took
      const secs = (performance.now() - chunkStartedAt) / 1000;
      const chars = c.end - chunkFrom;
      // (only from chunks a matching voice really spoke; a voice that can't read the script skips
      //  it almost instantly, which would make the clock run too fast)
      const spoken = !DEVANAGARI.test(c.text) || hasHindiVoice();
      if (spoken && secs > 0.4 && chars > 8) {
        const measured = chars / secs / rate();
        charsPerSec = Math.min(25, Math.max(8, 0.6 * charsPerSec + 0.4 * measured));
      }
      chunkIdx += 1;
      playChunk(myGen, chunkIdx < chunks.length ? chunks[chunkIdx].start : text.length);
    };
    u.onerror = (e) => {
      if (myGen !== gen || e.error === "interrupted" || e.error === "canceled") return;
      chunkIdx += 1; // skip a chunk the voice can't speak
      playChunk(myGen, chunkIdx < chunks.length ? chunks[chunkIdx].start : text.length);
    };
    chunkStartedAt = performance.now();
    synth.speak(u);
  }

  function currentPos() {
    if (!playing || chunkIdx >= chunks.length) return pos;
    const c = chunks[chunkIdx];
    const est = chunkFrom + ((performance.now() - chunkStartedAt) / 1000) * charsPerSec * rate();
    const p = Math.max(boundaryPos, Math.min(est, c.end - 1));
    return Math.max(c.start, p);
  }

  function finish() {
    gen++;
    synth.cancel();
    playing = false; paused = false; pos = text.length;
    render(); emit();
  }

  // ------------------------------------------------------------------ UI
  function tick() {
    if (playing) pos = currentPos();
    render();
    raf = playing ? requestAnimationFrame(tick) : 0;
  }

  function render() {
    const total = text.length || 1;
    const pct = Math.min(100, (pos / total) * 100);
    ui.fill.style.width = `${pct}%`;
    ui.knob.style.left = `${pct}%`;
    ui.track.setAttribute("aria-valuenow", String(Math.round(pct)));
    ui.cur.textContent = fmt(pos);
    ui.dur.textContent = fmt(text.length);
    const c = chunks[Math.min(chunkAt(Math.min(pos, text.length - 1)), chunks.length - 1)];
    ui.now.textContent = c ? c.text.trim() : "";
    bar.classList.toggle("playing", playing);
    ui.play.querySelector("use").setAttribute("href", playing ? "#i-pause" : "#i-play");
    ui.play.setAttribute("aria-label", playing ? "Pause" : "Play");
    ui.rate.textContent = `${rate()}×`;
  }

  function emit() { listeners.forEach((fn) => fn({ id, playing, paused })); }

  function start(p) {
    playing = true; paused = false;
    speakFrom(p);
    cancelAnimationFrame(raf);
    raf = requestAnimationFrame(tick);
    render(); emit();
  }

  // ------------------------------------------------------------------ public actions
  function play(newId, title, newText) {
    if (!synth) { if (typeof toast === "function") toast("Read-aloud isn't supported in this browser."); return; }
    if (newId === id && text === newText) return toggle();
    id = newId;
    text = newText || "";
    chunks = splitChunks(text);
    pos = 0;
    ui.title.textContent = title || "Transcript";
    if (DEVANAGARI.test(text) && !hasHindiVoice()) {
      ui.voice.textContent = "No Hindi voice installed";
      ui.voice.title = "Your browser/OS has no Hindi (hi-IN) voice, so Devanagari words may be skipped. "
        + "Chrome includes \"Google हिन्दी\"; on Windows add Hindi under Settings → Time & language → Speech.";
    } else {
      ui.voice.textContent = DEVANAGARI.test(text) ? "हिंदी + English voice" : "English voice";
      ui.voice.title = "";
    }
    bar.hidden = false;
    document.body.classList.add("has-player");
    start(0);
  }

  function pause() {
    if (!playing) return;
    pos = currentPos();
    gen++; synth.cancel();
    playing = false; paused = true;
    render(); emit();
  }

  function toggle() {
    if (playing) return pause();
    start(pos >= text.length ? 0 : pos);
  }

  function seek(p) {
    pos = Math.max(0, Math.min(p, text.length - 1));
    if (playing) start(pos); else { paused = true; render(); emit(); }
  }

  function stop() {
    gen++; synth && synth.cancel();
    playing = false; paused = false; id = null;
    bar.hidden = true;
    document.body.classList.remove("has-player");
    emit();
  }

  // ------------------------------------------------------------------ controls
  ui.play.addEventListener("click", toggle);
  ui.close.addEventListener("click", stop);
  ui.prev.addEventListener("click", () => {
    const i = chunkAt(pos);
    // like music players: restart the sentence, or go to the previous one if we're at its start
    const target = pos - chunks[i].start > 12 * rate() ? chunks[i].start : chunks[Math.max(0, i - 1)].start;
    seek(target);
  });
  ui.next.addEventListener("click", () => {
    const i = chunkAt(pos);
    if (i + 1 < chunks.length) seek(chunks[i + 1].start); else finish();
  });
  ui.rate.addEventListener("click", () => {
    rateIdx = (rateIdx + 1) % RATES.length;
    if (playing) start(currentPos()); else render();
  });

  // seek by clicking / dragging on the progress bar, or with the arrow keys
  function posFromEvent(e) {
    const r = ui.track.getBoundingClientRect();
    return Math.round(((e.clientX - r.left) / r.width) * text.length);
  }
  let dragging = false, wasPlaying = false;
  ui.track.addEventListener("pointerdown", (e) => {
    dragging = true; wasPlaying = playing;
    if (playing) pause();
    ui.track.setPointerCapture(e.pointerId);
    pos = Math.max(0, Math.min(posFromEvent(e), text.length - 1)); render();
  });
  ui.track.addEventListener("pointermove", (e) => {
    if (!dragging) return;
    pos = Math.max(0, Math.min(posFromEvent(e), text.length - 1)); render();
  });
  ui.track.addEventListener("pointerup", () => {
    if (!dragging) return;
    dragging = false;
    if (wasPlaying) start(pos); else { paused = true; render(); emit(); }
  });
  ui.track.addEventListener("keydown", (e) => {
    const step = Math.round(5 * charsPerSec * rate()); // ~5 seconds
    if (e.key === "ArrowRight") { e.preventDefault(); seek(pos + step); }
    if (e.key === "ArrowLeft") { e.preventDefault(); seek(pos - step); }
    if (e.key === " " || e.key === "Enter") { e.preventDefault(); toggle(); }
  });

  // voices load asynchronously in some browsers
  if (synth) { synth.getVoices(); synth.onvoiceschanged = () => synth.getVoices(); }
  window.addEventListener("beforeunload", () => synth && synth.cancel());

  return {
    play, toggle, stop,
    onChange: (fn) => listeners.push(fn),
    get state() { return { id, playing, paused }; },
  };
})();
