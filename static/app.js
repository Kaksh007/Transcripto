"use strict";


const $ = (sel) => document.querySelector(sel);

// ---------------------------------------------------------------- tabs
document.querySelectorAll(".tab").forEach((tab) => {
  tab.addEventListener("click", () => showView(tab.dataset.view));
});

function showView(name) {
  document.querySelectorAll(".tab").forEach((t) => {
    const on = t.dataset.view === name;
    t.classList.toggle("active", on);
    t.setAttribute("aria-selected", String(on));
  });
  document.querySelectorAll(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${name}`));
  if (name === "history") loadHistory();
}

// ---------------------------------------------------------------- toast
let toastTimer = 0;
function toast(text) {
  const t = $("#toast");
  t.textContent = text;
  t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (t.hidden = true), 1800);
}

// ---------------------------------------------------------------- live recorder: elements & state
// Page states (body[data-state]): idle → connecting → listening → finishing → done | error
const micBtn = $("#micBtn");
const micWrap = $("#micWrap");
const statusEl = $("#status");
const timerEl = $("#timer");
const transcriptEl = $("#transcript");
const liveMsg = $("#liveMsg");
const copyBtn = $("#copyBtn");
const listenBtn = $("#listenBtn");
const doneActions = $("#doneActions");

let rec = null;          // the recording in progress
let savedItem = null;    // last saved transcription; "Continue" appends to it
let prefixText = "";     // text already saved, shown before new speech when continuing
let lastSegments = [];   // [{text, final}] of the recording in progress

function setState(state, status) {
  document.body.dataset.state = state;
  if (status !== undefined) statusEl.textContent = status;
  const busy = state === "connecting" || state === "finishing";
  micBtn.disabled = busy;
  micBtn.setAttribute("aria-label", state === "listening" ? "Stop recording" : "Start recording");
  const showDone = (state === "done" || state === "error") && !!savedItem;
  doneActions.hidden = !showDone;
  copyBtn.hidden = !(showDone && transcriptText());
  listenBtn.hidden = copyBtn.hidden;
  if (state === "connecting" && Player.state.id) Player.stop(); // don't read aloud into the mic
}

function showMsg(text, kind = "") {
  liveMsg.hidden = !text;
  liveMsg.textContent = text || "";
  liveMsg.className = `msg ${kind}`;
}

// ---------------------------------------------------------------- voice animation
// The worklet reports the RMS level of every 100 ms chunk. The waveform is mirrored around
// the centre: the newest level is in the middle and older levels spread outwards.
const BARS = 41;
const HALF = Math.ceil(BARS / 2);
const levels = new Array(HALF).fill(0);
const bars = [];
const waveEl = $("#wave");
for (let i = 0; i < BARS; i++) bars.push(waveEl.appendChild(document.createElement("span")));

function levelToUnit(rms) {
  // speech RMS is roughly 0.02-0.25 after the browser's auto gain; map it to 0..1
  return Math.max(0, Math.min(1, (Math.sqrt(rms) - 0.06) * 2.6));
}

function pushLevel(rms) {
  const v = levelToUnit(rms);
  levels.shift();
  levels.push(v);
  micWrap.style.setProperty("--level", v.toFixed(3));
  renderWave();
}

function renderWave() {
  const centre = (BARS - 1) / 2;
  bars.forEach((bar, i) => {
    const age = Math.min(HALF - 1, Math.round(Math.abs(i - centre)));
    const v = levels[HALF - 1 - age];
    const taper = 1 - (age / HALF) * 0.45; // outer bars a little shorter
    bar.style.height = `${4 + v * 48 * taper}px`;
  });
}

function resetWave() {
  levels.fill(0);
  micWrap.style.setProperty("--level", "0");
  renderWave();
}
renderWave();

// ---------------------------------------------------------------- transcript rendering
function transcriptText() {
  const live = lastSegments.map((s) => s.text).filter(Boolean).join(" ");
  return [prefixText, live].filter(Boolean).join(" ");
}

function renderTranscript({ cursor = false } = {}) {
  transcriptEl.textContent = "";
  const parts = [];
  if (prefixText) parts.push({ text: prefixText, cls: "seg prev" });
  for (const s of lastSegments) if (s.text) parts.push({ text: s.text, cls: s.final ? "seg" : "seg pending" });

  if (!parts.length) {
    if (cursor) {
      const p = document.createElement("span");
      p.className = "placeholder";
      p.textContent = "Listening… start speaking";
      transcriptEl.append(p);
    }
    return;
  }
  parts.forEach((p, i) => {
    const span = document.createElement("span");
    span.className = p.cls;
    span.textContent = (i ? " " : "") + p.text;
    transcriptEl.append(span);
  });
  if (cursor) {
    const c = document.createElement("span");
    c.className = "cursor";
    transcriptEl.append(c);
  }
}

// ---------------------------------------------------------------- controls
micBtn.addEventListener("click", onMicClick);
$("#continueBtn").addEventListener("click", () => startRecording({ append: true }));
$("#restartBtn").addEventListener("click", () => startRecording({ append: false }));
copyBtn.addEventListener("click", copyTranscript);
listenBtn.addEventListener("click", () => Player.play("live", savedItem ? savedItem.title : "Transcript", transcriptText()));

function onMicClick() {
  const state = document.body.dataset.state;
  if (state === "listening") stopRecording();
  else if (state === "idle" || state === "done" || state === "error") {
    // From a finished transcript the mic continues it; the explicit buttons offer both choices.
    startRecording({ append: state === "done" && !!savedItem });
  }
}

document.addEventListener("keydown", (e) => {
  if (e.code !== "Space" || e.repeat) return;
  if (e.target.closest("input, textarea, button, dialog") || !$("#view-live").classList.contains("active")) return;
  e.preventDefault();
  onMicClick();
});

// ---------------------------------------------------------------- sentence detection (in the browser)
// Whisper transcribes whole clips, not word-by-word streams. The worklet delivers 100 ms Int16
// chunks at 16 kHz; this splits them into sentences at pauses. Each finished sentence is sent to
// /api/transcribe once ("final"), and the sentence in progress is re-sent about once a second for
// a live preview. Plain HTTP requests work on serverless hosts that can't keep a WebSocket open.
const SAMPLE_RATE = 16000;
const RMS_THRESHOLD = 0.012;   // a 100 ms chunk louder than this counts as speech
const SILENCE_SECONDS = 0.6;   // pause that ends a sentence
const MAX_SENTENCE_SECONDS = 25;
const PRE_ROLL_SECONDS = 0.3;  // keep a little audio before speech starts
const PREVIEW_SECONDS = 1.0;   // how much new speech before refreshing the live preview
const MAX_RECORDING_SECONDS = 600;

class SentenceSplitter {
  constructor() { this.reset(); }

  reset() {
    this.chunks = []; this.samples = 0;
    this.hasSpeech = false; this.silence = 0; this.speech = 0; this.sincePreview = 0;
  }

  feed(int16) {
    let sum = 0;
    for (let i = 0; i < int16.length; i++) { const v = int16[i] / 32768; sum += v * v; }
    const loud = Math.sqrt(sum / int16.length) >= RMS_THRESHOLD;
    this.chunks.push(int16); this.samples += int16.length;
    if (loud) { this.hasSpeech = true; this.silence = 0; this.speech += int16.length; }
    else this.silence += int16.length;
    if (this.hasSpeech) this.sincePreview += int16.length;
    else {
      // no speech yet: keep only the last PRE_ROLL_SECONDS
      while (this.chunks.length && this.samples - this.chunks[0].length >= PRE_ROLL_SECONDS * SAMPLE_RATE) {
        this.samples -= this.chunks.shift().length;
      }
    }
  }

  get sentenceReady() {
    return this.hasSpeech && (this.silence >= SILENCE_SECONDS * SAMPLE_RATE || this.samples >= MAX_SENTENCE_SECONDS * SAMPLE_RATE);
  }

  get previewReady() { return this.hasSpeech && this.sincePreview >= PREVIEW_SECONDS * SAMPLE_RATE; }

  audio() {
    const out = new Int16Array(this.samples);
    let o = 0;
    for (const c of this.chunks) { out.set(c, o); o += c.length; }
    return out;
  }

  snapshot() { this.sincePreview = 0; return this.audio(); }

  /** Remove and return the finished sentence (null if it held no speech). */
  take() {
    const audio = this.hasSpeech ? this.audio() : null;
    this.reset();
    return audio;
  }
}

async function transcribeClip(int16) {
  const res = await fetch("/api/transcribe", {
    method: "POST",
    headers: { "Content-Type": "application/octet-stream" },
    body: int16.buffer,
  });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(typeof body.detail === "string" ? body.detail : `Transcription failed (${res.status})`);
  }
  return (await res.json()).text || "";
}

// ---------------------------------------------------------------- recording
async function startRecording({ append }) {
  if (rec) return;
  showMsg("");
  if (!append) savedItem = null;
  prefixText = append && savedItem ? savedItem.text : "";
  lastSegments = [];
  timerEl.textContent = "00:00";
  renderTranscript({ cursor: true });
  setState("connecting", "Starting microphone…");

  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
  } catch (err) {
    setState(savedItem ? "done" : "idle", savedItem ? "Saved to history" : "Tap the mic and start speaking");
    renderTranscript(); // drop the typing cursor
    showMsg(`Microphone access failed: ${err.message}. Allow the microphone for this site and try again.`, "error");
    return;
  }

  const ctx = new AudioContext();
  await ctx.audioWorklet.addModule("static/pcm-worklet.js");
  const source = ctx.createMediaStreamSource(stream);
  const node = new AudioWorkletNode(ctx, "pcm-downsampler");
  source.connect(node);

  const current = {
    ctx, stream, node,
    appendTo: append && savedItem ? savedItem.id : null,
    splitter: new SentenceSplitter(),
    sentences: [],        // finished sentence texts
    preview: "",          // text of the sentence in progress
    finals: [],           // finished sentences waiting for /api/transcribe
    busy: false,          // one request at a time keeps the server load predictable
    generation: 0,        // bumped when a sentence finishes, so a late preview is ignored
    stopping: false, released: false,
    startedAt: Date.now(), timerId: 0, firstSpeechAt: null,
  };
  rec = current;
  current.timerId = setInterval(() => updateTimer(current), 250);
  setState("listening", "Listening…");

  node.port.onmessage = ({ data }) => {
    if (current.stopping) return;
    pushLevel(data.level);
    const int16 = new Int16Array(data.pcm);
    current.splitter.feed(int16);
    if (current.splitter.hasSpeech && current.firstSpeechAt === null) current.firstSpeechAt = Date.now();
    if (current.splitter.sentenceReady) queueSentence(current);
    pump(current);
    if (Date.now() - current.startedAt > MAX_RECORDING_SECONDS * 1000) {
      showMsg("Maximum recording length reached.");
      stopRecording();
    }
  };
}

function queueSentence(r) {
  const audio = r.splitter.take();
  if (audio) {
    r.finals.push(audio);
    r.generation += 1;
  }
}

function showLive(r) {
  lastSegments = r.sentences.map((text) => ({ text, final: true }));
  if (r.preview) lastSegments.push({ text: r.preview, final: false });
  renderTranscript({ cursor: !r.stopping });
}

/** Send the next request: finished sentences first, otherwise a live preview. */
async function pump(r) {
  if (r.busy) return;
  if (r.finals.length) {
    r.busy = true;
    const audio = r.finals.shift();
    try {
      const text = await transcribeClip(audio);
      if (text) r.sentences.push(text);
    } catch (err) {
      showMsg(`Part of the audio couldn't be transcribed: ${err.message}`, "error");
    }
    r.preview = "";
    r.busy = false;
    showLive(r);
    pump(r);
    return;
  }
  if (!r.stopping && r.splitter.previewReady) {
    r.busy = true;
    const gen = r.generation;
    try {
      const text = await transcribeClip(r.splitter.snapshot());
      if (gen === r.generation && !r.stopping) r.preview = text;
    } catch {
      /* a failed preview is harmless: the final pass will run */
    }
    r.busy = false;
    showLive(r);
    pump(r);
    return;
  }
  if (r.stopping && !r.finals.length) finishRecording(r);
}

function stopRecording() {
  if (!rec || rec.stopping) return;
  const r = rec;
  r.stopping = true;
  setState("finishing", "Finishing…");
  releaseAudio(r);
  queueSentence(r);   // whatever was said since the last pause
  r.preview = "";
  showLive(r);
  pump(r);            // finishes once every queued sentence is transcribed
}

async function finishRecording(r) {
  if (r.finished) return;
  r.finished = true;
  const text = r.sentences.join(" ").trim();
  if (rec === r) rec = null;
  lastSegments = [];

  if (!text) {
    renderTranscript();
    if (savedItem) setState("done", "No new speech detected");
    else {
      setState("idle", "Tap the mic and start speaking");
      showMsg("No speech was detected, so nothing was saved.");
    }
    return;
  }

  const duration = r.firstSpeechAt ? (Date.now() - r.firstSpeechAt) / 1000 : 0;
  try {
    const item = await api("/api/recordings", {
      method: "POST",
      body: JSON.stringify({ text, duration_seconds: Math.round(duration * 10) / 10, append_to: r.appendTo }),
    });
    savedItem = item;
    prefixText = item.text; // the server returns the full (possibly appended) text
    renderTranscript();
    setState("done", "Saved to history");
  } catch (err) {
    prefixText = [prefixText, text].filter(Boolean).join(" ");
    renderTranscript();
    showMsg(`Could not save the transcript: ${err.message}`, "error");
    setState("error", "Not saved");
  }
}

function releaseAudio(r) {
  if (r.released) return;
  r.released = true;
  clearInterval(r.timerId);
  r.stream.getTracks().forEach((t) => t.stop());
  if (r.ctx.state !== "closed") r.ctx.close();
  resetWave();
}

function updateTimer(r) {
  const s = Math.floor((Date.now() - r.startedAt) / 1000);
  timerEl.textContent = `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
}

// ---------------------------------------------------------------- copy to clipboard
async function writeClipboard(text) {
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    // Fallback for browsers/contexts without the async clipboard API.
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.append(ta);
    ta.select();
    document.execCommand("copy");
    ta.remove();
  }
}

let copyTimer = 0;
async function copyTranscript() {
  const text = transcriptText();
  if (!text) return;
  await writeClipboard(text);
  copyBtn.classList.add("copied");
  copyBtn.querySelector("use").setAttribute("href", "#i-check");
  copyBtn.querySelector("span").textContent = "Copied";
  clearTimeout(copyTimer);
  copyTimer = setTimeout(() => {
    copyBtn.classList.remove("copied");
    copyBtn.querySelector("use").setAttribute("href", "#i-copy");
    copyBtn.querySelector("span").textContent = "Copy";
  }, 1800);
}

setState("idle");

// ---------------------------------------------------------------- history dashboard (CRUD)
const listEl = $("#historyList");
const searchEl = $("#search");
const pageInfo = $("#pageInfo");
const prevBtn = $("#prevBtn");
const nextBtn = $("#nextBtn");
const PAGE_SIZE = 10;
let page = 1;
let searchTimer = 0;

searchEl.addEventListener("input", () => {
  clearTimeout(searchTimer);
  searchTimer = setTimeout(() => { page = 1; loadHistory(); }, 300);
});
prevBtn.addEventListener("click", () => { page -= 1; loadHistory(); });
nextBtn.addEventListener("click", () => { page += 1; loadHistory(); });

async function api(path, options = {}) {
  const res = await fetch(path, { headers: { "Content-Type": "application/json" }, ...options });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(typeof body.detail === "string" ? body.detail : `Request failed (${res.status})`);
  }
  return res.status === 204 ? null : res.json();
}

async function loadHistory() {
  const params = new URLSearchParams({ page, size: PAGE_SIZE });
  if (searchEl.value.trim()) params.set("q", searchEl.value.trim());
  try {
    const data = await api(`/api/transcriptions?${params}`);
    const pages = Math.max(1, Math.ceil(data.total / PAGE_SIZE));
    if (page > pages) { page = pages; return loadHistory(); }
    renderList(data.items);
    pageInfo.textContent = `${data.total} item${data.total === 1 ? "" : "s"} · page ${page} of ${pages}`;
    prevBtn.disabled = page <= 1;
    nextBtn.disabled = page >= pages;
  } catch (err) {
    listEl.innerHTML = "";
    listEl.append(el("div", "empty-rows", `Could not load history: ${err.message}`));
  }
}

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
}

function button(label, cls, onClick) {
  const b = el("button", `btn sm ${cls}`, label);
  b.type = "button";
  b.addEventListener("click", onClick);
  return b;
}

function iconButton(iconId, label, cls, onClick) {
  const b = document.createElement("button");
  b.type = "button";
  b.className = `icon-only ${cls || ""}`.trim();
  b.setAttribute("aria-label", label);
  b.title = label;
  b.innerHTML = `<svg width="16" height="16"><use href="#${iconId}"/></svg>`;
  b.addEventListener("click", (e) => { e.stopPropagation(); onClick(b); });
  return b;
}

function friendlyDate(iso) {
  const d = new Date(iso);
  const now = new Date();
  const diffMs = now - d;
  const diffMin = Math.floor(diffMs / 60000);
  if (diffMin < 1) return "just now";
  if (diffMin < 60) return `${diffMin} min ago`;
  const diffHr = Math.floor(diffMin / 60);
  if (diffHr < 24 && d.toDateString() === now.toDateString()) return `today, ${d.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" })}`;
  const yesterday = new Date(now); yesterday.setDate(now.getDate() - 1);
  if (d.toDateString() === yesterday.toDateString()) return `yesterday, ${d.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" })}`;
  const sameYear = d.getFullYear() === now.getFullYear();
  return d.toLocaleDateString([], sameYear ? { month: "short", day: "numeric" } : { month: "short", day: "numeric", year: "numeric" });
}

function renderList(items) {
  listEl.innerHTML = "";
  if (!items.length) {
    const empty = el("div", "empty-rows");
    empty.innerHTML = searchEl.value
      ? `<p>No transcripts match <b>${searchEl.value.replace(/</g, "&lt;")}</b>.</p>`
      : `<p>Nothing here yet. Record something on the <b>Live</b> tab.</p>`;
    listEl.append(empty);
    return;
  }

  for (const item of items) {
    const row = el("article", "row");
    row.dataset.playId = `item-${item.id}`;

    // left: round play button driven by the player bar
    const play = document.createElement("button");
    play.type = "button";
    play.className = "row-play listen-btn";
    play.dataset.playId = `item-${item.id}`;
    play.setAttribute("aria-label", "Listen to transcript");
    play.innerHTML = `<svg width="14" height="14"><use href="#i-play"/></svg>`;
    play.addEventListener("click", () => Player.play(`item-${item.id}`, item.title, item.text));
    syncListenButton(play, Player.state);

    // middle: title, snippet, meta
    const body = el("div", "row-body");
    body.append(el("b", "row-title", item.title || "Untitled"));
    body.append(el("p", "row-text", item.text || "(empty)"));
    const meta = el("div", "row-meta");
    meta.append(el("span", "", friendlyDate(item.created_at)));
    if (item.duration_seconds) {
      meta.append(el("span", "sep", "·"));
      meta.append(el("span", "", `${item.duration_seconds}s`));
    }
    body.append(meta);

    // right: icon-only secondary actions (hover-revealed on desktop)
    const actions = el("div", "row-actions");
    actions.append(
      iconButton("i-copy", "Copy", "", async (b) => {
        await writeClipboard(item.text);
        b.classList.add("copied");
        b.querySelector("use").setAttribute("href", "#i-check");
        setTimeout(() => { b.classList.remove("copied"); b.querySelector("use").setAttribute("href", "#i-copy"); }, 1500);
        toast("Copied");
      }),
      iconButton("i-pencil", "Edit", "", () => openEditor(item)),
      iconButton("i-trash", "Delete", "danger", () => removeItem(item)),
    );

    row.append(play, body, actions);
    listEl.append(row);
  }
}

async function removeItem(item) {
  const ok = await confirmDialog({
    title: "Delete transcript?",
    message: `“${item.title}” will be permanently removed from your history. This can't be undone.`,
    confirmLabel: "Delete",
  });
  if (!ok) return;
  try {
    await api(`/api/transcriptions/${item.id}`, { method: "DELETE" });
    loadHistory();
  } catch (err) {
    toast(`Couldn't delete: ${err.message}`);
  }
}

// ---------------------------------------------------------------- confirm dialog
// Styled replacement for window.confirm(); resolves true when the user confirms.
const confirmEl = $("#confirmDialog");
function confirmDialog({ title, message, confirmLabel = "OK" }) {
  $("#confirmTitle").textContent = title;
  $("#confirmMessage").textContent = message;
  $("#confirmOk").textContent = confirmLabel;
  confirmEl.returnValue = "cancel";
  confirmEl.showModal();
  $("#confirmCancel").focus(); // safe default for a destructive action
  return new Promise((resolve) => {
    confirmEl.addEventListener("close", () => resolve(confirmEl.returnValue === "ok"), { once: true });
  });
}
// clicking the dimmed backdrop cancels
confirmEl.addEventListener("click", (e) => { if (e.target === confirmEl) confirmEl.close("cancel"); });

// ---------------------------------------------------------------- create / edit dialog
const dialog = $("#editDialog");
const form = $("#editForm");
// form.elements, not form.title: HTMLFormElement already has a `title` property.
const fields = { title: form.elements.namedItem("title"), text: form.elements.namedItem("text") };
let editing = null; // null = create

$("#newBtn").addEventListener("click", () => openEditor(null));
$("#cancelEdit").addEventListener("click", () => dialog.close());

function openEditor(item) {
  editing = item;
  $("#editTitle").textContent = item ? "Edit transcription" : "New transcription";
  fields.title.value = item ? item.title : "";
  fields.text.value = item ? item.text : "";
  dialog.showModal();
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const body = JSON.stringify({ title: fields.title.value.trim() || "Untitled", text: fields.text.value });
  try {
    if (editing) await api(`/api/transcriptions/${editing.id}`, { method: "PUT", body });
    else await api("/api/transcriptions", { method: "POST", body });
    dialog.close();
    loadHistory();
  } catch (err) {
    toast(`Couldn't save: ${err.message}`);
  }
});

// ---------------------------------------------------------------- read aloud (player bar, see player.js)
function syncListenButton(b, st) {
  const active = st.id === b.dataset.playId;
  const playing = active && st.playing;
  b.classList.toggle("playing", playing || (active && st.paused));
  const useEl = b.querySelector("use");
  if (useEl) useEl.setAttribute("href", playing ? "#i-pause" : "#i-play");
  b.setAttribute("aria-label", playing ? "Pause" : active && st.paused ? "Resume" : "Listen to transcript");
}

Player.onChange((st) => {
  document.querySelectorAll(".listen-btn").forEach((b) => syncListenButton(b, st));
  document.querySelectorAll(".row[data-play-id]").forEach((r) => r.classList.toggle("now-playing", r.dataset.playId === st.id));
  const live = st.id === "live";
  listenBtn.querySelector("span").textContent = live && st.playing ? "Pause" : live && st.paused ? "Resume" : "Listen";
  listenBtn.querySelector("use").setAttribute("href", live && st.playing ? "#i-pause" : "#i-speaker");
});
