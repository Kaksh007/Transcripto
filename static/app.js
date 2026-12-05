"use strict";

// Backend location. Empty = same origin. Set window.APP_CONFIG.apiBase in config.js when the
// frontend is hosted separately (e.g. Vercel) from the backend (e.g. Hugging Face Spaces).
const API_BASE = ((window.APP_CONFIG && window.APP_CONFIG.apiBase) || "").replace(/\/$/, "");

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
const engineBadge = $("#engineBadge");

let engine = "whisper";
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

// ---------------------------------------------------------------- recording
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

async function startRecording({ append }) {
  if (rec) return;
  showMsg("");
  if (!append) savedItem = null;
  prefixText = append && savedItem ? savedItem.text : "";
  lastSegments = [];
  timerEl.textContent = "00:00";
  renderTranscript({ cursor: true });
  setState("connecting", "Connecting…");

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

  const base = new URL(API_BASE || location.origin);
  const proto = base.protocol === "https:" ? "wss" : "ws";
  const query = append && savedItem ? `?append_to=${savedItem.id}` : "";
  const ws = new WebSocket(`${proto}://${base.host}/ws/transcribe${query}`);
  ws.binaryType = "arraybuffer";

  const current = { ws, ctx, stream, node, startedAt: 0, timerId: 0, ready: false, queue: [], stopping: false, finished: false };
  rec = current;

  node.port.onmessage = ({ data }) => {
    if (!current.stopping) pushLevel(data.level);
    if (current.stopping) return;
    if (current.ready && ws.readyState === WebSocket.OPEN) ws.send(data.pcm);
    else if (current.queue.length < 50) current.queue.push(data.pcm); // up to 5 s before the engine is ready
  };

  ws.onmessage = (ev) => handleMessage(current, JSON.parse(ev.data));
  ws.onclose = () => {
    teardown(current);
    if (!current.finished) {
      setState("error", "Connection lost");
      showMsg("The connection to the server closed unexpectedly. Please try again.", "error");
    }
  };
  ws.onerror = () => {};
}

function handleMessage(current, msg) {
  switch (msg.type) {
    case "ready":
      current.ready = true;
      current.queue.forEach((buf) => current.ws.send(buf));
      current.queue = [];
      current.startedAt = Date.now();
      current.timerId = setInterval(() => updateTimer(current), 250);
      setState("listening", msg.engine === "hybrid" ? "Listening… (high-quality mode)" : "Listening…");
      break;

    case "partial":
      lastSegments = msg.segments || [{ text: msg.text, final: false }];
      renderTranscript({ cursor: !current.stopping });
      if (current.stopping && msg.pending) {
        statusEl.textContent = `Polishing ${msg.pending} sentence${msg.pending === 1 ? "" : "s"}…`;
      }
      break;

    case "info":
      showMsg(msg.message);
      break;

    case "saved":
      current.finished = true;
      savedItem = msg.item;
      prefixText = msg.item.text; // the server returns the full (possibly appended) text
      lastSegments = [];
      renderTranscript();
      setState("done", "Saved to history");
      break;

    case "empty":
      current.finished = true;
      lastSegments = [];
      renderTranscript();
      if (savedItem) setState("done", "No new speech detected");
      else {
        setState("idle", "Tap the mic and start speaking");
        showMsg("No speech was detected, so nothing was saved.");
      }
      break;

    case "error":
      current.finished = true;
      showMsg(msg.message, "error");
      setState("error", "Something went wrong");
      break;
  }
}

function stopRecording() {
  if (!rec || rec.stopping) return;
  rec.stopping = true;
  setState("finishing", "Finishing…");
  releaseAudio(rec);
  renderTranscript();
  if (rec.ws.readyState === WebSocket.OPEN) rec.ws.send(JSON.stringify({ type: "stop" }));
  else teardown(rec);
}

function releaseAudio(r) {
  if (r.released) return;
  r.released = true;
  clearInterval(r.timerId);
  r.stream.getTracks().forEach((t) => t.stop());
  if (r.ctx.state !== "closed") r.ctx.close();
  resetWave();
}

function teardown(r) {
  releaseAudio(r);
  if (rec === r) rec = null;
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

// ---------------------------------------------------------------- engine badge
(async () => {
  try {
    const health = await (await fetch(`${API_BASE}/api/health`)).json();
    engine = health.engine;
    const labels = {
      whisper: "Fast mode · EN",
      hybrid: "हिंदी + English",
      gemini: "Gemini Live",
    };
    engineBadge.textContent = labels[engine] || engine;
    engineBadge.title = {
      whisper: "Swift model: fast, romanised Hinglish",
      hybrid: "Swift live preview, then Srota rewrites each sentence in Devanagari + English",
      gemini: "Gemini Live API",
    }[engine] || "";
    engineBadge.hidden = false;
  } catch {
    /* badge is optional */
  }
})();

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
  const res = await fetch(API_BASE + path, { headers: { "Content-Type": "application/json" }, ...options });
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
    listEl.append(el("div", "empty", `Could not load history: ${err.message}`));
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
  if (!confirm(`Delete “${item.title}”? This cannot be undone.`)) return;
  try {
    await api(`/api/transcriptions/${item.id}`, { method: "DELETE" });
    loadHistory();
  } catch (err) {
    alert(err.message);
  }
}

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
    alert(err.message);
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
