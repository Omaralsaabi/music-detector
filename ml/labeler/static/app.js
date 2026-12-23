// Musicless music labeller. Plain JS, no build step. One clip at a time: listen, mark music, done.
"use strict";

const $ = (id) => document.getElementById(id);
const FPS = 100;
const TYPES = ["music", "singing", "unsure"];
const MIN_REGION = 0.2;

const state = {
  clips: [], genres: [], current: null,
  meta: null, pred: null, spec: null, frames: 0, duration: 0,
  regions: [], notes: "", status: "new", language: "", genre: "",
  listened: [],            // one flag per second heard
  type: "music", selected: -1, recording: null,
  view: { start: 0, span: 30 },
  drag: null, saveTimer: null, lastSaved: "",
};

const audio = new Audio();
audio.preload = "auto";
audio.preservesPitch = true;
let audioContext = null, gainNode = null, boostDb = 0;

// MARK: Colours from the stylesheet

function css(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }
function rgb(hex) { const n = parseInt(hex.slice(1), 16); return [(n >> 16) & 255, (n >> 8) & 255, n & 255]; }
let palette = null;
function makePalette() {
  const paper = rgb(css("--paper")), ink = rgb(css("--ink")), muted = rgb(css("--muted"));
  const lut = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    // paper -> muted -> ink, eased so quiet detail stays visible
    const [a, b, u] = t < 0.55 ? [paper, muted, t / 0.55] : [muted, ink, (t - 0.55) / 0.45];
    for (let c = 0; c < 3; c++) lut[i * 3 + c] = a[c] + (b[c] - a[c]) * Math.pow(u, 0.9);
  }
  palette = { lut, paper: css("--paper"), soft: css("--soft"), line: css("--line"), ink: css("--ink"),
    muted: css("--muted"), music: css("--music"), singing: css("--singing"), unsure: css("--unsure") };
}
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { makePalette(); overviewCache = null; draw(); });

// MARK: Server

async function api(path, options) {
  const response = await fetch(path, options);
  if (!response.ok && response.status !== 409) throw new Error(`${path}: ${response.status}`);
  return response;
}

async function loadClips() {
  const data = await (await api("/api/clips")).json();
  state.clips = data.clips;
  state.genres = data.genres;
  fillGenres();
  renderList();
  renderProgress();
  if (!state.clips.length) {
    $("empty").hidden = false;
    $("editor").hidden = true;
  } else if (!state.current) {
    const next = state.clips.find((c) => c.status === "in-progress") || state.clips.find((c) => c.status === "new") || state.clips[0];
    await openClip(next.id);
  }
}

function fillGenres() {
  for (const select of [$("genre"), $("addGenre")]) {
    if (select.options.length) continue;
    select.append(new Option("—", ""));
    for (const g of state.genres) select.append(new Option(g.replace("-", " "), g));
  }
}

async function openClip(id) {
  await flushSave();
  stopRecording(false);
  const data = await (await api(`/api/clips/${id}`)).json();
  const spec = new Uint8Array(await (await api(`/api/clips/${id}/spec`)).arrayBuffer());
  state.current = id;
  state.meta = data.meta;
  state.pred = data.pred;
  state.spec = spec;
  state.frames = Math.floor(spec.length / 80);
  state.duration = data.meta.source.duration;
  const labels = data.labels || {};
  state.regions = (labels.regions || []).map((r) => ({ ...r }));
  state.notes = labels.notes || "";
  state.status = labels.status || "new";
  state.language = labels.language || data.meta.language || "";
  state.genre = labels.genre || data.meta.genre || "";
  const seconds = Math.ceil(state.duration);
  state.listened = Array.from({ length: seconds }, (_, i) => !!(labels.listened || [])[i]);
  state.selected = -1;
  state.view = { start: 0, span: Math.min(state.view.span, Math.max(10, state.duration)) };
  overviewCache = null;

  audio.src = `/api/clips/${id}/audio`;
  audio.currentTime = 0;
  $("empty").hidden = true;
  $("editor").hidden = false;
  $("clipTitle").textContent = data.meta.source.title || id;
  const src = data.meta.source;
  if (src.kind === "youtube") {
    $("clipLink").href = `https://www.youtube.com/watch?v=${src.videoId}&t=${Math.floor(src.start)}s`;
    $("clipLink").textContent = `youtube.com/watch?v=${src.videoId}`;
  } else {
    $("clipLink").removeAttribute("href");
    $("clipLink").textContent = src.file || "";
  }
  $("clipInfo").textContent = `· from ${clock(src.start)} · ${clock(state.duration)} long${src.channel ? " · " + src.channel : ""}`;
  $("language").value = state.language;
  $("genre").value = state.genre;
  $("notes").value = state.notes;
  $("saved").textContent = labels.updated ? `Saved ${labels.updated.replace("T", " ")}` : "";
  renderList();
  renderRegions();
  resize();
}

function labelsPayload() {
  const heard = state.listened.filter(Boolean).length;
  return {
    regions: state.regions, notes: state.notes, status: state.status, language: state.language, genre: state.genre,
    annotator: $("annotator").value.trim(), coverage: state.listened.length ? heard / state.listened.length : 0,
    listened: state.listened.map((x) => (x ? 1 : 0)),
  };
}

function scheduleSave() {
  if (!state.current) return;
  if (state.status === "new") state.status = "in-progress";
  clearTimeout(state.saveTimer);
  $("saved").textContent = "Saving…";
  state.saveTimer = setTimeout(save, 500);
}

async function save() {
  clearTimeout(state.saveTimer);
  state.saveTimer = null;
  if (!state.current) return;
  const id = state.current;
  try {
    const response = await api(`/api/clips/${id}/labels`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(labelsPayload()),
    });
    const result = await response.json();
    if (state.current === id) $("saved").textContent = `Saved ${result.saved.split("T")[1]}`;
    const item = state.clips.find((c) => c.id === id);
    if (item) {
      Object.assign(item, { status: state.status, regions: state.regions.length, language: state.language, genre: state.genre,
        coverage: labelsPayload().coverage });
      renderList();
      renderProgress();
    }
  } catch (error) {
    $("saved").textContent = "Not saved: is the server running?";
  }
}

async function flushSave() { if (state.saveTimer) await save(); }

// MARK: Sidebar

function renderList() {
  const filter = $("filter").value;
  const list = $("clipList");
  list.innerHTML = "";
  for (const clip of state.clips) {
    if (filter === "todo" && (clip.status === "done" || clip.status === "skipped")) continue;
    if (filter === "done" && clip.status !== "done") continue;
    if (filter === "skipped" && clip.status !== "skipped") continue;
    const li = document.createElement("li");
    li.className = clip.id === state.current ? "current" : "";
    li.innerHTML = `<span class="status ${clip.status}"></span><span class="name"></span><span class="meta"></span>`;
    li.querySelector(".name").textContent = clip.title || clip.id;
    const bits = [`from ${clock(clip.start)}`, clock(clip.duration)];
    if (clip.language) bits.push(clip.language);
    if (clip.regions) bits.push(`${clip.regions} mark${clip.regions === 1 ? "" : "s"}`);
    li.querySelector(".meta").textContent = bits.join(" · ");
    li.onclick = () => openClip(clip.id);
    list.append(li);
  }
}

function renderProgress() {
  const done = state.clips.filter((c) => c.status === "done");
  const seconds = done.reduce((s, c) => s + c.duration, 0);
  $("progress").textContent = state.clips.length
    ? `${done.length} of ${state.clips.length} clips done · ${hours(seconds)} labelled`
    : "";
}

// MARK: Regions

function insertRegion(region) {
  // A new mark replaces whatever it overlaps, then same-type neighbours merge.
  const out = [];
  for (const r of state.regions) {
    if (r.end <= region.start || r.start >= region.end) { out.push(r); continue; }
    if (r.start < region.start) out.push({ ...r, end: region.start });
    if (r.end > region.end) out.push({ ...r, start: region.end });
  }
  out.push(region);
  out.sort((a, b) => a.start - b.start);
  const merged = [];
  for (const r of out) {
    const last = merged[merged.length - 1];
    if (last && last.label === r.label && r.start - last.end < 0.05) last.end = Math.max(last.end, r.end);
    else if (r.end - r.start >= 0.05) merged.push({ ...r });
  }
  state.regions = merged;
  // Not selected: picking another type next must not retype the mark just drawn.
  state.selected = -1;
  changed();
}

function deleteRegion(index) {
  if (index < 0 || index >= state.regions.length) return;
  state.regions.splice(index, 1);
  state.selected = -1;
  changed();
}

function changed() {
  renderRegions();
  draw();
  scheduleSave();
}

function renderRegions() {
  const body = $("regionRows");
  body.innerHTML = "";
  state.regions.forEach((r, i) => {
    const tr = document.createElement("tr");
    if (i === state.selected) tr.className = "selected";
    tr.innerHTML = `<td><input value="${clock(r.start, true)}"></td><td><input value="${clock(r.end, true)}"></td>
      <td><select>${TYPES.map((t) => `<option value="${t}" ${t === r.label ? "selected" : ""}>${typeName(t)}</option>`).join("")}</select></td>
      <td><button class="jump" title="Play from here">▶</button><button class="del" title="Delete">×</button></td>`;
    const [from, to] = tr.querySelectorAll("input");
    from.onchange = () => { const v = parseClock(from.value); if (v !== null && v < r.end) { r.start = Math.max(0, v); changed(); } else from.value = clock(r.start, true); };
    to.onchange = () => { const v = parseClock(to.value); if (v !== null && v > r.start) { r.end = Math.min(state.duration, v); changed(); } else to.value = clock(r.end, true); };
    tr.querySelector("select").onchange = (e) => { r.label = e.target.value; changed(); };
    tr.querySelector(".del").onclick = () => deleteRegion(i);
    tr.querySelector(".jump").onclick = () => { seek(Math.max(0, r.start - 1)); play(); };
    tr.onclick = (e) => { if (e.target.tagName === "TD") { state.selected = i; renderRegions(); draw(); } };
    body.append(tr);
  });
  $("noRegions").hidden = state.regions.length > 0;
}

function suggest() {
  if (!state.pred) return;
  if (state.regions.length && !confirm("Replace your marks with the model's guesses?")) return;
  const music = state.pred.music.map((v) => v / 255), singing = state.pred.singing.map((v) => v / 255);
  const regions = [];
  for (const [a, b] of segments(music)) regions.push({ start: a / FPS, end: b / FPS, label: "music" });
  const voiceOnly = singing.map((v, i) => (music[i] < 0.5 ? v : 0));
  for (const [a, b] of segments(voiceOnly)) regions.push({ start: a / FPS, end: b / FPS, label: "singing" });
  state.regions = [];
  for (const r of regions.sort((x, y) => x.start - y.start)) insertRegion(r);
  state.selected = -1;
  changed();
}

// Same rule as the app's MusicGate: runs ≥ 0.3 s at ≥ 0.5, gaps < 0.5 s merged.
function segments(values, threshold = 0.5, minimumRun = 30, mergeGap = 50) {
  const runs = [];
  let start = -1;
  values.forEach((v, i) => {
    if (v >= threshold) { if (start < 0) start = i; } else if (start >= 0) { runs.push([start, i]); start = -1; }
  });
  if (start >= 0) runs.push([start, values.length]);
  const merged = [];
  for (const r of runs) {
    const last = merged[merged.length - 1];
    if (last && r[0] - last[1] < mergeGap) last[1] = r[1]; else merged.push([...r]);
  }
  return merged.filter(([a, b]) => b - a >= minimumRun);
}

// MARK: Recording with the keyboard

function toggleRecording(type) {
  if (state.recording) {
    const same = state.recording.label === type;
    stopRecording(true);
    if (same) return;
  }
  state.type = type;
  renderTypes();
  state.recording = { label: type, start: audio.currentTime };
  $("recording").hidden = false;
  $("recording").textContent = `● Marking ${typeName(type).toLowerCase()} from ${clock(audio.currentTime, true)}: press ${type[0].toUpperCase()} to end`;
  if (audio.paused) play();
}

function stopRecording(keep) {
  if (!state.recording) return;
  const { label, start } = state.recording;
  state.recording = null;
  $("recording").hidden = true;
  const end = audio.currentTime;
  if (keep && Math.abs(end - start) >= MIN_REGION) insertRegion({ start: Math.min(start, end), end: Math.max(start, end), label });
  draw();
}

function renderTypes() {
  document.querySelectorAll(".chip").forEach((c) => c.classList.toggle("on", c.dataset.type === state.type));
}

// MARK: Playback

function ensureAudioGraph() {
  if (audioContext) return;
  audioContext = new AudioContext();
  const source = audioContext.createMediaElementSource(audio);
  gainNode = audioContext.createGain();
  source.connect(gainNode).connect(audioContext.destination);
  setBoost(boostDb);
}

function play() { ensureAudioGraph(); audioContext.resume(); audio.play(); }
function togglePlay() { if (audio.paused) play(); else audio.pause(); }
function seek(t) { audio.currentTime = Math.max(0, Math.min(state.duration, t)); follow(true); draw(); }
function setBoost(db) {
  boostDb = db;
  if (gainNode) gainNode.gain.value = Math.pow(10, db / 20);
  setSeg("boost", db);
}
function setSpeed(v) { audio.playbackRate = v; setSeg("speed", v); }
function setZoom(span) {
  const center = audio.currentTime;
  state.view.span = Math.max(5, Math.min(Math.max(10, state.duration), span));
  state.view.start = Math.max(0, Math.min(state.duration - state.view.span, center - state.view.span / 2));
  setSeg("zoom", span);
  draw();
}
function setSeg(id, value) {
  document.querySelectorAll(`#${id} button`).forEach((b) => b.classList.toggle("on", parseFloat(b.dataset.v) === value));
}

audio.addEventListener("play", () => { $("play").textContent = "❚❚"; tick(); });
audio.addEventListener("pause", () => { $("play").textContent = "▶"; draw(); });
audio.addEventListener("ended", () => { stopRecording(true); });

function tick() {
  if (audio.paused) return;
  const second = Math.floor(audio.currentTime);
  if (second < state.listened.length && !state.listened[second]) {
    state.listened[second] = true;
    if (second % 10 === 0) scheduleSave();
  }
  follow(false);
  draw();
  requestAnimationFrame(tick);
}

// Keep the playhead in view: page forward when it passes 85% of the view.
function follow(center) {
  const t = audio.currentTime, v = state.view;
  if (center && (t < v.start || t > v.start + v.span)) v.start = t - v.span * 0.2;
  else if (t > v.start + v.span * 0.85 || t < v.start) v.start = t - v.span * 0.1;
  v.start = Math.max(0, Math.min(Math.max(0, state.duration - v.span), v.start));
}

// MARK: Drawing

const overview = $("overview"), detail = $("detail");
let overviewCache = null;
const LANES = { spec: [0, 0.62], pred: [0.62, 0.8], marks: [0.8, 0.93], ruler: [0.93, 1] };

function resize() {
  const dpr = window.devicePixelRatio || 1;
  for (const c of [overview, detail]) {
    c.width = Math.round(c.clientWidth * dpr);
    c.height = Math.round(c.clientHeight * dpr);
  }
  overviewCache = null;
  draw();
}
window.addEventListener("resize", resize);

function draw() {
  if (!state.current || !palette) return;
  drawOverview();
  drawDetail();
  const t = audio.currentTime;
  $("time").textContent = `${clock(t, true)} / ${clock(state.duration)}`;
  const heard = state.listened.filter(Boolean).length;
  $("coverage").textContent = state.listened.length ? `Heard ${Math.round((100 * heard) / state.listened.length)}%` : "";
}

function spectrogramImage(width, height, t0, t1) {
  // Columns sample the loudest frame in their span; rows are the 80 mel bands, low at the bottom.
  const image = new ImageData(width, 80);
  const f0 = t0 * FPS, perColumn = ((t1 - t0) * FPS) / width;
  for (let x = 0; x < width; x++) {
    const a = Math.floor(f0 + x * perColumn), b = Math.max(a + 1, Math.floor(f0 + (x + 1) * perColumn));
    for (let bin = 0; bin < 80; bin++) {
      let v = 0;
      for (let f = a; f < b && f < state.frames; f++) if (f >= 0) v = Math.max(v, state.spec[f * 80 + bin]);
      const o = ((79 - bin) * width + x) * 4;
      image.data[o] = palette.lut[v * 3]; image.data[o + 1] = palette.lut[v * 3 + 1]; image.data[o + 2] = palette.lut[v * 3 + 2];
      image.data[o + 3] = 255;
    }
  }
  const canvas = document.createElement("canvas");
  canvas.width = width; canvas.height = 80;
  canvas.getContext("2d").putImageData(image, 0, 0);
  return canvas;
}

function drawOverview() {
  const g = overview.getContext("2d"), W = overview.width, H = overview.height;
  if (!overviewCache || overviewCache.width !== W) overviewCache = spectrogramImage(W, H, 0, state.duration);
  g.imageSmoothingEnabled = true;
  g.drawImage(overviewCache, 0, 0, W, H * 0.7);
  g.fillStyle = palette.soft;
  g.fillRect(0, H * 0.7, W, H * 0.3);
  const x = (t) => (t / state.duration) * W;
  drawPredictionBand(g, 0, state.duration, W, H * 0.7, H * 0.15);
  for (const r of state.regions) {
    g.fillStyle = palette[r.label];
    g.fillRect(x(r.start), H * 0.85, Math.max(1, x(r.end) - x(r.start)), H * 0.15);
  }
  g.strokeStyle = palette.ink;
  g.lineWidth = 1.5 * (window.devicePixelRatio || 1);
  g.strokeRect(x(state.view.start), 1, x(state.view.start + state.view.span) - x(state.view.start), H - 2);
  g.fillStyle = palette.music;
  g.fillRect(x(audio.currentTime) - 1, 0, 2, H);
}

function drawPredictionBand(g, t0, t1, W, y, h) {
  // A strip whose darkness is the model's music probability.
  if (!state.pred) return;
  const music = state.pred.music, step = ((t1 - t0) * FPS) / W;
  g.fillStyle = palette.music;
  for (let px = 0; px < W; px++) {
    let v = 0;
    for (let f = Math.floor(t0 * FPS + px * step); f < Math.floor(t0 * FPS + (px + 1) * step) + 1 && f < music.length; f++) v = Math.max(v, music[f] || 0);
    if (v < 128) continue;
    g.globalAlpha = 0.25 + (0.6 * (v - 128)) / 127;
    g.fillRect(px, y, 1, h);
  }
  g.globalAlpha = 1;
}

function drawDetail() {
  const g = detail.getContext("2d"), W = detail.width, H = detail.height, dpr = window.devicePixelRatio || 1;
  const { start: t0, span } = state.view, t1 = t0 + span;
  const x = (t) => ((t - t0) / span) * W;
  const lane = (name) => [LANES[name][0] * H, (LANES[name][1] - LANES[name][0]) * H];
  g.clearRect(0, 0, W, H);

  // Spectrogram
  const [sy, sh] = lane("spec");
  g.imageSmoothingEnabled = true;
  g.drawImage(spectrogramImage(Math.min(W, 1600), sh, t0, t1), 0, sy, W, sh);

  // Model: music (filled), singing (line), speech (faint line), 0.5 guide
  const [py, ph] = lane("pred");
  g.fillStyle = palette.soft;
  g.fillRect(0, py, W, ph);
  g.strokeStyle = palette.line;
  g.setLineDash([4 * dpr, 4 * dpr]);
  g.beginPath(); g.moveTo(0, py + ph / 2); g.lineTo(W, py + ph / 2); g.stroke();
  g.setLineDash([]);
  if (state.pred) {
    curve(g, state.pred.speech, t0, t1, W, py, ph, palette.muted, 0.6, false);
    curve(g, state.pred.singing, t0, t1, W, py, ph, palette.singing, 1.2, false);
    curve(g, state.pred.music, t0, t1, W, py, ph, palette.music, 1.6, true);
  }
  g.fillStyle = palette.muted;
  g.font = `${11 * dpr}px -apple-system, system-ui, sans-serif`;
  g.fillText("model: music", 6 * dpr, py + 12 * dpr);

  // Marks
  const [my, mh] = lane("marks");
  g.fillStyle = palette.paper;
  g.fillRect(0, my, W, mh);
  g.strokeStyle = palette.line;
  g.beginPath(); g.moveTo(0, my + 0.5); g.lineTo(W, my + 0.5); g.stroke();
  state.regions.forEach((r, i) => {
    if (r.end < t0 || r.start > t1) return;
    const a = Math.max(0, x(r.start)), b = Math.min(W, x(r.end));
    g.fillStyle = palette[r.label];
    g.globalAlpha = i === state.selected ? 0.95 : 0.7;
    roundRect(g, a, my + 4 * dpr, Math.max(2, b - a), mh - 8 * dpr, 5 * dpr);
    g.globalAlpha = 1;
    if (i === state.selected) { g.strokeStyle = palette.ink; g.lineWidth = 2 * dpr; g.stroke(); g.lineWidth = 1; }
    if (b - a > 60 * dpr) { g.fillStyle = palette.paper; g.fillText(typeName(r.label), a + 6 * dpr, my + mh / 2 + 4 * dpr); }
  });
  const pending = state.recording ? { start: state.recording.start, end: audio.currentTime, label: state.recording.label }
    : state.drag && state.drag.mode === "create" ? { start: state.drag.from, end: state.drag.to, label: state.type } : null;
  if (pending) {
    const a = x(Math.min(pending.start, pending.end)), b = x(Math.max(pending.start, pending.end));
    g.fillStyle = palette[pending.label];
    g.globalAlpha = 0.35;
    roundRect(g, a, my + 4 * dpr, Math.max(2, b - a), mh - 8 * dpr, 5 * dpr);
    g.globalAlpha = 1;
  }
  g.fillStyle = palette.muted;
  if (!state.regions.length && !pending) g.fillText("marks: drag here, or press M while listening", 6 * dpr, my + mh / 2 + 4 * dpr);

  // Ruler
  const [ry, rh] = lane("ruler");
  g.fillStyle = palette.soft;
  g.fillRect(0, ry, W, rh);
  const step = span <= 12 ? 1 : span <= 40 ? 5 : span <= 120 ? 10 : 30;
  g.fillStyle = palette.muted;
  for (let t = Math.ceil(t0 / step) * step; t <= t1; t += step) {
    g.fillRect(x(t), ry, 1, rh * 0.35);
    g.fillText(clock(t), x(t) + 3 * dpr, ry + rh * 0.8);
  }

  // Playhead
  g.fillStyle = palette.ink;
  g.fillRect(x(audio.currentTime) - dpr, 0, 2 * dpr, H);
}

function curve(g, values, t0, t1, W, y, h, color, width, fill) {
  const dpr = window.devicePixelRatio || 1, step = ((t1 - t0) * FPS) / W;
  g.beginPath();
  for (let px = 0; px <= W; px += 2) {
    const f = Math.floor(t0 * FPS + px * step);
    const v = f >= 0 && f < values.length ? values[f] / 255 : 0;
    const yy = y + h - v * (h - 2 * dpr) - dpr;
    if (px === 0) g.moveTo(px, yy); else g.lineTo(px, yy);
  }
  g.strokeStyle = color;
  g.lineWidth = width * dpr;
  g.stroke();
  if (fill) {
    g.lineTo(W, y + h); g.lineTo(0, y + h); g.closePath();
    g.fillStyle = color; g.globalAlpha = 0.18; g.fill(); g.globalAlpha = 1;
  }
  g.lineWidth = 1;
}

function roundRect(g, x, y, w, h, r) {
  g.beginPath();
  g.roundRect ? g.roundRect(x, y, w, h, Math.min(r, w / 2)) : g.rect(x, y, w, h);
  g.fill();
}

// MARK: Mouse

function timeAt(event, canvas) {
  const rect = canvas.getBoundingClientRect();
  const fraction = (event.clientX - rect.left) / rect.width;
  return canvas === overview ? fraction * state.duration : state.view.start + fraction * state.view.span;
}
function laneAt(event) {
  const rect = detail.getBoundingClientRect();
  const f = (event.clientY - rect.top) / rect.height;
  return Object.keys(LANES).find((k) => f >= LANES[k][0] && f < LANES[k][1]) || "ruler";
}
function edgeAt(t) {
  const tolerance = (6 / detail.clientWidth) * state.view.span;
  for (let i = 0; i < state.regions.length; i++) {
    const r = state.regions[i];
    if (Math.abs(t - r.start) < tolerance) return { index: i, edge: "start" };
    if (Math.abs(t - r.end) < tolerance) return { index: i, edge: "end" };
  }
  return null;
}

overview.addEventListener("mousedown", (e) => {
  const move = (ev) => { const t = timeAt(ev, overview); state.view.start = Math.max(0, Math.min(state.duration - state.view.span, t - state.view.span / 2)); draw(); };
  move(e);
  seek(timeAt(e, overview));
  const up = () => { window.removeEventListener("mousemove", move); window.removeEventListener("mouseup", up); };
  window.addEventListener("mousemove", move);
  window.addEventListener("mouseup", up);
});

detail.addEventListener("mousedown", (e) => {
  const t = timeAt(e, detail);
  if (laneAt(e) !== "marks") { seek(t); return; }
  const edge = edgeAt(t);
  if (edge) {
    state.drag = { mode: "resize", ...edge };
    state.selected = edge.index;
  } else {
    const inside = state.regions.findIndex((r) => t >= r.start && t <= r.end);
    if (inside >= 0) { state.selected = inside; renderRegions(); draw(); return; }
    state.drag = { mode: "create", from: t, to: t };
    state.selected = -1;
  }
  const move = (ev) => {
    const tt = Math.max(0, Math.min(state.duration, timeAt(ev, detail)));
    if (state.drag.mode === "create") state.drag.to = tt;
    else {
      const r = state.regions[state.drag.index];
      if (state.drag.edge === "start") r.start = Math.min(tt, r.end - 0.05); else r.end = Math.max(tt, r.start + 0.05);
    }
    draw();
  };
  const up = () => {
    window.removeEventListener("mousemove", move);
    window.removeEventListener("mouseup", up);
    const drag = state.drag;
    state.drag = null;
    if (drag.mode === "create") {
      const a = Math.min(drag.from, drag.to), b = Math.max(drag.from, drag.to);
      if (b - a >= MIN_REGION) insertRegion({ start: a, end: b, label: state.type }); else draw();
    } else {
      const r = state.regions.splice(drag.index, 1)[0];
      insertRegion(r);
    }
  };
  window.addEventListener("mousemove", move);
  window.addEventListener("mouseup", up);
});

detail.addEventListener("mousemove", (e) => {
  if (state.drag) return;
  detail.style.cursor = laneAt(e) === "marks" ? (edgeAt(timeAt(e, detail)) ? "ew-resize" : "crosshair") : "pointer";
});

detail.addEventListener("wheel", (e) => {
  e.preventDefault();
  if (e.ctrlKey || e.metaKey) {
    const t = timeAt(e, detail), factor = Math.exp(e.deltaY * 0.01);
    const span = Math.max(5, Math.min(Math.max(10, state.duration), state.view.span * factor));
    state.view.start = Math.max(0, Math.min(state.duration - span, t - ((t - state.view.start) / state.view.span) * span));
    state.view.span = span;
    setSeg("zoom", -1);
  } else {
    const delta = (Math.abs(e.deltaX) > Math.abs(e.deltaY) ? e.deltaX : e.deltaY) / detail.clientWidth * state.view.span;
    state.view.start = Math.max(0, Math.min(state.duration - state.view.span, state.view.start + delta));
  }
  draw();
}, { passive: false });

// MARK: Keyboard

document.addEventListener("keydown", (e) => {
  if (["INPUT", "TEXTAREA", "SELECT"].includes(e.target.tagName) || document.querySelector("dialog[open]")) return;
  if (!state.current) return;
  const key = e.key.toLowerCase();
  if (e.key === " ") { e.preventDefault(); togglePlay(); }
  else if (e.key === "ArrowLeft") { e.preventDefault(); seek(audio.currentTime - (e.shiftKey ? 10 : 2)); }
  else if (e.key === "ArrowRight") { e.preventDefault(); seek(audio.currentTime + (e.shiftKey ? 10 : 2)); }
  else if (key === "m" || key === "n" || key === "u") { e.preventDefault(); toggleRecording({ m: "music", n: "singing", u: "unsure" }[key]); }
  else if (e.key === "Escape") { if (state.recording) stopRecording(false); else { state.selected = -1; renderRegions(); draw(); } }
  else if (e.key === "Delete" || e.key === "Backspace") { e.preventDefault(); deleteRegion(state.selected); }
  else if (["1", "2", "3", "4"].includes(e.key)) setSpeed([1, 1.25, 1.5, 2][Number(e.key) - 1]);
  else if (key === "b") setBoost([0, 6, 12, 18][([0, 6, 12, 18].indexOf(boostDb) + 1) % 4]);
  else if (key === "z") setZoom(state.view.span / 2);
  else if (key === "x") setZoom(state.view.span * 2);
  else if (key === "a") suggest();
  else if (e.key === "Enter") { e.preventDefault(); finish("done"); }
  else if (e.key === "?") $("helpDialog").showModal();
});

// MARK: Finish

async function finish(status) {
  if (status === "done") {
    stopRecording(true);
    const heard = state.listened.filter(Boolean).length / Math.max(1, state.listened.length);
    if (heard < 0.9 && !confirm(`You have heard ${Math.round(heard * 100)}% of this clip. Mark it done anyway?`)) return;
  }
  state.status = status;
  await save();
  audio.pause();
  const index = state.clips.findIndex((c) => c.id === state.current);
  const next = state.clips.slice(index + 1).concat(state.clips.slice(0, index))
    .find((c) => c.status === "new" || c.status === "in-progress");
  if (next) openClip(next.id); else { renderList(); alert("All clips are labelled. Thank you!"); }
}

// MARK: Adding videos

let jobTimer = null;
async function startJob(event) {
  event.preventDefault();
  const body = {
    sources: $("sources").value, minutes: $("minutes").value, excerpts: $("excerpts").value,
    language: $("addLanguage").value, genre: $("addGenre").value,
  };
  if (!body.sources.trim()) return;
  const response = await api("/api/jobs", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  if (response.status === 409) alert("Still adding the previous videos; wait for them to finish.");
  $("jobLog").hidden = false;
  $("addStart").disabled = true;
  pollJob();
}
async function pollJob() {
  clearTimeout(jobTimer);
  const status = await (await api("/api/jobs")).json();
  $("jobLog").textContent = status.lines.join("\n");
  $("jobLog").scrollTop = $("jobLog").scrollHeight;
  if (status.running) jobTimer = setTimeout(pollJob, 1000);
  else { $("addStart").disabled = false; $("sources").value = ""; loadClips(); }
}

// MARK: Helpers

function clock(seconds, tenths = false) {
  // Round first, so 59.97 s shows as 1:00.0, not 0:60.0.
  seconds = tenths ? Math.round(Math.max(0, seconds || 0) * 10) / 10 : Math.floor(Math.max(0, seconds || 0));
  const m = Math.floor(seconds / 60), s = seconds - m * 60;
  const h = Math.floor(m / 60);
  const ss = tenths ? s.toFixed(1).padStart(4, "0") : String(Math.floor(s)).padStart(2, "0");
  return h ? `${h}:${String(m % 60).padStart(2, "0")}:${ss}` : `${m}:${ss}`;
}
function parseClock(text) {
  const parts = text.trim().split(":").map(Number);
  if (parts.some((p) => Number.isNaN(p))) return null;
  return parts.reduce((total, p) => total * 60 + p, 0);
}
function hours(seconds) {
  const h = Math.floor(seconds / 3600), m = Math.round((seconds % 3600) / 60);
  return h ? `${h} h ${m} min` : `${m} min`;
}
function typeName(t) { return { music: "Music", singing: "Nasheed / recitation", unsure: "Unsure" }[t]; }

// MARK: Wiring

$("play").onclick = togglePlay;
document.querySelectorAll("#speed button").forEach((b) => (b.onclick = () => setSpeed(parseFloat(b.dataset.v))));
document.querySelectorAll("#boost button").forEach((b) => (b.onclick = () => { ensureAudioGraph(); setBoost(parseFloat(b.dataset.v)); }));
document.querySelectorAll("#zoom button").forEach((b) => (b.onclick = () => setZoom(parseFloat(b.dataset.v))));
document.querySelectorAll(".chip").forEach((c) => (c.onclick = () => {
  state.type = c.dataset.type;
  renderTypes();
  if (state.selected >= 0) { state.regions[state.selected].label = state.type; changed(); }
}));
$("suggest").onclick = suggest;
$("clear").onclick = () => { if (state.regions.length && confirm("Delete every mark in this clip?")) { state.regions = []; state.selected = -1; changed(); } };
$("done").onclick = () => finish("done");
$("skip").onclick = () => finish("skipped");
$("notes").oninput = (e) => { state.notes = e.target.value; scheduleSave(); };
$("language").onchange = (e) => { state.language = e.target.value; scheduleSave(); };
$("genre").onchange = (e) => { state.genre = e.target.value; scheduleSave(); };
$("filter").onchange = renderList;
$("annotator").value = localStorage.getItem("annotator") || "";
$("annotator").oninput = (e) => localStorage.setItem("annotator", e.target.value);
for (const id of ["addButton", "emptyAdd"]) $(id).onclick = () => { $("addDialog").showModal(); pollJob(); };
$("addStart").onclick = startJob;
$("helpButton").onclick = () => $("helpDialog").showModal();
window.addEventListener("beforeunload", () => { if (state.saveTimer) navigator.sendBeacon?.(`/api/clips/${state.current}/labels`, new Blob([JSON.stringify(labelsPayload())], { type: "application/json" })); });

makePalette();
loadClips().then(() => { if (!localStorage.getItem("seenGuide")) { localStorage.setItem("seenGuide", "1"); $("helpDialog").showModal(); } });
