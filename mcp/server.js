/**
 * Jasmeet AI Connect  v3.0
 * Express + Groq (text + Whisper) + FFmpeg + MCP (Streamable HTTP)
 * Node.js 20+ (ES modules)
 *
 * - Looks at the uploaded video itself and decides 9:16 (vertical) or 16:9 (horizontal).
 *   It never needs to ask the user for the aspect ratio.
 * - Long audio is transcribed in chunks, long transcripts are compressed before planning.
 * - Every tool returns a clear message on failure instead of crashing the server.
 */

import express from "express";
import cors from "cors";
import multer from "multer";
import fs from "node:fs/promises";
import { constants as FS } from "node:fs";
import path from "node:path";
import os from "node:os";
import crypto from "node:crypto";
import { execFile } from "node:child_process";
import { promisify } from "node:util";
import Groq from "groq-sdk";
import ffmpegPath from "ffmpeg-static";

import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StreamableHTTPServerTransport } from "@modelcontextprotocol/sdk/server/streamableHttp.js";
import { z } from "zod";

// Never let one bad request kill the whole server.
process.on("unhandledRejection", err => console.error("unhandledRejection:", err));
process.on("uncaughtException", err => console.error("uncaughtException:", err));

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------
const VERSION = "3.0.0";
const PORT = Number(process.env.PORT) || 10000;
const API_TOKEN = process.env.MCP_AUTH_TOKEN || "";
const GROQ_API_KEY = process.env.GROQ_API_KEY || "";
const MAX_UPLOAD_MB = Number(process.env.MAX_UPLOAD_MB) || 2048;
const TEXT_MODEL = process.env.GROQ_TEXT_MODEL || "openai/gpt-oss-120b";
const VISION_MODEL = process.env.GROQ_VISION_MODEL || "meta-llama/llama-4-scout-17b-16e-instruct";
const WHISPER_MODEL = process.env.GROQ_WHISPER_MODEL || "whisper-large-v3-turbo";

// Upload folder. Set UPLOAD_DIR to a mounted persistent disk (for example /var/data/uploads)
// so uploads survive restarts. If the folder is not writable we fall back to the temp folder.
async function pickUploadDir() {
  const fallback = path.join(os.tmpdir(), "jasmeet-ai-uploads");
  const wanted = process.env.UPLOAD_DIR || fallback;
  try {
    await fs.mkdir(wanted, { recursive: true });
    await fs.access(wanted, FS.W_OK);
    return wanted;
  } catch (e) {
    console.warn("UPLOAD_DIR not usable (" + wanted + "): " + e.message + ". Using " + fallback);
    await fs.mkdir(fallback, { recursive: true });
    return fallback;
  }
}
const UPLOAD_DIR = await pickUploadDir();

// ===== VIDEO-CORE-START =====
const run = promisify(execFile);
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));

function ff(args, timeout = 300000) {
  if (!ffmpegPath) throw new Error("FFmpeg binary is not available on this server.");
  return run(ffmpegPath, ["-hide_banner", "-nostdin", ...args], { timeout, maxBuffer: 20 * 1024 * 1024 });
}

// Run fn over items with at most `limit` running at once; results keep the input order.
async function mapLimit(items, limit, fn) {
  const results = new Array(items.length);
  let next = 0;
  const workers = Array.from({ length: Math.min(limit, items.length) }, async () => {
    while (true) {
      const i = next++;
      if (i >= items.length) return;
      results[i] = await fn(items[i], i);
    }
  });
  await Promise.all(workers);
  return results;
}

function uploadedPath(fileId) {
  const id = String(fileId || "");
  const name = path.basename(id);
  if (!name || name !== id || name.startsWith(".")) throw new Error("Invalid file ID.");
  return path.join(UPLOAD_DIR, name);
}

const KNOWN_ASPECTS = [["9:16", 9 / 16], ["4:5", 4 / 5], ["1:1", 1], ["4:3", 4 / 3], ["16:9", 16 / 9], ["21:9", 21 / 9]];

function nearestAspect(ratio) {
  let best = KNOWN_ASPECTS[0];
  for (const a of KNOWN_ASPECTS) {
    if (Math.abs(Math.log(ratio / a[1])) < Math.abs(Math.log(ratio / best[1]))) best = a;
  }
  return best[0];
}

// ratio = displayed width / displayed height (after rotation and pixel aspect fix)
function classify(ratio) {
  if (!ratio || !Number.isFinite(ratio)) return { orientation: "unknown", aspectLabel: "unknown", ratio: 0 };
  return {
    orientation: ratio <= 1.05 ? "vertical" : "horizontal",
    aspectLabel: nearestAspect(ratio),
    ratio
  };
}

// Reads the text that "ffmpeg -i file" prints and works out duration, size, rotation and orientation.
function parseProbe(out) {
  const text = String(out || "");
  const dm = text.match(/Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)/);
  const duration = dm ? Number(dm[1]) * 3600 + Number(dm[2]) * 60 + Number(dm[3]) : 0;
  const hasAudio = /Stream #[^\n]*Audio:/.test(text);
  const vline = (text.match(/Stream #[^\n]*Video:[^\n]*/) || [""])[0];
  const hasVideo = vline.length > 0;

  let width = 0;
  let height = 0;
  const wh = vline.match(/[,\s](\d{2,5})x(\d{2,5})(?=[\s,\[])/);
  if (wh) { width = Number(wh[1]); height = Number(wh[2]); }

  let sar = 1;
  const sm = vline.match(/SAR\s+(\d+):(\d+)/);
  if (sm && Number(sm[1]) > 0 && Number(sm[2]) > 0) sar = Number(sm[1]) / Number(sm[2]);

  const fm = vline.match(/(\d+(?:\.\d+)?)\s*fps/);
  const fps = fm ? Number(fm[1]) : 0;

  // Phones often store a landscape frame plus a rotation flag. FFmpeg applies it when it decodes frames.
  let rotation = 0;
  const r1 = text.match(/displaymatrix:\s*rotation of\s*(-?\d+(?:\.\d+)?)\s*degrees/i);
  const r2 = text.match(/\brotate\s*:\s*(-?\d+)/i);
  if (r1) rotation = parseFloat(r1[1]);
  else if (r2) rotation = parseInt(r2[1], 10);
  rotation = ((Math.round(rotation) % 360) + 360) % 360;

  let shownW = width * sar;
  let shownH = height;
  if (rotation === 90 || rotation === 270) [shownW, shownH] = [shownH, shownW];
  const ratio = shownW && shownH ? shownW / shownH : 0;

  return {
    duration, hasVideo, hasAudio, fps, rotation,
    width: Math.round(shownW), height: Math.round(shownH),
    ...classify(ratio)
  };
}

async function probe(filePath) {
  let out = "";
  try {
    out = (await ff(["-i", filePath], 60000)).stderr || "";
  } catch (e) {
    // FFmpeg exits with an error when no output file is given, but stderr still holds the stream info.
    out = e.stderr || "";
    if (!out && e.code) throw e;
  }
  return parseProbe(out);
}

async function videoInfo(fileId) {
  const p = uploadedPath(fileId);
  let st;
  try {
    st = await fs.stat(p);
  } catch {
    throw new Error("File nahi mili: " + fileId + ". list_videos se sahi fileId lo. Server restart ke baad temporary files saaf ho jaati hain, to dobara upload karna padega.");
  }
  const info = await probe(p);
  return { fileId: path.basename(p), path: p, sizeBytes: st.size, ...info };
}

// Picks frame times across [start, end], grabs one small JPEG per time, keeps the order.
async function extractFrames(filePath, info, count, start, end) {
  if (!info.hasVideo || !info.duration) throw new Error("Is file mein readable video nahi mili.");
  const from = Math.max(0, Math.min(start ?? 0, info.duration));
  const to = Math.min(end ?? info.duration, info.duration);
  if (to <= from) throw new Error("endSeconds, startSeconds se bada hona chahiye.");

  // Longest side 640 px; the frame comes out upright because FFmpeg applies the rotation flag.
  const scale = info.orientation === "horizontal" ? "scale=640:-2" : "scale=-2:640";
  const times = Array.from({ length: count }, (_, i) => from + ((i + 0.5) * (to - from)) / count);

  const frames = await mapLimit(times, 3, async t => {
    const jpg = path.join(UPLOAD_DIR, crypto.randomUUID() + ".jpg");
    try {
      await ff(["-ss", t.toFixed(2), "-i", filePath, "-frames:v", "1", "-vf", scale, "-q:v", "5", "-y", jpg], 60000);
      return { t, data: (await fs.readFile(jpg)).toString("base64") };
    } catch {
      return { t, data: null };
    } finally {
      await fs.rm(jpg, { force: true });
    }
  });

  const items = [];
  for (const f of frames) {
    if (f.data) {
      items.push({ type: "text", text: "Frame at " + f.t.toFixed(1) + "s" });
      items.push({ type: "image", data: f.data, mimeType: "image/jpeg" });
    } else {
      items.push({ type: "text", text: "Frame at " + f.t.toFixed(1) + "s could not be read." });
    }
  }
  return { items, from, to };
}

// Cuts the audio into mono 32 kbps MP3 chunks (default 15 minutes each) so every chunk is far below Groq's file limit.
async function splitAudio(filePath, startSeconds, endSeconds, chunkSeconds = 900) {
  const id = crypto.randomUUID();
  const args = [];
  if (startSeconds > 0) args.push("-ss", String(startSeconds));
  args.push("-i", filePath);
  if (endSeconds != null) args.push("-t", String(endSeconds - startSeconds));
  args.push("-vn", "-ac", "1", "-ar", "16000", "-b:a", "32k",
    "-f", "segment", "-segment_time", String(chunkSeconds), "-reset_timestamps", "1",
    "-y", path.join(UPLOAD_DIR, id + "_%03d.mp3"));
  try {
    await ff(args, 900000);
  } catch (e) {
    await removeParts(id);
    throw e;
  }
  const names = (await fs.readdir(UPLOAD_DIR)).filter(n => n.startsWith(id + "_") && n.endsWith(".mp3")).sort();
  return { id, files: names.map(n => path.join(UPLOAD_DIR, n)), chunkSeconds };
}

async function removeParts(id) {
  try {
    const names = (await fs.readdir(UPLOAD_DIR)).filter(n => n.startsWith(id + "_"));
    await Promise.all(names.map(n => fs.rm(path.join(UPLOAD_DIR, n), { force: true })));
  } catch { /* nothing to clean */ }
}
// ===== VIDEO-CORE-END =====

// Leftover temp files (frames, audio chunks) older than 30 minutes are removed.
async function cleanupTemp() {
  try {
    const now = Date.now();
    for (const n of await fs.readdir(UPLOAD_DIR)) {
      if (!(n.endsWith(".jpg") || /_\d{3}\.mp3$/.test(n))) continue;
      const p = path.join(UPLOAD_DIR, n);
      const st = await fs.stat(p).catch(() => null);
      if (st && now - st.mtimeMs > 30 * 60 * 1000) await fs.rm(p, { force: true });
    }
  } catch { /* ignore */ }
}
await cleanupTemp();
setInterval(cleanupTemp, 60 * 60 * 1000).unref();

// ---------------------------------------------------------------------------
// Format profiles: what to do for 9:16 and for 16:9
// ---------------------------------------------------------------------------
const FORMAT_PROFILES = {
  vertical: {
    key: "vertical",
    label: "9:16 vertical (Shorts / Reels / TikTok)",
    canvas: "1080x1920",
    guide: [
      "Canvas 1080x1920 (9:16). Keep the subject in the centre 60% of the frame.",
      "Keep all text inside the safe zone: leave about 12% free at the top and about 22% at the bottom for app buttons and caption bars.",
      "Captions: big and bold, 2-3 words per line, max 2 lines, placed around 55-65% of the screen height, highlight the key word.",
      "Hook headline in the first 1-3 seconds, large, in the upper-middle area (below the top 12%).",
      "Pacing: a visual change (cut, zoom, B-roll or text pop) every 1.5-3 seconds; punch-in zooms of 105-115%.",
      "B-roll fills the full frame, or use a stacked split layout (top = visual, bottom = speaker or graphic).",
      "Export: H.264 MP4, 1080x1920, 30 fps, 12-16 Mbps, AAC 192 kbps, loudness about -14 LUFS.",
      "Cover frame 1080x1920 with the headline inside the safe zone."
    ]
  },
  horizontal: {
    key: "horizontal",
    label: "16:9 horizontal (YouTube long video)",
    canvas: "1920x1080",
    guide: [
      "Canvas 1920x1080 (16:9). Use rule-of-thirds framing and keep titles inside the central 90% (action safe).",
      "Captions: lower third, 1-2 lines, up to about 42 characters per line, about 8-12% above the bottom edge.",
      "Hook headline in the first 3-5 seconds, then a title card for each new section.",
      "Pacing: a visual change every 3-6 seconds (cut, B-roll, zoom or graphic); a little breathing room between points is fine.",
      "Use B-roll overlays, lower thirds, side-by-side comparisons and animated charts or maps where the topic needs them.",
      "Export: H.264 MP4, 1920x1080, 30 fps (or the source fps), 10-16 Mbps, AAC 192 kbps, loudness about -14 LUFS.",
      "Thumbnail 1280x720 (16:9), under 2 MB, large high-contrast text of at most 3-4 words."
    ]
  }
};

function makeFormat(kind, source, extra = {}) {
  const p = FORMAT_PROFILES[kind === "horizontal" ? "horizontal" : "vertical"];
  return { ...p, source, ...extra };
}

// Decides the format without ever asking the user.
// Order: explicit choice > the real video (fileId) > platform/style words > duration > default vertical.
async function resolveFormat({ fileId, orientation, platform = "", style = "", durationSeconds } = {}) {
  const o = String(orientation || "auto").toLowerCase().replace(/\s/g, "");
  if (o === "9:16" || o === "vertical") return makeFormat("vertical", "caller chose 9:16");
  if (o === "16:9" || o === "horizontal") return makeFormat("horizontal", "caller chose 16:9");

  let note = "";
  if (fileId) {
    try {
      const info = await videoInfo(fileId);
      if (info.hasVideo && info.orientation !== "unknown") {
        return makeFormat(info.orientation, "detected from the video itself: " + info.width + "x" + info.height + " (" + info.aspectLabel + ")", { detected: info });
      }
    } catch (e) {
      note = " (fileId could not be read: " + e.message + ")";
    }
  }
  const hint = (String(platform) + " " + String(style)).toLowerCase();
  if (/short|reel|tiktok|vertical|9\s*:\s*16/.test(hint)) return makeFormat("vertical", "platform/style words" + note);
  if (/16\s*:\s*9|horizontal|landscape|long[\s-]?form|long video|youtube video/.test(hint)) return makeFormat("horizontal", "platform/style words" + note);
  if (Number.isFinite(durationSeconds)) return makeFormat(durationSeconds > 75 ? "horizontal" : "vertical", "target duration " + durationSeconds + "s" + note);
  return makeFormat("vertical", "default, no video given" + note);
}

// ---------------------------------------------------------------------------
// Editing apps catalog (suggestion list only; server does NOT control these apps)
// ---------------------------------------------------------------------------
const EDITING_APPS = [
  { id: 1,  name: "Alight Motion", bestFor: "motion graphics, keyframe animation" },
  { id: 2,  name: "Node Video", bestFor: "advanced mobile editing, color grading" },
  { id: 3,  name: "VN Video Editor", bestFor: "free, no-watermark, quick editing" },
  { id: 4,  name: "KineMaster", bestFor: "layers, chroma key, mobile editing" },
  { id: 5,  name: "Adobe Premiere (mobile)", bestFor: "pro workflow on phone" },
  { id: 6,  name: "Edits by Instagram", bestFor: "Reels editing" },
  { id: 7,  name: "InShot", bestFor: "quick cuts, Shorts, music" },
  { id: 8,  name: "YouTube Create", bestFor: "free YouTube/Shorts editing" },
  { id: 9,  name: "Adobe Firefly", bestFor: "AI images/video generation" },
  { id: 10, name: "PowerDirector", bestFor: "effects, templates" },
  { id: 11, name: "Filmora", bestFor: "easy effects and templates" },
  { id: 12, name: "Renderforest", bestFor: "intros, promo and explainer videos" },
  { id: 13, name: "Viggle", bestFor: "AI character animation" },
  { id: 14, name: "FlipaClip", bestFor: "2D frame-by-frame animation" },
  { id: 15, name: "Prisma3D", bestFor: "3D modeling and animation" },
  { id: 16, name: "TweenCraft", bestFor: "keyframe/tween animation" },
  { id: 17, name: "Picsart", bestFor: "photo/video editing, stickers" },
  { id: 18, name: "Canva", bestFor: "templates, thumbnails, simple videos" },
  { id: 19, name: "remove.bg", bestFor: "image background removal" },
  { id: 20, name: "Background Eraser Video Editor", bestFor: "video background removal" },
  { id: 21, name: "HyperFrames", bestFor: "HTML-based motion graphics videos" }
];

const APPS_GUIDE = EDITING_APPS.map(a => a.id + ". " + a.name + " - " + a.bestFor).join("\n");

function searchApps(q) {
  const t = String(q || "").trim().toLowerCase();
  if (!t) return EDITING_APPS;
  return EDITING_APPS.filter(a => (a.name + " " + a.bestFor).toLowerCase().includes(t));
}

// ---------------------------------------------------------------------------
// Groq: text generation and speech to text
// ---------------------------------------------------------------------------
const groq = GROQ_API_KEY ? new Groq({ apiKey: GROQ_API_KEY, maxRetries: 3, timeout: 120000 }) : null;

const SYSTEM_PROMPT =
  "You are Jasmeet AI Connect, a professional video editing and content creation assistant. " +
  "Give practical, structured, COMPLETE answers: finish every section you start. " +
  "Write all captions, on-screen text, hooks and scripts in Roman English / Roman Hinglish only. Never use Devanagari script. " +
  "Never ask the user which aspect ratio to use: the format is already decided for you.";

async function groqChat({ system = SYSTEM_PROMPT, prompt = "", messages = null, maxTokens = 7000, temperature = 0.7 } = {}) {
  if (!groq) throw new Error("GROQ_API_KEY Render ke Environment Variables mein set nahi hai.");
  const body = {
    model: TEXT_MODEL,
    messages: [{ role: "system", content: system }, ...(messages || [{ role: "user", content: prompt }])],
    temperature,
    max_completion_tokens: maxTokens
  };
  // gpt-oss models spend tokens on hidden reasoning; "low" keeps the answer from being cut off.
  if (/gpt-oss/i.test(TEXT_MODEL)) body.reasoning_effort = "low";

  const resp = await groq.chat.completions.create(body);
  const choice = resp.choices?.[0];
  const text = (choice?.message?.content || "").trim();
  if (!text) throw new Error("Model ne khaali jawab diya (finish_reason: " + (choice?.finish_reason || "unknown") + "). Dobara try karo.");
  return choice.finish_reason === "length"
    ? text + "\n\n[Note: output limit par ruk gaya. 'continue' bolo ya section chhota karo.]"
    : text;
}

// Very long transcripts are compressed part by part first, so the plan prompt stays inside Groq's limits.
async function fitTranscript(raw) {
  const t = String(raw || "").trim();
  if (t.length <= 12000) return t;

  const windows = [];
  let cur = [];
  let size = 0;
  for (const line of t.split("\n")) {
    if (size + line.length > 9000 && cur.length) { windows.push(cur.join("\n")); cur = []; size = 0; }
    cur.push(line);
    size += line.length + 1;
  }
  if (cur.length) windows.push(cur.join("\n"));

  if (windows.length > 14) {
    return t.slice(0, 6000) + "\n...[beech ka hissa bahut lamba tha, chhota kiya gaya]...\n" + t.slice(-5000);
  }
  const parts = [];
  for (const w of windows) {
    try {
      parts.push(await groqChat({
        system: "You compress video transcripts. Keep timestamps. Roman letters only.",
        prompt: "Compress this transcript part into its key beats with timestamps, strongest quotable lines and any facts or numbers. Max 1500 characters.\n\n" + w,
        maxTokens: 1200,
        temperature: 0.2
      }));
    } catch {
      parts.push(w.slice(0, 800));
    }
    await sleep(800);
  }
  return "(Lamba transcript " + windows.length + " parts mein compress kiya gaya, order same hai)\n" + parts.join("\n---\n");
}

// Groq returns 429/5xx sometimes. Retry with the wait Groq asks for (max 25 s per wait).
async function fetchRetry(makeRequest, tries = 4) {
  let last;
  for (let a = 0; a < tries; a++) {
    let r;
    try {
      r = await makeRequest();
    } catch (e) {
      last = e;
      await sleep(1500 * (a + 1));
      continue;
    }
    if (r.ok) return r;
    const body = (await r.text()).slice(0, 300);
    last = new Error("Groq error " + r.status + ": " + body);
    if (r.status !== 429 && r.status < 500) throw last;
    const ra = parseFloat(r.headers.get("retry-after"));
    await sleep(Math.min(Number.isFinite(ra) ? ra * 1000 : 2000 * (a + 1), 25000));
  }
  throw last;
}

async function whisper(buffer, hinglish) {
  const r = await fetchRetry(() => {
    const form = new FormData();
    form.append("file", new Blob([buffer], { type: "audio/mpeg" }), "audio.