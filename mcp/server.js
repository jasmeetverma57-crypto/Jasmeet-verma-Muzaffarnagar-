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
const { id, files, chunkSeconds } = await splitAudio(filePath, start, end);
  if (!files.length) throw new Error("Audio nikal nahi paya.");

  const began = Date.now();
  const lines = [];
  let note = "";
  let nextStart = null;
  try {
    for (let i = 0; i < files.length; i++) {
      if (i > 0 && Date.now() - began > HEAR_BUDGET_MS) {
        nextStart = start + i * chunkSeconds;
        note = "Time budget khatam. Aage ke liye startSeconds=" + nextStart + " ke saath dobara chalao.";
        break;
      }
      try {
        const data = await whisper(await fs.readFile(files[i]), hinglish);
        const offset = start + i * chunkSeconds;
        const segs = (data.segments || []).filter(x => String(x.text || "").trim());
        if (segs.length) {
          for (const x of segs) {
            lines.push("[" + (x.start + offset).toFixed(1) + "s - " + (x.end + offset).toFixed(1) + "s] " + x.text.trim());
          }
        } else if (data.text && data.text.trim()) {
          lines.push("[" + offset.toFixed(1) + "s] " + data.text.trim());
        }
      } catch (e) {
        nextStart = start + i * chunkSeconds;
        note = "Part " + (i + 1) + "/" + files.length + " fail hua (" + e.message + "). Yahan tak ka transcript neeche hai. startSeconds=" + nextStart + " se dobara try karo.";
        break;
      }
    }
  } finally {
    await removeParts(id);
  }

  let finalLines = lines;
  if (lines.length) {
    finalLines = await romanizeLines(lines);
    if (finalLines.some(l => DEVANAGARI.test(l))) {
      note += (note ? " " : "") + "Kuch lines Devanagari mein reh gayi (auto Roman conversion fail hua).";
    }
  }
  return { lines: finalLines, note, nextStart };
}

// ---------------------------------------------------------------------------
// Prompt builders (shared by the MCP tools and the REST endpoints)
// ---------------------------------------------------------------------------
function formatBlock(fmt) {
  return "VIDEO FORMAT (already decided by the server, never ask the user about it): " + fmt.label + ", canvas " + fmt.canvas +
    ". Decided because: " + fmt.source + ".\nFormat rules to follow:\n" + fmt.guide.map(g => "- " + g).join("\n");
}

// A transcript made by hear_video has [12.3s - 15.8s] stamps; the last one tells how long the video is.
function guessDuration(transcript) {
  let max = 0;
  for (const m of String(transcript || "").matchAll(/\[(\d+(?:\.\d+)?)s\s*-\s*(\d+(?:\.\d+)?)s\]/g)) {
    max = Math.max(max, Number(m[2]));
  }
  return max > 0 ? max : undefined;
}

function decideKind({ platform = "", durationSeconds, format }) {
  const f = String(format || "auto").toLowerCase();
  if (f === "short" || f === "long") return f;
  const hint = String(platform).toLowerCase();
  if (/short|reel|tiktok|vertical|9\s*:\s*16/.test(hint)) return "short";
  if (/long|16\s*:\s*9|horizontal|landscape|youtube video/.test(hint)) return "long";
  return Number.isFinite(durationSeconds) && durationSeconds > 75 ? "long" : "short";
}

function scriptPrompt({ topic, platform, secs, language, kind, fmt }) {
  return "Write a viral " + (kind === "long" ? "YouTube LONG video" : "YouTube SHORT") + " script.\n\n" +
    "Topic: " + topic + "\nPlatform: " + platform + "\nTarget length: " + secs + " seconds\n" +
    "Language: " + language + " (Roman letters only, never Devanagari)\n\n" + formatBlock(fmt) + "\n\n" +
    "Return exactly these parts, in this order, and finish all of them:\n" +
    "1. BEST HOOK: one final hook line for the first 3 seconds.\n" +
    "2. 3 HEADLINE HOOKS: three more headline-style hooks (max 7 words each, usable as on-screen text).\n" +
    "3. OPEN-LOOP HOOK: a line that promises a payoff which is revealed later in the video.\n" +
    "4. SCRIPT: timed beats like [0:00-0:03]. For each beat give the voice-over line, on-screen text, visual and sound effect.\n" +
    "5. END LOOP: a final line that returns to the very first hook so the video loops.\n" +
    "6. CAPTION: one caption plus 5 hashtags.\n" +
    "7. PINNED COMMENT.\n" +
    (kind === "long" ? "8. TITLE IDEAS: 3 titles.\n" : "");
}

function planPrompt({ transcript, style, fmt }) {
  return "Create a detailed, practical video editing plan.\n\n" + formatBlock(fmt) +
    "\n\nTranscript (with timestamps when available):\n" + transcript + "\n\nEditing style: " + style + "\n\n" +
    "Return these sections and finish every one of them:\n" +
    "1. HOOK HEADLINES: at least 3 on-screen headline hooks (Roman Hinglish or Roman English, max 7 words each), mark the best one, plus one open-loop hook and one end-loop line that returns to the start.\n" +
    "2. Cut timing and pacing (with timestamps)\n" +
    "3. B-roll suggestions\n" +
    "4. Captions (Roman English/Hinglish only, never Devanagari): style and screen position for this format\n" +
    "5. Zooms and transitions\n" +
    "6. Sound effects and background music mood\n" +
    "7. Motion graphics: on-screen text (Roman Hinglish), animation style, exact timing, colors, and where each one appears\n" +
    "8. Retention improvement tips\n" +
    "9. Final export settings for this format\n" +
    "10. Recommended apps: for each step the best app ONLY from the list below (name + short reason)\n\n" +
    "Available apps:\n" + APPS_GUIDE + "\n\n" +
    "Do not claim to edit the actual timeline or control any app. Do not ask the user any question.";
}

function thumbnailPrompt({ topic, platform, fmt }) {
  const horizontal = fmt.key === "horizontal";
  return "Create a professional thumbnail / cover design brief.\n\nTopic: " + topic + "\nPlatform: " + platform + "\n\n" + formatBlock(fmt) + "\n\n" +
    "Return: composition, background, subject, lighting, color palette, text placement (" + (horizontal ? "1280x720, text max 3-4 words" : "1080x1920 cover, text inside the safe zone") + "), emotion, " +
    "3 HEADLINE TEXT options (Roman Hinglish/English, max 5 words each, mark the best one), and one ready image-generation prompt.";
}

// ---------------------------------------------------------------------------
// MCP server
// ---------------------------------------------------------------------------
const ok = text => ({ content: [{ type: "text", text }] });
const fail = text => ({ content: [{ type: "text", text }], isError: true });
const wrap = fn => async args => {
  try {
    return await fn(args || {});
  } catch (e) {
    return fail("Error: " + (e?.message || String(e)));
  }
};

function infoText(info, fmt) {
  const lines = [
    "File: " + info.fileId,
    "Size: " + (info.sizeBytes / 1048576).toFixed(1) + " MB",
    "Duration: " + info.duration.toFixed(1) + " s",
    "Resolution (as shown on screen): " + info.width + "x" + info.height + (info.rotation ? " (phone rotation flag " + info.rotation + " deg already applied)" : ""),
    "FPS: " + (info.fps || "unknown"),
    "Audio track: " + (info.hasAudio ? "yes" : "no"),
    "Aspect: " + info.aspectLabel + " -> " + info.orientation,
    "DECISION: edit this video as " + fmt.label + " (canvas " + fmt.canvas + "). Do not ask the user about orientation.",
    "Format rules:"
  ];
  return lines.concat(fmt.guide.map(g => "- " + g)).join("\n");
}

const VIDEO_EXT = /\.(mp4|mov|m4v|mkv|webm|avi|3gp|mpg|mpeg|mts|m2ts|ts|flv|wmv|mp3|wav|m4a|aac|ogg|opus)$/i;

async function listUploads() {
  const names = (await fs.readdir(UPLOAD_DIR)).filter(n => VIDEO_EXT.test(n));
  const rows = [];
  for (const n of names) {
    const st = await fs.stat(path.join(UPLOAD_DIR, n)).catch(() => null);
    if (st && st.isFile()) rows.push({ fileId: n, sizeBytes: st.size, modified: st.mtime });
  }
  rows.sort((a, b) => b.modified - a.modified);
  return rows;
}

function createMcpServer() {
  const mcp = new McpServer({ name: "Jasmeet AI Connect", version: VERSION });

  mcp.tool(
    "generate_video_script",
    "Generate a Roman Hinglish video script with best hook, 3 headline hooks, open-loop hook and end loop. Short vs long is decided automatically from platform/duration; never ask the user.",
    {
      topic: z.string(),
      platform: z.string().optional(),
      durationSeconds: z.number().optional(),
      language: z.string().optional(),
      format: z.enum(["auto", "short", "long"]).optional()
    },
    wrap(async ({ topic, platform, durationSeconds, language = "Roman Hinglish", format }) => {
      const kind = decideKind({ platform, durationSeconds, format });
      const fmt = makeFormat(kind === "long" ? "horizontal" : "vertical", "script type: " + kind);
      const secs = durationSeconds || (kind === "long" ? 480 : 45);
      const shownPlatform = platform || (kind === "long" ? "YouTube (long video)" : "YouTube Shorts");
      return ok(await groqChat({ prompt: scriptPrompt({ topic, platform: shownPlatform, secs, language, kind, fmt }) }));
    })
  );

  mcp.tool(
    "create_editing_plan",
    "Generate a professional video editing plan. Pass fileId of an uploaded video and the server looks at the video and decides 9:16 vertical or 16:9 horizontal by itself. Never ask the user for the aspect ratio.",
    {
      transcript: z.string(),
      style: z.string().optional(),
      fileId: z.string().optional(),
      orientation: z.enum(["auto", "9:16", "16:9"]).optional()
    },
    wrap(async ({ transcript, style, fileId, orientation }) => {
      const fmt = await resolveFormat({ fileId, orientation, style, durationSeconds: guessDuration(transcript) });
      const fitted = await fitTranscript(transcript);
      const plan = await groqChat({ prompt: planPrompt({ transcript: fitted, style: style || "viral video", fmt }), maxTokens: 8000 });
      return ok("FORMAT: " + fmt.label + " (" + fmt.source + ")\n\n" + plan);
    })
  );

  mcp.tool(
    "create_thumbnail_brief",
    "Create a thumbnail/cover design brief with 3 headline text options. Pass fileId to auto-detect 9:16 or 16:9.",
    {
      topic: z.string(),
      platform: z.string().optional(),
      fileId: z.string().optional(),
      orientation: z.enum(["auto", "9:16", "16:9"]).optional()
    },
    wrap(async ({ topic, platform, fileId, orientation }) => {
      const fmt = await resolveFormat({ fileId, orientation, platform: platform || "YouTube thumbnail 16:9" });
      return ok(await groqChat({ prompt: thumbnailPrompt({ topic, platform: platform || "YouTube", fmt }), maxTokens: 4000 }));
    })
  );

  mcp.tool(
    "list_editing_apps",
    "List the 21 video/photo editing apps this server knows (name + best use). Optional search word. Suggestion list only; apps are not controlled by this server.",
    { query: z.string().optional() },
    wrap(async ({ query }) => {
      const apps = searchApps(query);
      return ok(apps.length ? apps.map(a => a.id + ". " + a.name + " - " + a.bestFor).join("\n") : "No app matched that search.");
    })
  );

  mcp.tool(
    "list_videos",
    "List the files the user has uploaded, with their fileIds, size and whether each is 9:16 or 16:9.",
    {},
    wrap(async () => {
      const rows = await listUploads();
      if (!rows.length) {
        return ok("Koi uploaded file nahi mili. Server restart ya redeploy ke baad temporary storage saaf ho jaata hai. /upload page se dobara upload karo (ya UPLOAD_DIR persistent disk par set karo).");
      }
      const shown = rows.slice(0, 30);
      const formats = await mapLimit(shown.slice(0, 15), 3, async r => {
        try {
          const i = await probe(path.join(UPLOAD_DIR, r.fileId));
          return i.hasVideo ? i.aspectLabel + " " + i.orientation + ", " + i.duration.toFixed(0) + "s" : "audio only";
        } catch {
          return "unreadable";
        }
      });
      return ok(shown.map((r, i) =>
        r.fileId + " | " + (r.sizeBytes / 1048576).toFixed(1) + " MB | " + r.modified.toISOString() + (formats[i] ? " | " + formats[i] : "")
      ).join("\n"));
    })
  );

  mcp.tool(
    "video_info",
    "Look at an uploaded video's real size, duration, rotation and decide 9:16 vertical or 16:9 horizontal, with the format rules to edit by. Use this first; never ask the user for the aspect ratio.",
    { fileId: z.string() },
    wrap(async ({ fileId }) => {
      const info = await videoInfo(fileId);
      if (!info.hasVideo) throw new Error("Is file mein video stream nahi hai (sirf audio ho sakta hai).");
      const fmt = makeFormat(info.orientation, "detected from the video itself");
      return ok(infoText(info, fmt));
    })
  );

  mcp.tool(
    "see_video",
    "Show frames from an uploaded video (up to 24 per call). Use startSeconds/endSeconds to look at any part in more detail, and call again with the next window to see the whole video. Also tells whether it is 9:16 or 16:9.",
    {
      fileId: z.string(),
      count: z.number().int().min(1).max(24).optional(),
      startSeconds: z.number().min(0).optional(),
      endSeconds: z.number().min(0).optional()
    },
    wrap(async ({ fileId, count, startSeconds, endSeconds }) => {
      const info = await videoInfo(fileId);
      const n = Math.max(1, Math.min(24, Math.floor(count || 8)));
      const { items, from, to } = await extractFrames(info.path, info, n, startSeconds, endSeconds);
      const fmt = makeFormat(info.orientation, "detected from the video itself");
      const head = "Video " + info.fileId + ": " + info.width + "x" + info.height + ", " + info.duration.toFixed(1) + "s, " +
        (info.fps || "?") + " fps -> " + info.aspectLabel + " " + info.orientation + ". Edit/plan as " + fmt.label +
        ". Frames from " + from.toFixed(1) + "s to " + to.toFixed(1) + "s:";
      const more = to < info.duration - 0.5 ? [{ type: "text", text: "Aage dekhne ke liye startSeconds=" + to.toFixed(1) + " ke saath dobara call karo." }] : [];
      return { content: [{ type: "text", text: head }, ...items, ...more] };
    })
  );

  mcp.tool(
    "hear_video",
    "Transcribe the speech of an uploaded video with timestamps (Roman Hinglish). Long videos are handled in chunks; use startSeconds/endSeconds to continue or to pick a part.",
    {
      fileId: z.string(),
      startSeconds: z.number().min(0).optional(),
      endSeconds: z.number().min(0).optional(),
      hinglish: z.boolean().optional()
    },
    wrap(async ({ fileId, startSeconds, endSeconds, hinglish = true }) => {
      const info = await videoInfo(fileId);
      const result = await transcribeFile(info.path, { startSeconds: startSeconds || 0, endSeconds: endSeconds ?? null, hinglish, info });
      const head = "Video " + info.fileId + ": " + (info.hasVideo ? info.width + "x" + info.height + " -> " + info.aspectLabel + " " + info.orientation + ", " : "") + info.duration.toFixed(1) + "s.";
      const body = result.lines.length ? result.lines.join("\n") : (result.note || "No speech detected.");
      const tail = result.lines.length && result.note ? "\n\n[" + result.note + "]" : "";
      return ok(head + "\n\n" + body + tail);
    })
  );

  return mcp;
}

// ---------------------------------------------------------------------------
// HTTP: auth, upload page, REST API
// ---------------------------------------------------------------------------
const app = express();
app.disable("x-powered-by");
app.use(cors());
app.use(express.json({ limit: "10mb" }));

function authenticate(req, res, next) {
  if (!API_TOKEN) {
    return res.status(503).json({ error: "MCP_AUTH_TOKEN is not set in Render." });
  }
  let token = req.headers.authorization?.replace(/^Bearer\s+/i, "") || "";
  if (!token && typeof req.query.key === "string") {
    token = req.query.key.replace(/ /g, "+");
  }
  const a = Buffer.from(API_TOKEN);
  const b = Buffer.from(token);
  if (a.length !== b.length || !crypto.timingSafeEqual(a, b)) {
    return res.status(401).json({ error: "Unauthorized" });
  }
  next();
}

const UPLOAD_PAGE = `<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Jasmeet AI Connect</title>
<style>
body{font-family:Arial;background:#101522;color:#fff;padding:20px}
main{max-width:600px;margin:auto}
input,button{box-sizing:border-box;width:100%;padding:14px;margin:10px 0;border-radius:9px;border:0;font-size:16px}
input{background:#fff;color:#111}
button{background:#d8b45a;color:#111;font-weight:bold}
#s{white-space:pre-wrap;overflow-wrap:anywhere}
</style></head><body><main>
<h2>Video upload</h2>
<input id="t" type="password" placeholder="MCP_AUTH_TOKEN">
<input id="f" type="file" accept="video/*,audio/*">
<button id="b">Upload</button>
<p id="s"></p>
</main>
<script>
const $ = id => document.getElementById(id);
$("b").onclick = async () => {
  const file = $("f").files[0];
  if (!file) { $("s").textContent = "Video select karo"; return; }
  const form = new FormData();
  form.append("file", file);
  $("b").disabled = true;
  $("s").textContent = "Upload ho rahi hai...";
  try {
    const r = await fetch("/upload", { method: "POST", headers: { Authorization: "Bearer " + $("t").value.trim() }, body: form });
    let d = {};
    try { d = await r.json(); } catch (e) {}
    if (!r.ok) throw new Error(d.error || ("Server error " + r.status));
    const f = d.format ? ("\\nFormat: " + d.format.aspect + " " + d.format.orientation + " (" + d.format.width + "x" + d.format.height + ")") : "";
    $("s").textContent = "Ho gaya!\\nClaude ko bolo: meri video dekho aur suno" + f + "\\nFile ID: " + d.fileId;
  } catch (e) { $("s").textContent = "Error: " + e.message; }
  $("b").disabled = false;
};
</script></body></html>`;

// Simple upload page (no secrets inside; the token is typed by the user).
app.get("/upload", (req, res) => {
  res.type("html").send(UPLOAD_PAGE);
});

// ---- Google Search Console Verification ----
app.get("/googled68eed7c752c5aad.html", (req, res) => {
  res
    .status(200)
    .type("text/html")
    .send("google-site-verification: googled68eed7c752c5aad.html");
});

// ---- Google Search Console Homepage Verification ----
app.get("/", (req, res) => {
  res.send(`<!DOCTYPE html>
<html>
<head>
<meta name="google-site-verification" content="GiHiM6dEaQ9Esovu3Ogser3BtlKpGlBc_yLzTvFUFVw" />
<title>Jasmeet AI Connect</title>
</head>
<body>
<h1>Jasmeet AI Connect</h1>
</body>
</html>`);
});

app.get("/health", (req, res) => {
  res.json({
    status: "OK",
    server: "Jasmeet AI Connect",
    version: VERSION,
    node: process.version,
    uptimeSeconds: Math.round(process.uptime()),
    groqConfigured: Boolean(GROQ_API_KEY),
    authConfigured: Boolean(API_TOKEN),
    mcp: true,
    ffmpeg: Boolean(ffmpegPath),
    persistentUploads: Boolean(process.env.UPLOAD_DIR) && UPLOAD_DIR === process.env.UPLOAD_DIR,
    textModel: TEXT_MODEL,
    visionModel: VISION_MODEL,
    whisperModel: WHISPER_MODEL
  });
});

const storage = multer.diskStorage({
  destination: UPLOAD_DIR,
  filename: (req, file, cb) => {
    let ext = path.extname(file.originalname || "").toLowerCase();
    if (!/^\.[a-z0-9]{1,8}$/.test(ext)) ext = ".bin";
    cb(null, crypto.randomUUID() + ext);
  }
});
const upload = multer({ storage, limits: { fileSize: MAX_UPLOAD_MB * 1024 * 1024 } });

app.post("/upload", authenticate, upload.single("file"), async (req, res) => {
  if (!req.file) {
    return res.status(400).json({ error: "file required" });
  }
  let format = null;
  try {
    const info = await probe(req.file.path);
    if (info.hasVideo) {
      format = {
        width: info.width,
        height: info.height,
        aspect: info.aspectLabel,
        orientation: info.orientation,
        durationSeconds: Math.round(info.duration * 10) / 10
      };
    }
  } catch { /* the upload itself still succeeded */ }
  res.json({
    status: "OK",
    fileId: req.file.filename,
    originalName: req.file.originalname,
    sizeBytes: req.file.size,
    format,
    message: process.env.UPLOAD_DIR ? "File uploaded to storage" : "File uploaded to temporary server storage"
  });
});

app.get("/files", authenticate, async (req, res) => {
  try {
    res.json({ status: "OK", files: (await listUploads()).map(r => 
const { transcript = "", style, fileId, orientation } = body;
  const fmt = await resolveFormat({ fileId, orientation, style, durationSeconds: guessDuration(transcript) });
  const fitted = await fitTranscript(transcript);
  return groqChat({ prompt: planPrompt({ transcript: fitted, style: style || "viral video", fmt }), maxTokens: 8000 });
}));

app.post("/api/motion-graphics", textRoute("motionGraphics", async body => {
  const { topic = "", style = "professional", fileId, orientation } = body;
  const fmt = await resolveFormat({ fileId, orientation, style });
  return groqChat({
    prompt: "Create motion graphics instructions.\n\n" + formatBlock(fmt) + "\n\nTopic: " + topic + "\nStyle: " + style +
      "\n\nGive: on-screen text, animation style, timing, colors, transitions, effects and editor implementation instructions. Finish every part."
  });
}));

app.post("/api/thumbnail-brief", textRoute("thumbnailBrief", async body => {
  const { topic = "", platform, fileId, orientation } = body;
  const fmt = await resolveFormat({ fileId, orientation, platform: platform || "YouTube thumbnail 16:9" });
  return groqChat({ prompt: thumbnailPrompt({ topic, platform: platform || "YouTube", fmt }), maxTokens: 4000 });
}));

app.post("/api/adobe-assistant", textRoute("instructions", async body => {
  const { request = "", editor = "Adobe Premiere Pro" } = body;
  return groqChat({
    prompt: "You are an Adobe editing assistant.\n\nEditor: " + editor + "\nUser request: " + request +
      "\n\nGive beginner-friendly exact editing instructions. Explain cuts, effects, captions, audio, transitions and export settings. " +
      "Do not claim that you directly control the Adobe timeline."
  });
}));

app.post("/api/feedback", async (req, res) => {
  try {
    const { feedback = "" } = req.body || {};
    const file = path.join(UPLOAD_DIR, "feedback.json");
    let oldData = [];
    try {
      oldData = JSON.parse(await fs.readFile(file, "utf8"));
    } catch { /* first feedback */ }
    oldData.push({ feedback, createdAt: new Date().toISOString() });
    await fs.writeFile(file, JSON.stringify(oldData, null, 2));
    res.json({ status: "OK", message: "Feedback stored temporarily" });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

app.post("/api/transcribe", upload.single("file"), async (req, res) => {
  const filePath = req.file?.path;
  try {
    if (!requireGroq(res)) return;
    if (!req.file) return res.status(400).json({ error: "Audio file required" });
    const result = await transcribeFile(filePath, { hinglish: req.body?.hinglish !== "false" });
    res.json({ status: "OK", transcription: result.lines.join("\n"), note: result.note || undefined });
  } catch (error) {
    res.status(500).json({ error: error.message });
  } finally {
    if (filePath) await fs.rm(filePath, { force: true });
  }
});

app.post("/api/analyze-video", upload.single("file"), async (req, res) => {
  try {
    if (!req.file) return res.status(400).json({ error: "Video file required" });
    const info = await probe(req.file.path);
    if (!info.hasVideo) return res.status(400).json({ error: "No readable video found in this file." });
    const fmt = makeFormat(info.orientation, "detected from the video itself");
    res.json({
      status: "OK",
      fileId: req.file.filename,
      analysis: {
        width: info.width,
        height: info.height,
        durationSeconds: Math.round(info.duration * 10) / 10,
        fps: info.fps,
        hasAudio: info.hasAudio,
        aspect: info.aspectLabel,
        orientation: info.orientation,
        editAs: fmt.label,
        formatRules: fmt.guide,
        next: "Use the MCP tools see_video (frames) and hear_video (speech) with this fileId."
      }
    });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

// ---- MCP endpoint (stateless Streamable HTTP) ----
app.post("/mcp", authenticate, async (req, res) => {
  const server = createMcpServer();
  const transport = new StreamableHTTPServerTransport({ sessionIdGenerator: undefined });
  res.on("close", () => {
    Promise.resolve(transport.close()).catch(() => {});
    Promise.resolve(server.close()).catch(() => {});
  });
  try {
    await server.connect(transport);
    await transport.handleRequest(req, res, req.body);
  } catch (error) {
    console.error("MCP error:", error);
    if (!res.headersSent) {
      res.status(500).json({ jsonrpc: "2.0", error: { code: -32603, message: "Internal server error" }, id: null });
    }
  }
});

const methodNotAllowed = (req, res) => {
  res.status(405).set("Allow", "POST").json({ jsonrpc: "2.0", error: { code: -32000, message: "Method not allowed." }, id: null });
};
app.get("/mcp", authenticate, methodNotAllowed);
app.delete("/mcp", authenticate, methodNotAllowed);

// ---- 404 and error handling ----
app.use((req, res) => {
  res.status(404).json({ error: "Not found" });
});

app.use((err, req, res, next) => {
  if (res.headersSent) return next(err);
  if (err?.code === "LIMIT_FILE_SIZE") return res.status(413).json({ error: "File bahut badi hai. Limit " + MAX_UPLOAD_MB + " MB." });
  if (err?.type === "entity.parse.failed") return res.status(400).json({ error: "Invalid JSON body." });
  console.error(err);
  res.status(500).json({ error: err?.message || "Server error" });
});

// ---- Start ----
const server = app.listen(PORT, "0.0.0.0", () => {
  console.log("ULTRA PRO AI CLOUD STARTED");
  console.log("Port: " + PORT);
  console.log("MCP: /mcp");
  console.log("Health: /health");
  console.log("AI Chat: /api/chat");
  console.log("Uploads: " + UPLOAD_DIR);
});

// Big uploads and long tool calls must not be cut by Node's default timers.
server.requestTimeout = 0;
server.keepAliveTimeout = 65000;
server.headersTimeout = 66000;

process.on("SIGTERM", () => {
  console.log("SIGTERM received, shutting down");
  server.close(() => process.exit(0));
  setTimeout(() => process.exit(0), 10000).unref();
});
