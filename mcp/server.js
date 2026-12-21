/**
 * Jasmeet AI Connect
 * Express + Groq + Whisper + Vision + FFmpeg + MCP
 * Node.js 20+
 */

import express from "express";
import cors from "cors";
import multer from "multer";
import fs from "node:fs/promises";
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

const app = express();

app.use(cors());
app.use(express.json({ limit: "10mb" }));

const PORT = process.env.PORT || 10000;
const API_TOKEN = process.env.MCP_AUTH_TOKEN || "";
const GROQ_API_KEY = process.env.GROQ_API_KEY || "";
const MAX_UPLOAD_MB = Number(process.env.MAX_UPLOAD_MB || 2048);
const UPLOAD_DIR = path.join(os.tmpdir(), "jasmeet-ai-uploads");

await fs.mkdir(UPLOAD_DIR, { recursive: true });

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
<input id="f" type="file" accept="video/*">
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
    const d = await r.json();
    if (!r.ok) throw new Error(d.error);
    $("s").textContent = "Ho gaya!\\nClaude ko bolo: meri video dekho aur suno\\nFile ID: " + d.fileId;
  } catch (e) { $("s").textContent = "Error: " + e.message; }
  $("b").disabled = false;
};
</script></body></html>`;

// ---- Video: frames (see) and speech to text (hear) ----
const run = promisify(execFile);
const ff = (args, timeout = 180000) => run(ffmpegPath, ["-hide_banner", "-nostdin", ...args], {
  timeout,
  maxBuffer: 10 * 1024 * 1024
});

function uploadedPath(fileId) {
  const name = path.basename(String(fileId));
  if (name !== fileId) throw new Error("Invalid file ID.");
  return path.join(UPLOAD_DIR, name);
}

async function probe(filePath) {
  let out = "";
  try {
    out = (await ff(["-i", filePath])).stderr;
  } catch (e) {
    out = e.stderr || "";
  }
  const m = out.match(/Duration: (\d+):(\d+):(\d+(?:\.\d+)?)/);
  return {
    duration: m ? +m[1] * 3600 + +m[2] * 60 + +m[3] : 0,
    hasVideo: /Stream #.*Video:/.test(out),
    hasAudio: /Stream #.*Audio:/.test(out)
  };
}

async function extractFrames(filePath, count, start, end) {
  const info = await probe(filePath);
  if (!info.hasVideo || !info.duration) throw new Error("No readable video found in this file.");
  const from = Math.min(start ?? 0, info.duration);
  const to = Math.min(end ?? info.duration, info.duration);
  if (to <= from) throw new Error("endSeconds must be greater than startSeconds.");

  const content = [];
  for (let i = 0; i < count; i++) {
    const t = from + ((i + 0.5) * (to - from)) / count;
    const jpg = path.join(UPLOAD_DIR, crypto.randomUUID() + ".jpg");
    try {
      await ff(["-ss", t.toFixed(2), "-i", filePath, "-frames:v", "1",
        "-vf", "scale=480:480:force_original_aspect_ratio=decrease", "-q:v", "6", "-y", jpg]);
      const data = (await fs.readFile(jpg)).toString("base64");
      content.push({ type: "text", text: "Frame at " + t.toFixed(1) + "s" });
      content.push({ type: "image", data, mimeType: "image/jpeg" });
    } catch (e) {
      content.push({ type: "text", text: "Frame at " + t.toFixed(1) + "s could not be read." });
    } finally {
      await fs.rm(jpg, { force: true });
    }
  }
  return content;
}

// Long videos are split into 10-minute audio parts, so Groq's file-size limit and
// timeouts are not a problem. Each part is sent separately and timestamps are joined.
const CHUNK_SECONDS = 600;
const MAX_CHUNKS = 12; // 12 x 10 min = 2 hours max

async function groqTranscribePart(mp3Path) {
  const audio = await fs.readFile(mp3Path);
  if (audio.length > 24 * 1024 * 1024) throw new Error("Audio part is too large for Groq.");

  for (let attempt = 1; attempt <= 2; attempt++) {
    const form = new FormData();
    form.append("file", new Blob([audio], { type: "audio/mpeg" }), "audio.mp3");
    form.append("model", "whisper-large-v3-turbo");
    form.append("response_format", "verbose_json");

    const r = await fetch("https://api.groq.com/openai/v1/audio/transcriptions", {
      method: "POST",
      headers: { Authorization: "Bearer " + GROQ_API_KEY },
      body: form,
      signal: AbortSignal.timeout(180000)
    });

    if (r.status === 429 && attempt === 1) {
      await new Promise(resolve => setTimeout(resolve, 20000));
      continue;
    }
    if (!r.ok) throw new Error("Groq error " + r.status + ": " + (await r.text()).slice(0, 400));
    return r.json();
  }
}

async function transcribeFile(filePath) {
  if (!GROQ_API_KEY) throw new Error("GROQ_API_KEY is not set in Render.");
  const info = await probe(filePath);
  if (!info.hasAudio) return "This video has no audio track.";

  const id = crypto.randomUUID();
  const pattern = path.join(UPLOAD_DIR, id + "-part-%03d.mp3");
  try {
    await ff(["-i", filePath, "-vn", "-ac", "1", "-ar", "16000", "-b:a", "32k",
      "-f", "segment", "-segment_time", String(CHUNK_SECONDS), "-reset_timestamps", "1", "-y", pattern], 600000);

    const parts = (await fs.readdir(UPLOAD_DIR)).filter(n => n.startsWith(id + "-part-")).sort();
    if (!parts.length) return "No audio could be extracted.";
    if (parts.length > MAX_CHUNKS) throw new Error("Video is longer than 2 hours. Use a shorter video.");

    const lines = [];
    let plain = "";
    for (let i = 0; i < parts.length; i++) {
      const offset = i * CHUNK_SECONDS;
      const data = await groqTranscribePart(path.join(UPLOAD_DIR, parts[i]));
      for (const x of data.segments || []) {
        lines.push("[" + (x.start + offset).toFixed(1) + "s - " + (x.end + offset).toFixed(1) + "s] " + x.text.trim());
      }
      plain += (data.text || "") + " ";
    }
    return lines.length ? lines.join("\n") : (plain.trim() || "No speech detected.");
  } finally {
    const left = (await fs.readdir(UPLOAD_DIR)).filter(n => n.startsWith(id + "-part-"));
    for (const n of left) await fs.rm(path.join(UPLOAD_DIR, n), { force: true });
  }
}

const groq = GROQ_API_KEY ? new Groq({ apiKey: GROQ_API_KEY }) : null;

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

// Simple upload page (no secrets inside; the token is typed by the user).
app.get("/upload", (req, res) => {
  res.type("html").send(UPLOAD_PAGE);
});

app.use("/api", authenticate);

app.use("/upload", authenticate);
app.use("/files", authenticate);

const storage = multer.diskStorage({
  destination: UPLOAD_DIR,
  filename: (req, file, cb) => {
    const safeName = crypto.randomUUID() + path.extname(file.originalname);
    cb(null, safeName);
  }
});

const upload = multer({
  storage,
  limits: {
    fileSize: MAX_UPLOAD_MB * 1024 * 1024
  }
});

function requireGroq(res) {
  if (!groq) {
    res.status(503).json({
      error: "GROQ_API_KEY missing. Render Environment Variables mein add karo."
    });
    return false;
  }
  return true;
}

async function groqText(prompt) {
  const response = await groq.chat.completions.create({
    model: process.env.GROQ_TEXT_MODEL || "openai/gpt-oss-120b",
    messages: [
      {
        role: "system",
        content: "You are Jasmeet AI Connect, a professional video editing and content creation assistant. Give practical, structured answers."
      },
      {
        role: "user",
        content: prompt
      }
    ],
    temperature: 0.7,
    max_completion_tokens: Number(process.env.GROQ_MAX_TOKENS || 8000)
  });

  return response.choices?.[0]?.message?.content || "";
}


// ---- Editing apps catalog (suggestion list only; server does NOT control these apps) ----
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
    groqConfigured: Boolean(GROQ_API_KEY),
    authConfigured: Boolean(API_TOKEN),
    mcp: true,
    ffmpeg: Boolean(ffmpegPath),
    textModel: process.env.GROQ_TEXT_MODEL || "openai/gpt-oss-120b",
    visionModel: process.env.GROQ_VISION_MODEL || "meta-llama/llama-4-scout-17b-16-instruct",
    whisperModel: "whisper-large-v3"
  });
});

app.get("/api/editing-apps", (req, res) => {
  res.json({ status: "OK", count: EDITING_APPS.length, apps: searchApps(req.query.q) });
});

app.post("/api/script", async (req, res) => {
  try {
    if (!requireGroq(res)) return;

    const {
      topic = "",
      platform = "YouTube Shorts",
      durationSeconds = 45,
      language = "Roman Hinglish"
    } = req.body || {};

    if (!topic.trim()) {
      return res.status(400).json({ error: "topic required" });
    }

    const result = await groqText(`
Create a viral video script.

Topic: ${topic}
Platform: ${platform}
Duration: ${durationSeconds} seconds
Language: ${language}

Include:
1. Strong hook
2. Short engaging script
3. Visual suggestions
4. Sound effects
5. Ending CTA
6. Caption
7. Pinned comment
`);

    res.json({ status: "OK", script: result });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

app.post("/api/editing-plan", async (req, res) => {
  try {
    if (!requireGroq(res)) return;

    const { transcript = "", style = "viral short video" } = req.body || {};

    const result = await groqText(`
Create a detailed video editing plan.

Transcript:
${transcript}

Editing style: ${style}

Include:
- Cut timing and pacing
- B-roll suggestions
- Captions
- Zooms and transitions
- Sound effects
- Background music mood
- Motion graphics
- Retention improvement
- Final export recommendations
- Recommended apps: for each step, suggest the best app ONLY from the list below (name + why)

Available apps:
${APPS_GUIDE}

Do not claim to edit the actual timeline or control any app. Return an actionable editing plan.
`);

    res.json({ status: "OK", editingPlan: result });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

app.post("/api/motion-graphics", async (req, res) => {
  try {
    if (!requireGroq(res)) return;

    const { topic = "", style = "professional" } = req.body || {};

    const result = await groqText(`
Create motion graphics instructions.

Topic: ${topic}
Style: ${style}

Give:
- On-screen text
- Animation style
- Timing
- Colors
- Transitions
- Effects
- Editor implementation instructions
`);

    res.json({ status: "OK", motionGraphics: result });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

app.post("/api/thumbnail-brief", async (req, res) => {
  try {
    if (!requireGroq(res)) return;

    const { topic = "", platform = "YouTube" } = req.body || {};

    const result = await groqText(`
Create a professional thumbnail design brief.

Topic: ${topic}
Platform: ${platform}

Include:
- Composition
- Background
- Subject
- Lighting
- Color palette
- Text placement
- Emotion
- Image generation prompt
`);

    res.json({ status: "OK", thumbnailBrief: result });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

app.post("/api/adobe-assistant", async (req, res) => {
  try {
    if (!requireGroq(res)) return;

    const { request = "", editor = "Adobe Premiere Pro" } = req.body || {};

    const result = await groqText(`
You are an Adobe editing assistant.

Editor: ${editor}
User request: ${request}

Give beginner-friendly exact editing instructions.
Explain cuts, effects, captions, audio, transitions and export settings.
Do not claim that you directly control the Adobe timeline.
`);

    res.json({ status: "OK", instructions: result });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

app.post("/api/feedback", async (req, res) => {
  try {
    const { feedback = "" } = req.body || {};
    const file = path.join(UPLOAD_DIR, "feedback.json");

    let oldData = [];
    try {
      oldData = JSON.parse(await fs.readFile(file, "utf8"));
    } catch {}

    oldData.push({
      feedback,
      createdAt: new Date().toISOString()
    });

    await fs.writeFile(file, JSON.stringify(oldData, null, 2));

    res.json({
      status: "OK",
      message: "Feedback stored temporarily"
    });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

app.post("/upload", upload.single("file"), (req, res) => {
  if (!req.file) {
    return res.status(400).json({ error: "file required" });
  }

  res.json({
    status: "OK",
    fileId: req.file.filename,
    originalName: req.file.originalname,
    sizeBytes: req.file.size,
    message: "File uploaded to temporary server storage"
  });
});

app.get("/files", async (req, res) => {
  try {
    const files = await fs.readdir(UPLOAD_DIR);

    res.json({
      status: "OK",
      files
    });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

app.post("/api/transcribe", upload.single("file"), async (req, res) => {
  try {
    if (!requireGroq(res)) return;

    if (!req.file) {
      return res.status(400).json({ error: "Audio file required" });
    }

    const transcription = await groq.audio.transcriptions.create({
      file: await fs.open(req.file.path).then(async handle => {
        await handle.close();
        return {
          path: req.file.path,
          name: req.file.originalname
        };
      }),
      model: "whisper-large-v3",
      response_format: "verbose_json"
    });

    res.json({
      status: "OK",
      transcription
    });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

app.post("/api/analyze-video", upload.single("file"), async (req, res) => {
  try {
    if (!requireGroq(res)) return;

    if (!req.file) {
      return res.status(400).json({ error: "Video file required" });
    }

    const result = await groqText(`
Analyze this uploaded video.

Filename: ${req.file.originalname}
File size: ${req.file.size}

Important: Actual video frames have not been visually sent to the AI.
Give a preliminary analysis workflow and explain that frame-based analysis requires FFmpeg extraction and a vision model.
`);

    res.json({
      status: "OK",
      analysis: result
    });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

// =====================================================================
// ===== YouTube channel tools (ADDED - nothing above this was removed) =====
// Needs these Render Environment Variables (values never go in chat):
//   YOUTUBE_API_KEY   - reading public channel/video/comment data
//   YT_CLIENT_ID, YT_CLIENT_SECRET, YT_REFRESH_TOKEN - posting replies + private analytics
//   YT_CHANNEL        - default channel handle (example: @FactTazic) or channel ID (UC...)
//   AUTO_REPLY        - ON or OFF (default OFF)
//   MAX_AUTO_REPLIES  - max automatic replies per run (default 10, hard cap 25)
//   TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID - optional, to receive the weekly report
// A value of NOT_SET counts as "not set".
// =====================================================================
const YT_API_KEY = process.env.YOUTUBE_API_KEY || "";
const YT_CLIENT_ID = process.env.YT_CLIENT_ID || "";
const YT_CLIENT_SECRET = process.env.YT_CLIENT_SECRET || "";
const YT_REFRESH_TOKEN = process.env.YT_REFRESH_TOKEN || "";
const YT_CHANNEL = process.env.YT_CHANNEL || "";
const TG_TOKEN = process.env.TELEGRAM_BOT_TOKEN || "";
const TG_CHAT = process.env.TELEGRAM_CHAT_ID || "";

const isSet = v => Boolean(v) && String(v).trim() !== "" && String(v).trim() !== "NOT_SET";
const hasOAuth = () => isSet(YT_CLIENT_ID) && isSet(YT_CLIENT_SECRET) && isSet(YT_REFRESH_TOKEN);
const autoReplyOn = () => String(process.env.AUTO_REPLY || "OFF").trim().toUpperCase() === "ON";
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));

let ytTokenCache = { token: "", expiresAt: 0 };

async function ytAccessToken() {
  if (!hasOAuth()) {
    throw new Error("YouTube login is not set: add YT_CLIENT_ID, YT_CLIENT_SECRET and YT_REFRESH_TOKEN in Render.");
  }
  if (ytTokenCache.token && Date.now() < ytTokenCache.expiresAt - 60000) return ytTokenCache.token;

  const r = await fetch("https://oauth2.googleapis.com/token", {
    method: "POST",
    headers: { "Content-Type": "application/x-www-form-urlencoded" },
    body: new URLSearchParams({
      client_id: YT_CLIENT_ID,
      client_secret: YT_CLIENT_SECRET,
      refresh_token: YT_REFRESH_TOKEN,
      grant_type: "refresh_token"
    }),
    signal: AbortSignal.timeout(30000)
  });
  const d = await r.json().catch(() => ({}));
  if (!r.ok || !d.access_token) {
    throw new Error("Google login failed: " + (d.error_description || d.error || r.status));
  }
  ytTokenCache = { token: d.access_token, expiresAt: Date.now() + Number(d.expires_in || 3600) * 1000 };
  return ytTokenCache.token;
}

// GET on the YouTube Data API. Uses the API key when available, else the OAuth login.
async function ytGet(endpoint, params = {}, forceOAuth = false) {
  const url = new URL("https://www.googleapis.com/youtube/v3/" + endpoint);
  for (const [k, v] of Object.entries(params)) {
    if (v !== undefined && v !== null && v !== "") url.searchParams.set(k, String(v));
  }
  const headers = {};
  if (!forceOAuth && isSet(YT_API_KEY)) {
    url.searchParams.set("key", YT_API_KEY);
  } else if (hasOAuth()) {
    headers.Authorization = "Bearer " + (await ytAccessToken());
  } else {
    throw new Error("YOUTUBE_API_KEY is not set in Render.");
  }
  const r = await fetch(url, { headers, signal: AbortSignal.timeout(30000) });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error("YouTube API " + r.status + ": " + (data.error?.message || "request failed"));
  return data;
}

function parseIsoDuration(iso) {
  const m = String(iso || "").match(/^PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?$/);
  if (!m) return 0;
  return (+m[1] || 0) * 3600 + (+m[2] || 0) * 60 + (+m[3] || 0);
}

function median(list) {
  const a = list.filter(n => Number.isFinite(n)).sort((x, y) => x - y);
  if (!a.length) return 0;
  const mid = Math.floor(a.length / 2);
  return a.length % 2 ? a[mid] : (a[mid - 1] + a[mid]) / 2;
}

async function resolveChannel(input) {
  const q = String(input || (isSet(YT_CHANNEL) ? YT_CHANNEL : "")).trim();
  const params = { part: "snippet,contentDetails,statistics" };
  let forceOAuth = false;

  if (!q) {
    if (!hasOAuth()) throw new Error("Channel batao (example: @FactTazic) ya Render me YT_CHANNEL set karo.");
    params.mine = "true";
    forceOAuth = true;
  } else if (/^UC[\w-]{22}$/.test(q)) {
    params.id = q;
  } else {
    params.forHandle = q.startsWith("@") ? q : "@" + q;
  }

  const d = await ytGet("channels", params, forceOAuth);
  const c = d.items?.[0];
  if (!c) throw new Error("Channel not found: " + (q || "mine") + ". Handle/ID check karo.");
  return {
    id: c.id,
    title: c.snippet?.title || "",
    handle: c.snippet?.customUrl || "",
    uploads: c.contentDetails?.relatedPlaylists?.uploads,
    subscribers: c.statistics?.hiddenSubscriberCount ? null : Number(c.statistics?.subscriberCount || 0),
    totalViews: Number(c.statistics?.viewCount || 0),
    videoCount: Number(c.statistics?.videoCount || 0)
  };
}

function normalizeVideo(v) {
  const published = new Date(v.snippet?.publishedAt || Date.now());
  const ageDays = Math.max((Date.now() - published.getTime()) / 86400000, 0);
  const views = Number(v.statistics?.viewCount || 0);
  return {
    id: v.id,
    title: v.snippet?.title || "",
    description: v.snippet?.description || "",
    tags: v.snippet?.tags || [],
    publishedAt: published.toISOString(),
    ageDays,
    views,
    likes: Number(v.statistics?.likeCount || 0),
    comments: Number(v.statistics?.commentCount || 0),
    durationSec: parseIsoDuration(v.contentDetails?.duration),
    viewsPerDay: views / Math.max(ageDays, 1)
  };
}

async function videosByIds(ids) {
  const out = [];
  for (let i = 0; i < ids.length; i += 50) {
    const d = await ytGet("videos", { part: "snippet,statistics,contentDetails", id: ids.slice(i, i + 50).join(",") });
    for (const v of d.items || []) out.push(normalizeVideo(v));
  }
  return out;
}

async function recentVideos(ch, count = 20) {
  const ids = [];
  let pageToken = "";
  while (ids.length < count) {
    const d = await ytGet("playlistItems", {
      part: "contentDetails",
      playlistId: ch.uploads,
      maxResults: Math.min(50, count - ids.length),
      pageToken
    });
    for (const it of d.items || []) ids.push(it.contentDetails.videoId);
    if (!d.nextPageToken) break;
    pageToken = d.nextPageToken;
  }
  const videos = await videosByIds(ids);
  return videos.sort((a, b) => new Date(b.publishedAt) - new Date(a.publishedAt));
}

const fmtDur = s => Math.floor(s / 60) + "m" + String(s % 60).padStart(2, "0") + "s";
const fmtDay = iso => iso.slice(0, 10);

function videoLine(v, i) {
  return (i + 1) + ". [" + fmtDay(v.publishedAt) + "] " + v.title +
    " | " + v.views + " views | " + Math.round(v.viewsPerDay) + "/day | " +
    v.likes + " likes | " + v.comments + " comments | " + fmtDur(v.durationSec) +
    " | id " + v.id;
}

function channelHeader(ch) {
  return "Channel: " + ch.title + (ch.handle ? " (" + ch.handle + ")" : "") +
    " | subscribers: " + (ch.subscribers === null ? "hidden" : ch.subscribers) +
    " | total views: " + ch.totalViews + " | videos: " + ch.videoCount;
}

async function analyzeChannelText(channelInput, count = 20) {
  const ch = await resolveChannel(channelInput);
  const videos = await recentVideos(ch, count);
  if (!videos.length) return channelHeader(ch) + "\nIs channel pe abhi koi public video nahi mili.";

  // Videos younger than 2 days are not fair to rank (views still coming in).
  const ranked = videos.filter(v => v.ageDays >= 2);
  const med = median(ranked.map(v => v.viewsPerDay));
  const byPerf = [...ranked].sort((a, b) => b.viewsPerDay - a.viewsPerDay);

  const lines = [];
  lines.push(channelHeader(ch));
  lines.push("Videos checked: " + videos.length + " (latest first). Median views/day (videos 2+ days old): " + Math.round(med));
  lines.push("");
  lines.push("ALL VIDEOS:");
  videos.forEach((v, i) => lines.push(videoLine(v, i)));
  if (byPerf.length >= 2) {
    lines.push("");
    lines.push("BEST (views/day):");
    byPerf.slice(0, 3).forEach((v, i) => lines.push(videoLine(v, i)));
    lines.push("");
    lines.push("WEAKEST (views/day):");
    byPerf.slice(-3).reverse().forEach((v, i) => lines.push(videoLine(v, i)));
  }
  lines.push("");
  lines.push("Note: views, likes, comments public data hain. Retention aur CTR sirf YouTube Studio / private analytics se aate hain.");
  return lines.join("\n");
}

async function groqAsk(system, user, temperature = 0.5) {
  if (!groq) throw new Error("GROQ_API_KEY missing in Render.");
  const response = await groq.chat.completions.create({
    model: process.env.GROQ_TEXT_MODEL || "openai/gpt-oss-120b",
    messages: [
      { role: "system", content: system },
      { role: "user", content: user }
    ],
    temperature,
    max_completion_tokens: Number(process.env.GROQ_MAX_TOKENS || 8000)
  });
  return response.choices?.[0]?.message?.content || "";
}

const ANALYST_SYSTEM =
  "You are a careful YouTube growth analyst for a Hindi/Hinglish fact channel. " +
  "Use ONLY the numbers and text given to you. Never invent statistics, retention, CTR or reasons that the data does not show. " +
  "When the data cannot prove a cause, say 'possible reason' and say what to check in YouTube Studio. " +
  "Write in simple Roman Hinglish, short points, practical.";

// Private analytics for one video (needs yt-analytics.readonly scope). Returns text or a short note.
async function privateVideoAnalytics(video) {
  if (!hasOAuth()) return "Private analytics: OAuth set nahi hai, isliye retention nahi dekh paya.";
  try {
    const token = await ytAccessToken();
    const url = new URL("https://youtubeanalytics.googleapis.com/v2/reports");
    url.searchParams.set("ids", "channel==MINE");
    url.searchParams.set("startDate", fmtDay(video.publishedAt));
    url.searchParams.set("endDate", new Date().toISOString().slice(0, 10));
    url.searchParams.set("metrics", "views,estimatedMinutesWatched,averageViewDuration,averageViewPercentage,subscribersGained");
    url.searchParams.set("filters", "video==" + video.id);
    const r = await fetch(url, { headers: { Authorization: "Bearer " + token }, signal: AbortSignal.timeout(30000) });
    const d = await r.json().catch(() => ({}));
    if (!r.ok) return "Private analytics nahi mili: " + (d.error?.message || r.status);
    const row = d.rows?.[0];
    if (!row) return "Private analytics: abhi data nahi mila.";
    return "Private analytics: views " + row[0] + ", watch minutes " + row[1] +
      ", avg view duration " + row[2] + "s, avg viewed " + Number(row[3]).toFixed(1) + "%, subscribers gained " + row[4];
  } catch (e) {
    return "Private analytics nahi mili: " + e.message;
  }
}

async function whyNotViralText(videoId, channelInput) {
  const id = String(videoId || "").trim().replace(/^.*(?:v=|youtu\.be\/|shorts\/)/, "").slice(0, 11);
  const [video] = await videosByIds([id]);
  if (!video) throw new Error("Video not found: " + videoId);

  let compare = "Channel comparison available nahi (channel resolve nahi hua).";
  try {
    const ch = await resolveChannel(channelInput);
    const vids = (await recentVideos(ch, 30)).filter(v => v.ageDays >= 2 && v.id !== video.id);
    const med = median(vids.map(v => v.viewsPerDay));
    compare = "Channel median views/day (last " + vids.length + " videos): " + Math.round(med) +
      ". This video: " + Math.round(video.viewsPerDay) + "/day" +
      (med ? " (" + (video.viewsPerDay / med).toFixed(2) + "x of median)." : ".");
  } catch (e) {
    compare = "Channel comparison nahi ho paya: " + e.message;
  }

  const priv = await privateVideoAnalytics(video);
  const facts =
    "Title: " + video.title + "\nPublished: " + fmtDay(video.publishedAt) + " (" + video.ageDays.toFixed(1) + " days ago)" +
    "\nDuration: " + fmtDur(video.durationSec) + "\nViews: " + video.views + " | Likes: " + video.likes + " | Comments: " + video.comments +
    "\nViews/day: " + Math.round(video.viewsPerDay) + "\n" + compare + "\n" + priv +
    "\nTags: " + (video.tags.slice(0, 15).join(", ") || "none") +
    "\nDescription start: " + video.description.slice(0, 400);

  const ai = await groqAsk(ANALYST_SYSTEM,
    "Is video ke data se batao ki ye viral kyun nahi hui.\n\nDATA:\n" + facts +
    "\n\nFormat:\n1) Data kya dikhata hai (2-3 points)\n2) Possible reasons (title, hook, topic, length, upload timing, tags) - har ek 'possible' likho\n" +
    "3) YouTube Studio me kya check karna hai (impressions CTR, average view duration, traffic sources)\n4) Agli video me 3 fix");
  return "VIDEO DATA\n" + facts + "\n\nAI ANALYSIS (data-based opinion, guarantee nahi)\n" + ai;
}

// Weekly research text: last 7 days vs older videos.
async function weeklyResearchText(channelInput) {
  const ch = await resolveChannel(channelInput);
  const videos = await recentVideos(ch, 40);
  const weekAgo = Date.now() - 7 * 86400000;
  const thisWeek = videos.filter(v => new Date(v.publishedAt).getTime() >= weekAgo);
  const older = videos.filter(v => new Date(v.publishedAt).getTime() < weekAgo && v.ageDays >= 2);
  const med = median(older.map(v => v.viewsPerDay));

  let analytics = "";
  if (hasOAuth()) {
    try {
      const token = await ytAccessToken();
      const url = new URL("https://youtubeanalytics.googleapis.com/v2/reports");
      url.searchParams.set("ids", "channel==MINE");
      url.searchParams.set("startDate", new Date(weekAgo).toISOString().slice(0, 10));
      url.searchParams.set("endDate", new Date().toISOString().slice(0, 10));
      url.searchParams.set("metrics", "views,estimatedMinutesWatched,averageViewDuration,subscribersGained");
      const r = await fetch(url, { headers: { Authorization: "Bearer " + token }, signal: AbortSignal.timeout(30000) });
      const d = await r.json().catch(() => ({}));
      const row = d.rows?.[0];
      analytics = r.ok && row
        ? "Last 7 days (private analytics): views " + row[0] + ", watch minutes " + row[1] + ", avg view duration " + row[2] + "s, subscribers gained " + row[3]
        : "Private analytics nahi mili: " + (d.error?.message || "no data");
    } catch (e) {
      analytics = "Private analytics nahi mili: " + e.message;
    }
  }

  const facts = [
    channelHeader(ch),
    "Median views/day of older videos: " + Math.round(med),
    analytics,
    "",
    "VIDEOS PUBLISHED IN LAST 7 DAYS (" + thisWeek.length + "):",
    ...thisWeek.map(videoLine),
    "",
    "OLDER VIDEOS (for comparison):",
    ...older.slice(0, 20).map(videoLine)
  ].filter(x => x !== undefined).join("\n");

  const ai = await groqAsk(ANALYST_SYSTEM,
    "Ye is channel ki 7-din ki research report hai. Sirf neeche ke data se likho.\n\nDATA:\n" + facts +
    "\n\nFormat:\n1) Is hafte kya chala (topic wise, numbers ke saath)\n2) Kya nahi chala aur possible reason\n" +
    "3) Kami kahan hai (upload gap, title pattern, length, topic)\n4) Har weak video: 'viral kyu nahi hui' - possible reasons + kya check karna hai\n" +
    "5) Agle 7 din ke liye 3 topic ideas (sirf wahi jo chal rahe topics se match karein)\n" +
    "Agar is hafte koi video upload nahi hui to ye saaf likho.");

  return "WEEKLY REPORT - " + new Date().toISOString().slice(0, 10) + "\n\n" + facts + "\n\nAI ANALYSIS (data-based opinion, guarantee nahi)\n" + ai;
}

async function telegramSend(text) {
  if (!isSet(TG_TOKEN) || !isSet(TG_CHAT)) return false;
  for (let i = 0; i < text.length; i += 3800) {
    const r = await fetch("https://api.telegram.org/bot" + TG_TOKEN + "/sendMessage", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ chat_id: TG_CHAT, text: text.slice(i, i + 3800) }),
      signal: AbortSignal.timeout(30000)
    });
    if (!r.ok) throw new Error("Telegram error " + r.status);
  }
  return true;
}

// ---- Comments: draft -> approve -> post ----
// Drafts live in server memory only. If Render restarts or sleeps they are lost,
// so post_approved_replies also accepts {commentId, text} directly.
const replyDrafts = new Map();

async function loadUnrepliedComments(ch, videoId, max = 20) {
  const params = { part: "snippet", maxResults: 50, order: "time", textFormat: "plainText" };
  if (videoId) params.videoId = videoId; else params.allThreadsRelatedToChannelId = ch.id;
  const d = await ytGet("commentThreads", params);
  const out = [];
  for (const t of d.items || []) {
    const top = t.snippet?.topLevelComment?.snippet;
    if (!top) continue;
    if (top.authorChannelId?.value === ch.id) continue;      // own comment
    if (t.snippet.totalReplyCount > 0) continue;              // already has a reply
    out.push({
      commentId: t.id,
      videoId: t.snippet.videoId || top.videoId || videoId || "",
      author: top.authorDisplayName || "",
      text: top.textDisplay || top.textOriginal || "",
      likes: top.likeCount || 0
    });
    if (out.length >= max) break;
  }
  return out;
}

function parseJsonArray(text) {
  const m = String(text).match(/\[[\s\S]*\]/);
  if (!m) throw new Error("AI did not return a JSON list.");
  return JSON.parse(m[0]);
}

const RISKY = /(https?:|www\.|\.com|\.in\/|scam|fake|stupid|idiot|hate|fraud|copyright|dislike|sub4sub|subscribe to my|whatsapp|telegram|dm me|\d{10}|bakwas|bekar|gaali)/i;
const looksSafe = text => text.length <= 200 && !text.includes("?") && !RISKY.test(text);

async function makeReplyDrafts({ channelInput, videoId, max = 15 }) {
  const ch = await resolveChannel(channelInput);
  const comments = await loadUnrepliedComments(ch, videoId, Math.min(max, 30));
  if (!comments.length) return { draft    try {
      oldData = JSON.parse(await fs.readFile(file, "utf8"));
    } catch {}

    oldData.push({
      feedback,
      createdAt: new Date().toISOString()
    });

    await fs.writeFile(file, JSON.stringify(oldData, null, 2));

    res.json({
      status: "OK",
      message: "Feedback stored temporarily"
    });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

app.post("/upload", upload.single("file"), (req, res) => {
  if (!req.file) {
    return res.status(400).json({ error: "file required" });
  }

  res.json({
    status: "OK",
    fileId: req.file.filename,
    originalName: req.file.originalname,
    sizeBytes: req.file.size,
    message: "File uploaded to temporary server storage"
  });
});

app.get("/files", async (req, res) => {
  try {
    const files = await fs.readdir(UPLOAD_DIR);

    res.json({
      status: "OK",
      files
    });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

app.post("/api/transcribe", upload.single("file"), async (req, res) => {
  try {
    if (!requireGroq(res)) return;

    if (!req.file) {
      return res.status(400).json({ error: "Audio file required" });
    }

    const transcription = await groq.audio.transcriptions.create({
      file: await fs.open(req.file.path).then(async handle => {
        await handle.close();
        return {
          path: req.file.path,
          name: req.file.originalname
        };
      }),
      model: "whisper-large-v3",
      response_format: "verbose_json"
    });

    res.json({
      status: "OK",
      transcription
    });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

app.post("/api/analyze-video", upload.single("file"), async (req, res) => {
  try {
    if (!requireGroq(res)) return;

    if (!req.file) {
      return res.status(400).json({ error: "Video file required" });
    }

    const result = await groqText(`
Analyze this uploaded video.

Filename: ${req.file.originalname}
File size: ${req.file.size}

Important: Actual video frames have not been visually sent to the AI.
Give a preliminary analysis workflow and explain that frame-based analysis requires FFmpeg extraction and a vision model.
`);

    res.json({
      status: "OK",
      analysis: result
    });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

// =====================================================================
// ===== YouTube channel tools (ADDED - nothing above this was removed) =====
// Needs these Render Environment Variables (values never go in chat):
//   YOUTUBE_API_KEY   - reading public channel/video/comment data
//   YT_CLIENT_ID, YT_CLIENT_SECRET, YT_REFRESH_TOKEN - posting replies + private analytics
//   YT_CHANNEL        - default channel handle (example: @FactTazic) or channel ID (UC...)
//   AUTO_REPLY        - ON or OFF (default OFF)
//   MAX_AUTO_REPLIES  - max automatic replies per run (default 10, hard cap 25)
//   TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID - optional, to receive the weekly report
// A value of NOT_SET counts as "not set".
// =====================================================================
const YT_API_KEY = process.env.YOUTUBE_API_KEY || "";
const YT_CLIENT_ID = process.env.YT_CLIENT_ID || "";
const YT_CLIENT_SECRET = process.env.YT_CLIENT_SECRET || "";
const YT_REFRESH_TOKEN = process.env.YT_REFRESH_TOKEN || "";
const YT_CHANNEL = process.env.YT_CHANNEL || "";
const TG_TOKEN = process.env.TELEGRAM_BOT_TOKEN || "";
const TG_CHAT = process.env.TELEGRAM_CHAT_ID || "";

const isSet = v => Boolean(v) && String(v).trim() !== "" && String(v).trim() !== "NOT_SET";
const hasOAuth = () => isSet(YT_CLIENT_ID) && isSet(YT_CLIENT_SECRET) && isSet(YT_REFRESH_TOKEN);
const autoReplyOn = () => String(process.env.AUTO_REPLY || "OFF").trim().toUpperCase() === "ON";
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));

let ytTokenCache = { token: "", expiresAt: 0 };

async function ytAccessToken() {
  if (!hasOAuth()) {
    throw new Error("YouTube login is not set: add YT_CLIENT_ID, YT_CLIENT_SECRET and YT_REFRESH_TOKEN in Render.");
  }
  if (ytTokenCache.token && Date.now() < ytTokenCache.expiresAt - 60000) return ytTokenCache.token;

  const r = await fetch("https://oauth2.googleapis.com/token", {
    method: "POST",
    headers: { "Content-Type": "application/x-www-form-urlencoded" },
    body: new URLSearchParams({
      client_id: YT_CLIENT_ID,
      client_secret: YT_CLIENT_SECRET,
      refresh_token: YT_REFRESH_TOKEN,
      grant_type: "refresh_token"
    }),
    signal: AbortSignal.timeout(30000)
  });
  const d = await r.json().catch(() => ({}));
  if (!r.ok || !d.access_token) {
    throw new Error("Google login failed: " + (d.error_description || d.error || r.status));
  }
  ytTokenCache = { token: d.access_token, expiresAt: Date.now() + Number(d.expires_in || 3600) * 1000 };
  return ytTokenCache.token;
}

// GET on the YouTube Data API. Uses the API key when available, else the OAuth login.
async function ytGet(endpoint, params = {}, forceOAuth = false) {
  const url = new URL("https://www.googleapis.com/youtube/v3/" + endpoint);
  for (const [k, v] of Object.entries(params)) {
    if (v !== undefined && v !== null && v !== "") url.searchParams.set(k, String(v));
  }
  const headers = {};
  if (!forceOAuth && isSet(YT_API_KEY)) {
    url.searchParams.set("key", YT_API_KEY);
  } else if (hasOAuth()) {
    headers.Authorization = "Bearer " + (await ytAccessToken());
  } else {
    throw new Error("YOUTUBE_API_KEY is not set in Render.");
  }
  const r = await fetch(url, { headers, signal: AbortSignal.timeout(30000) });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error("YouTube API " + r.status + ": " + (data.error?.message || "request failed"));
  return data;
}

function parseIsoDuration(iso) {
  const m = String(iso || "").match(/^PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?$/);
  if (!m) return 0;
  return (+m[1] || 0) * 3600 + (+m[2] || 0) * 60 + (+m[3] || 0);
}

function median(list) {
  const a = list.filter(n => Number.isFinite(n)).sort((x, y) => x - y);
  if (!a.length) return 0;
  const mid = Math.floor(a.length / 2);
  return a.length % 2 ? a[mid] : (a[mid - 1] + a[mid]) / 2;
}

async function resolveChannel(input) {
  const q = String(input || (isSet(YT_CHANNEL) ? YT_CHANNEL : "")).trim();
  const params = { part: "snippet,contentDetails,statistics" };
  let forceOAuth = false;

  if (!q) {
    if (!hasOAuth()) throw new Error("Channel batao (example: @FactTazic) ya Render me YT_CHANNEL set karo.");
    params.mine = "true";
    forceOAuth = true;
  } else if (/^UC[\w-]{22}$/.test(q)) {
    params.id = q;
  } else {
    params.forHandle = q.startsWith("@") ? q : "@" + q;
  }

  const d = await ytGet("channels", params, forceOAuth);
  const c = d.items?.[0];
  if (!c) throw new Error("Channel not found: " + (q || "mine") + ". Handle/ID check karo.");
  return {
    id: c.id,
    title: c.snippet?.title || "",
    handle: c.snippet?.customUrl || "",
    uploads: c.contentDetails?.relatedPlaylists?.uploads,
    subscribers: c.statistics?.hiddenSubscriberCount ? null : Number(c.statistics?.subscriberCount || 0),
    totalViews: Number(c.statistics?.viewCount || 0),
    videoCount: Number(c.statistics?.videoCount || 0)
  };
}

function normalizeVideo(v) {
  const published = new Date(v.snippet?.publishedAt || Date.now());
  const ageDays = Math.max((Date.now() - published.getTime()) / 86400000, 0);
  const views = Number(v.statistics?.viewCount || 0);
  return {
    id: v.id,
    title: v.snippet?.title || "",
    description: v.snippet?.description || "",
    tags: v.snippet?.tags || [],
    publishedAt: published.toISOString(),
    ageDays,
    views,
    likes: Number(v.statistics?.likeCount || 0),
    comments: Number(v.statistics?.commentCount || 0),
    durationSec: parseIsoDuration(v.contentDetails?.duration),
    viewsPerDay: views / Math.max(ageDays, 1)
  };
}

async function videosByIds(ids) {
  const out = [];
  for (let i = 0; i < ids.length; i += 50) {
    const d = await ytGet("videos", { part: "snippet,statistics,contentDetails", id: ids.slice(i, i + 50).join(",") });
    for (const v of d.items || []) out.push(normalizeVideo(v));
  }
  return out;
}

async function recentVideos(ch, count = 20) {
  const ids = [];
  let pageToken = "";
  while (ids.length < count) {
    const d = await ytGet("playlistItems", {
      part: "contentDetails",
      playlistId: ch.uploads,
      maxResults: Math.min(50, count - ids.length),
      pageToken
    });
    for (const it of d.items || []) ids.push(it.contentDetails.videoId);
    if (!d.nextPageToken) break;
    pageToken = d.nextPageToken;
  }
  const videos = await videosByIds(ids);
  return videos.sort((a, b) => new Date(b.publishedAt) - new Date(a.publishedAt));
}

const fmtDur = s => Math.floor(s / 60) + "m" + String(s % 60).padStart(2, "0") + "s";
const fmtDay = iso => iso.slice(0, 10);

function videoLine(v, i) {
  return (i + 1) + ". [" + fmtDay(v.publishedAt) + "] " + v.title +
    " | " + v.views + " views | " + Math.round(v.viewsPerDay) + "/day | " +
    v.likes + " likes | " + v.comments + " comments | " + fmtDur(v.durationSec) +
    " | id " + v.id;
}

function channelHeader(ch) {
  return "Channel: " + ch.title + (ch.handle ? " (" + ch.handle + ")" : "") +
    " | subscribers: " + (ch.subscribers === null ? "hidden" : ch.subscribers) +
    " | total views: " + ch.totalViews + " | videos: " + ch.videoCount;
}

async function analyzeChannelText(channelInput, count = 20) {
  const ch = await resolveChannel(channelInput);
  const videos = await recentVideos(ch, count);
  if (!videos.length) return channelHeader(ch) + "\nIs channel pe abhi koi public video nahi mili.";

  // Videos younger than 2 days are not fair to rank (views still coming in).
  const ranked = videos.filter(v => v.ageDays >= 2);
  const med = median(ranked.map(v => v.viewsPerDay));
  const byPerf = [...ranked].sort((a, b) => b.viewsPerDay - a.viewsPerDay);

  const lines = [];
  lines.push(channelHeader(ch));
  lines.push("Videos checked: " + videos.length + " (latest first). Median views/day (videos 2+ days old): " + Math.round(med));
  lines.push("");
  lines.push("ALL VIDEOS:");
  videos.forEach((v, i) => lines.push(videoLine(v, i)));
  if (byPerf.length >= 2) {
    lines.push("");
    lines.push("BEST (views/day):");
    byPerf.slice(0, 3).forEach((v, i) => lines.push(videoLine(v, i)));
    lines.push("");
    lines.push("WEAKEST (views/day):");
    byPerf.slice(-3).reverse().forEach((v, i) => lines.push(videoLine(v, i)));
  }
  lines.push("");
  lines.push("Note: views, likes, comments public data hain. Retention aur CTR sirf YouTube Studio / private analytics se aate hain.");
  return lines.join("\n");
}

async function groqAsk(system, user, temperature = 0.5) {
  if (!groq) throw new Error("GROQ_API_KEY missing in Render.");
  const response = await groq.chat.completions.create({
    model: process.env.GROQ_TEXT_MODEL || "openai/gpt-oss-120b",
    messages: [
      { role: "system", content: system },
      { role: "user", content: user }
    ],
    temperature,
    max_completion_tokens: Number(process.env.GROQ_MAX_TOKENS || 8000)
  });
  return response.choices?.[0]?.message?.content || "";
}

const ANALYST_SYSTEM =
  "You are a careful YouTube growth analyst for a Hindi/Hinglish fact channel. " +
  "Use ONLY the numbers and text given to you. Never invent statistics, retention, CTR or reasons that the data does not show. " +
  "When the data cannot prove a cause, say 'possible reason' and say what to check in YouTube Studio. " +
  "Write in simple Roman Hinglish, short points, practical.";

// Private analytics for one video (needs yt-analytics.readonly scope). Returns text or a short note.
async function privateVideoAnalytics(video) {
  if (!hasOAuth()) return "Private analytics: OAuth set nahi hai, isliye retention nahi dekh paya.";
  try {
    const token = await ytAccessToken();
    const url = new URL("https://youtubeanalytics.googleapis.com/v2/reports");
    url.searchParams.set("ids", "channel==MINE");
    url.searchParams.set("startDate", fmtDay(video.publishedAt));
    url.searchParams.set("endDate", new Date().toISOString().slice(0, 10));
    url.searchParams.set("metrics", "views,estimatedMinutesWatched,averageViewDuration,averageViewPercentage,subscribersGained");
    url.searchParams.set("filters", "video==" + video.id);
    const r = await fetch(url, { headers: { Authorization: "Bearer " + token }, signal: AbortSignal.timeout(30000) });
    const d = await r.json().catch(() => ({}));
    if (!r.ok) return "Private analytics nahi mili: " + (d.error?.message || r.status);
    const row = d.rows?.[0];
    if (!row) return "Private analytics: abhi data nahi mila.";
    return "Private analytics: views " + row[0] + ", watch minutes " + row[1] +
      ", avg view duration " + row[2] + "s, avg viewed " + Number(row[3]).toFixed(1) + "%, subscribers gained " + row[4];
  } catch (e) {
    return "Private analytics nahi mili: " + e.message;
  }
}

async function whyNotViralText(videoId, channelInput) {
  const id = String(videoId || "").trim().replace(/^.*(?:v=|youtu\.be\/|shorts\/)/, "").slice(0, 11);
  const [video] = await videosByIds([id]);
  if (!video) throw new Error("Video not found: " + videoId);

  let compare = "Channel comparison available nahi (channel resolve nahi hua).";
  try {
    const ch = await resolveChannel(channelInput);
    const vids = (await recentVideos(ch, 30)).filter(v => v.ageDays >= 2 && v.id !== video.id);
    const med = median(vids.map(v => v.viewsPerDay));
    compare = "Channel median views/day (last " + vids.length + " videos): " + Math.round(med) +
      ". This video: " + Math.round(video.viewsPerDay) + "/day" +
      (med ? " (" + (video.viewsPerDay / med).toFixed(2) + "x of median)." : ".");
  } catch (e) {
    compare = "Channel comparison nahi ho paya: " + e.message;
  }

  const priv = await privateVideoAnalytics(video);
  const facts =
    "Title: " + video.title + "\nPublished: " + fmtDay(video.publishedAt) + " (" + video.ageDays.toFixed(1) + " days ago)" +
    "\nDuration: " + fmtDur(video.durationSec) + "\nViews: " + video.views + " | Likes: " + video.likes + " | Comments: " + video.comments +
    "\nViews/day: " + Math.round(video.viewsPerDay) + "\n" + compare + "\n" + priv +
    "\nTags: " + (video.tags.slice(0, 15).join(", ") || "none") +
    "\nDescription start: " + video.description.slice(0, 400);

  const ai = await groqAsk(ANALYST_SYSTEM,
    "Is video ke data se batao ki ye viral kyun nahi hui.\n\nDATA:\n" + facts +
    "\n\nFormat:\n1) Data kya dikhata hai (2-3 points)\n2) Possible reasons (title, hook, topic, length, upload timing, tags) - har ek 'possible' likho\n" +
    "3) YouTube Studio me kya check karna hai (impressions CTR, average view duration, traffic sources)\n4) Agli video me 3 fix");
  return "VIDEO DATA\n" + facts + "\n\nAI ANALYSIS (data-based opinion, guarantee nahi)\n" + ai;
}

// Weekly research text: last 7 days vs older videos.
async function weeklyResearchText(channelInput) {
  const ch = await resolveChannel(channelInput);
  const videos = await recentVideos(ch, 40);
  const weekAgo = Date.now() - 7 * 86400000;
  const thisWeek = videos.filter(v => new Date(v.publishedAt).getTime() >= weekAgo);
  const older = videos.filter(v => new Date(v.publishedAt).getTime() < weekAgo && v.ageDays >= 2);
  const med = median(older.map(v => v.viewsPerDay));

  let analytics = "";
  if (hasOAuth()) {
    try {
      const token = await ytAccessToken();
      const url = new URL("https://youtubeanalytics.googleapis.com/v2/reports");
      url.searchParams.set("ids", "channel==MINE");
      url.searchParams.set("startDate", new Date(weekAgo).toISOString().slice(0, 10));
      url.searchParams.set("endDate", new Date().toISOString().slice(0, 10));
      url.searchParams.set("metrics", "views,estimatedMinutesWatched,averageViewDuration,subscribersGained");
      const r = await fetch(url, { headers: { Authorization: "Bearer " + token }, signal: AbortSignal.timeout(30000) });
      const d = await r.json().catch(() => ({}));
      const row = d.rows?.[0];
      analytics = r.ok && row
        ? "Last 7 days (private analytics): views " + row[0] + ", watch minutes " + row[1] + ", avg view duration " + row[2] + "s, subscribers gained " + row[3]
        : "Private analytics nahi mili: " + (d.error?.message || "no data");
    } catch (e) {
      analytics = "Private analytics nahi mili: " + e.message;
    }
  }

  const facts = [
    channelHeader(ch),
    "Median views/day of older videos: " + Math.round(med),
    analytics,
    "",
    "VIDEOS PUBLISHED IN LAST 7 DAYS (" + thisWeek.length + "):",
    ...thisWeek.map(videoLine),
    "",
    "OLDER VIDEOS (for comparison):",
    ...older.slice(0, 20).map(videoLine)
  ].filter(x => x !== undefined).join("\n");

  const ai = await groqAsk(ANALYST_SYSTEM,
    "Ye is channel ki 7-din ki research report hai. Sirf neeche ke data se likho.\n\nDATA:\n" + facts +
    "\n\nFormat:\n1) Is hafte kya chala (topic wise, numbers ke saath)\n2) Kya nahi chala aur possible reason\n" +
    "3) Kami kahan hai (upload gap, title pattern, length, topic)\n4) Har weak video: 'viral kyu nahi hui' - possible reasons + kya check karna hai\n" +
    "5) Agle 7 din ke liye 3 topic ideas (sirf wahi jo chal rahe topics se match karein)\n" +
    "Agar is hafte koi video upload nahi hui to ye saaf likho.");

  return "WEEKLY REPORT - " + new Date().toISOString().slice(0, 10) + "\n\n" + facts + "\n\nAI ANALYSIS (data-based opinion, guarantee nahi)\n" + ai;
}

async function telegramSend(text) {
  if (!isSet(TG_TOKEN) || !isSet(TG_CHAT)) return false;
  for (let i = 0; i < text.length; i += 3800) {
    const r = await fetch("https://api.telegram.org/bot" + TG_TOKEN + "/sendMessage", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ chat_id: TG_CHAT, text: text.slice(i, i + 3800) }),
      signal: AbortSignal.timeout(30000)
    });
    if (!r.ok) throw new Error("Telegram error " + r.status);
  }
  return true;
}

// ---- Comments: draft -> approve -> post ----
// Drafts live in server memory only. If Render restarts or sleeps they are lost,
// so post_approved_replies also accepts {commentId, text} directly.
const replyDrafts = new Map();

async function loadUnrepliedComments(ch, videoId, max = 20) {
  const params = { part: "snippet", maxResults: 50, order: "time", textFormat: "plainText" };
  if (videoId) params.videoId = videoId; else params.allThreadsRelatedToChannelId = ch.id;
  const d = await ytGet("commentThreads", params);
  const out = [];
  for (const t of d.items || []) {
    const top = t.snippet?.topLevelComment?.snippet;
    if (!top) continue;
    if (top.authorChannelId?.value === ch.id) continue;      // own comment
    if (t.snippet.totalReplyCount > 0) continue;              // already has a reply
    out.push({
      commentId: t.id,
      videoId: t.snippet.videoId || top.videoId || videoId || "",
      author: top.authorDisplayName || "",
      text: top.textDisplay || top.textOriginal || "",
      likes: top.likeCount || 0
    });
    if (out.length >= max) break;
  }
  return out;
}

function parseJsonArray(text) {
  const m = String(text).match(/\[[\s\S]*\]/);
  if (!m) throw new Error("AI did not return a JSON list.");
  return JSON.parse(m[0]);
}

const RISKY = /(https?:|www\.|\.com|\.in\/|scam|fake|stupid|idiot|hate|fraud|copyright|dislike|sub4sub|subscribe to my|whatsapp|telegram|dm me|\d{10}|bakwas|bekar|gaali)/i;
const looksSafe = text => text.length <= 200 && !text.includes("?") && !RISKY.test(text);

async function makeReplyDrafts({ channelInput, videoId, max = 15 }) {
  const ch = await resolveChannel(channelInput);
  const comments = await loadUnrepliedComments(ch, videoId, Math.min(max, 30));
  if (!comments.length) return { draft