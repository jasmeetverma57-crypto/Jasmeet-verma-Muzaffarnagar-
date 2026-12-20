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

function createMcpServer() {
const mcp = new McpServer({
  name: "Jasmeet AI Connect",
  version: "2.0.0"
});

mcp.tool(
  "generate_video_script",
  "Generate a video script with AI",
  {
    topic: z.string(),
    platform: z.string().optional(),
    durationSeconds: z.number().optional(),
    language: z.string().optional()
  },
  async ({ topic, platform = "YouTube Shorts", durationSeconds = 45, language = "Roman Hinglish" }) => {
    if (!groq) {
      return {
        content: [{ type: "text", text: "GROQ_API_KEY missing" }]
      };
    }

    const result = await groqText(`
Create a video script.
Topic: ${topic}
Platform: ${platform}
Duration: ${durationSeconds}
Language: ${language}
Include hook, script, visuals, SFX and CTA.
`);

    return {
      content: [{ type: "text", text: result }]
    };
  }
);

mcp.tool(
  "create_editing_plan",
  "Generate a professional video editing plan",
  {
    transcript: z.string(),
    style: z.string().optional()
  },
  async ({ transcript, style = "viral short video" }) => {
    if (!groq) {
      return {
        content: [{ type: "text", text: "GROQ_API_KEY missing" }]
      };
    }

    const result = await groqText(`
Create a detailed video editing plan.
Transcript: ${transcript}
Style: ${style}
Include:
- Cuts and pacing
- B-roll suggestions
- Captions (Roman English/Hinglish only, never Devanagari)
- Transitions and zooms
- SFX and background music mood
- Motion graphics: on-screen text (Roman Hinglish), animation style, exact timing, colors, and where each one appears in the video
- Retention improvement tips
- Recommended apps: for each step, suggest the best app ONLY from the list below (name + short reason)

Available apps:
${APPS_GUIDE}

Do not claim to edit the actual timeline or control any app. Return an actionable plan.
`);

    return {
      content: [{ type: "text", text: result }]
    };
  }
);

mcp.tool(
  "create_thumbnail_brief",
  "Create a thumbnail design brief",
  {
    topic: z.string(),
    platform: z.string().optional()
  },
  async ({ topic, platform = "YouTube" }) => {
    if (!groq) {
      return {
        content: [{ type: "text", text: "GROQ_API_KEY missing" }]
      };
    }

    const result = await groqText(`
Create a thumbnail brief.
Topic: ${topic}
Platform: ${platform}
Include composition, background, subject, lighting, colors and image prompt.
`);

    return {
      content: [{ type: "text", text: result }]
    };
  }
);

const fail = text => ({ content: [{ type: "text", text }], isError: true });

mcp.tool(
  "list_editing_apps",
  "List the 21 video/photo editing apps this server knows (name + best use). Optional search word. Suggestion list only; apps are not controlled by this server.",
  { query: z.string().optional() },
  async ({ query }) => {
    const apps = searchApps(query);
    const text = apps.length
      ? apps.map(a => a.id + ". " + a.name + " - " + a.bestFor).join("\n")
      : "No app matched that search.";
    return { content: [{ type: "text", text }] };
  }
);

mcp.tool(
  "list_videos",
  "List the files the user has uploaded, with their fileIds.",
  {},
  async () => {
    const names = await fs.readdir(UPLOAD_DIR);
    const out = [];
    for (const name of names) {
      if (/\.(jpg|mp3|json)$/i.test(name)) continue;
      const st = await fs.stat(path.join(UPLOAD_DIR, name));
      out.push({ fileId: name, sizeBytes: st.size, uploadedAt: st.mtime.toISOString() });
    }
    return { content: [{ type: "text", text: JSON.stringify(out) }] };
  }
);

mcp.tool(
  "see_video",
  "Look at an uploaded video: returns still frames as images, spread evenly over the given time range.",
  {
    fileId: z.string(),
    frames: z.number().int().min(1).max(12).default(8),
    startSeconds: z.number().min(0).optional(),
    endSeconds: z.number().min(0).optional()
  },
  async ({ fileId, frames, startSeconds, endSeconds }) => {
    try {
      const file = uploadedPath(fileId);
      await fs.access(file);
      return { content: await extractFrames(file, frames, startSeconds, endSeconds) };
    } catch (e) {
      return fail("Could not read frames: " + e.message);
    }
  }
);

mcp.tool(
  "hear_video",
  "Listen to an uploaded video: returns a timestamped speech-to-text transcript of its audio.",
  { fileId: z.string() },
  async ({ fileId }) => {
    try {
      const file = uploadedPath(fileId);
      await fs.access(file);
      return { content: [{ type: "text", text: await transcribeFile(file) }] };
    } catch (e) {
      return fail("Could not transcribe: " + e.message);
    }
  }
);

return mcp;
}

app.post("/mcp", authenticate, async (req, res) => {
  const server = createMcpServer();
  const transport = new StreamableHTTPServerTransport({
    sessionIdGenerator: undefined
  });

  res.on("close", () => {
    transport.close();
    server.close();
  });

  try {
    await server.connect(transport);
    await transport.handleRequest(req, res, req.body);
  } catch (error) {
    console.error("MCP error:", error);
    if (!res.headersSent) {
      res.status(500).json({ error: "MCP request failed" });
    }
  }
});

app.get("/mcp", (req, res) => {
  res.status(405).set("Allow", "POST").send("MCP requires POST requests.");
});

app.use((error, req, res, next) => {
  console.error(error);

  if (error instanceof multer.MulterError) {
    return res.status(413).json({
      error: "Upload too large or upload limit exceeded",
      details: error.message
    });
  }

  res.status(500).json({
    error: error.message || "Internal server error"
  });
});

app.listen(PORT, () => {
  console.log(`Jasmeet AI Connect running on port ${PORT}`);
});