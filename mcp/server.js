
/**
 * Jasmeet AI Connect
 * Express + Groq + Whisper + Vision + FFmpeg + MCP
 * Node.js 20+
 *
 * AI generates analysis, plans and assets.
 * It does NOT directly control Premiere, Canva or OpusClip.
 * Uploads and feedback are temporary/in-memory.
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

const execFileAsync = promisify(execFile);
const app = express();

const PORT = Number(process.env.PORT || 3000);
const AUTH_TOKEN = process.env.MCP_AUTH_TOKEN || "";
const GROQ_API_KEY = process.env.GROQ_API_KEY || "";

const TEXT_MODEL = process.env.GROQ_TEXT_MODEL || "openai/gpt-oss-120b";
const VISION_MODEL = process.env.GROQ_VISION_MODEL || "qwen/qwen3.8-27b";
const WHISPER_MODEL = process.env.GROQ_WHISPER_MODEL || "whisper-large-v3-turbo";

const UPLOAD_DIR = path.join(os.tmpdir(), "jasmeet-ai-connect");
const MAX_UPLOAD_MB = Math.min(Math.max(Number(process.env.MAX_UPLOAD_MB || 100), 1), 500);
const AUDIO_MAX_MB = Math.min(Math.max(Number(process.env.GROQ_AUDIO_MAX_MB || 25), 1), 100);

const mediaFiles = new Map();
const feedbackMemory = [];
const MAX_FEEDBACK = 100;

const groq = GROQ_API_KEY ? new Groq({ apiKey: GROQ_API_KEY }) : null;

await fs.mkdir(UPLOAD_DIR, { recursive: true });

app.disable("x-powered-by");
app.use(cors({
  origin: process.env.CORS_ORIGIN || "*",
  methods: ["GET", "POST", "OPTIONS"],
  allowedHeaders: [
    "Content-Type",
    "Authorization",
    "X-API-Key",
    "mcp-session-id",
    "MCP-Protocol-Version",
    "Accept"
  ]
}));
app.use(express.json({ limit: "10mb" }));

// ---------------- AUTH ----------------

function safeTokenEquals(a, b) {
  if (!a || !b) return false;
  const x = Buffer.from(String(a));
  const y = Buffer.from(String(b));
  return x.length === y.length && crypto.timingSafeEqual(x, y);
}

function requireAuth(req, res, next) {
  if (!AUTH_TOKEN) {
    return res.status(503).json({
      error: "MCP_AUTH_TOKEN missing. Configure it in Render Environment."
    });
  }

  const bearer = (req.headers.authorization || "").replace(/^Bearer\s+/i, "");
  const apiKey = req.headers["x-api-key"] || "";

  if (![bearer, apiKey].some(v => safeTokenEquals(v, AUTH_TOKEN))) {
    return res.status(401).json({ error: "Unauthorized" });
  }

  next();
}

function requireGroq() {
  if (!groq) throw new Error("GROQ_API_KEY missing in Render Environment.");
}

// ---------------- UPLOAD ----------------

const upload = multer({
  dest: UPLOAD_DIR,
  limits: {
    fileSize: MAX_UPLOAD_MB * 1024 * 1024,
    files: 1
  },
  fileFilter(req, file, cb) {
    const ext = path.extname(file.originalname || "").toLowerCase();
    const allowed = /\.(mp4|mov|m4v|webm|mkv|avi|mp3|wav|m4a|aac|ogg|flac|mpeg|mpga|jpg|jpeg|png|webp)$/i;
    if (file.mimetype.startsWith("video/") ||
        file.mimetype.startsWith("audio/") ||
        file.mimetype.startsWith("image/") ||
        allowed.test(ext) ||
        file.mimetype === "application/octet-stream") {
      return cb(null, true);
    }
    cb(new Error("Unsupported media type"));
  }
});

function getFile(id) {
  const file = mediaFiles.get(id);
  if (!file) throw new Error("File not found. Upload it again.");
  return file;
}

function isVideo(file) {
  return file.mimeType.startsWith("video/") ||
    /\.(mp4|mov|m4v|webm|mkv|avi)$/i.test(file.originalName);
}

function isAudio(file) {
  return file.mimeType.startsWith("audio/") ||
    /\.(mp3|wav|m4a|aac|ogg|flac|mpeg|mpga)$/i.test(file.originalName);
}

// ---------------- GROQ TEXT ----------------

async function generateText(prompt, system = "You are a professional AI video production assistant.", maxTokens = 3000) {
  requireGroq();

  const result = await groq.chat.completions.create({
    model: TEXT_MODEL,
    messages: [
      { role: "system", content: system },
      { role: "user", content: prompt }
    ],
    temperature: 0.35,
    max_completion_tokens: maxTokens
  });

  return result.choices?.[0]?.message?.content?.trim() || "Empty AI response";
}

// ---------------- WHISPER ----------------

async function transcribe(filePath, language = "") {
  requireGroq();

  const stat = await fs.stat(filePath);
  if (stat.size > AUDIO_MAX_MB * 1024 * 1024) {
    throw new Error(`Whisper file limit ${AUDIO_MAX_MB} MB se bada hai.`);
  }

  const options = {
    file: await fs.open(filePath, "r").then(f => f.createReadStream()),
    model: WHISPER_MODEL,
    response_format: "verbose_json",
    temperature: 0
  };

  if (/^[a-z]{2}$/i.test(language)) {
    options.language = language.toLowerCase();
  }

  const result = await groq.audio.transcriptions.create(options);

  return {
    text: result.text || "",
    language: result.language || language || "detected",
    duration: result.duration ?? null,
    segments: result.segments || []
  };
}

async function transcribeMedia(file) {
  if (isAudio(file)) {
    return transcribe(file.path);
  }

  if (!isVideo(file)) {
    throw new Error("Transcription ke liye audio ya video file upload karo.");
  }

  if (!ffmpegPath) throw new Error("FFmpeg unavailable.");

  const audioPath = path.join(UPLOAD_DIR, `audio-${crypto.randomUUID()}.mp3`);

  try {
    await execFileAsync(ffmpegPath, [
      "-hide_banner", "-loglevel", "error",
      "-i", file.path,
      "-vn",
      "-ac", "1",
      "-ar", "16000",
      "-b:a", "64k",
      "-t", "600",
      "-y", audioPath
    ], { timeout: 180000 });

    return await transcribe(audioPath);
  } finally {
    await fs.rm(audioPath, { force: true }).catch(() => {});
  }
}

// ---------------- FFMPEG VIDEO ----------------

async function getDuration(filePath) {
  const result = await execFileAsync(ffmpegPath, [
    "-hide_banner", "-i", filePath
  ], { timeout: 30000, maxBuffer: 5 * 1024 * 1024 }).catch(e => e);

  const diagnostic = String(result.stderr || result.message || "");
  const match = diagnostic.match(/Duration:\s*(\d{2}):(\d{2}):(\d{2}(?:\.\d+)?)/);

  if (!match) throw new Error("Video duration detect nahi hui.");

  return Number(match[1]) * 3600 + Number(match[2]) * 60 + Number(match[3]);
}

async function extractFrames(filePath) {
  if (!ffmpegPath) throw new Error("FFmpeg unavailable.");

  const duration = await getDuration(filePath);
  const times = [...new Set([
    0,
    duration / 2,
    Math.max(0, duration - 0.5)
  ])].map(t => Math.min(t, Math.max(0, duration - 0.05)));

  const frames = [];

  for (let i = 0; i < times.length && i < 3; i++) {
    const output = path.join(UPLOAD_DIR, `frame-${crypto.randomUUID()}.jpg`);

    try {
      await execFileAsync(ffmpegPath, [
        "-hide_banner", "-loglevel", "error",
        "-ss", String(times[i]),
        "-i", filePath,
        "-frames:v", "1",
        "-vf", "scale=768:-2",
        "-q:v", "5",
        "-y", output
      ], { timeout: 60000 });

      const buffer = await fs.readFile(output);

      frames.push({
        time: Number(times[i].toFixed(2)),
        base64: buffer.toString("base64")
      });
    } finally {
      await fs.rm(output, { force: true }).catch(() => {});
    }
  }

  if (!frames.length) throw new Error("Video frames extract nahi hue.");

  return { duration, frames };
}

// ---------------- VISION ----------------

async function analyzeVideo(filePath) {
  requireGroq();

  const extracted = await extractFrames(filePath);

  const content = [{
    type: "text",
    text: `Analyze ONLY these sampled video frames.
Duration: ${extracted.duration}s.
Frame times: ${extracted.frames.map(f => f.time).join(", ")}.
Describe visible objects, setting, camera framing, lighting, readable text,
visual quality, continuity observations, B-roll ideas and editing opportunities.
Separate observations from suggestions. Never invent unseen actions.
Mention that this is sampled-frame analysis, not continuous video understanding.`
  }];

  for (const frame of extracted.frames) {
    content.push({
      type: "image_url",
      image_url: { url: `data:image/jpeg;base64,${frame.base64}` }
    });
  }

  const result = await groq.chat.completions.create({
    model: VISION_MODEL,
    messages: [{ role: "user", content }],
    temperature: 0.2,
    max_completion_tokens: 2000
  });

  return {
    model: VISION_MODEL,
    durationSeconds: extracted.duration,
    framesAnalyzed: extracted.frames.map(f => f.time),
    analysis: result.choices?.[0]?.message?.content || ""
  };
}

// ---------------- AI FEATURES ----------------

async function scriptGenerator(input) {
  return generateText(`
Create a professional ${input.platform || "YouTube Shorts"} script.
Topic: ${input.topic}
Duration: ${input.durationSeconds || 45}s
Language: ${input.language || "Roman Hinglish"}
Tone: ${input.tone || "high retention, clear and engaging"}
Audience: ${input.audience || "general"}
Context: ${input.context || "none"}
Return 3 hooks, time-coded full script, scene visuals, captions,
sound mood, CTA, titles, description and hashtags.
Do not invent statistics. Mark facts requiring verification.
`, "You are a professional factual video scriptwriter.", 3500);
}

async function editingPlan(input) {
  return generateText(`
Create a practical video editing plan.
Platform: ${input.platform || "YouTube Shorts"}
Style: ${input.style || "professional"}
Duration: ${input.durationSeconds || "unknown"}
Transcript: ${input.transcript || "not supplied"}
Visual analysis: ${input.visualAnalysis || "not supplied"}
Instructions: ${input.instructions || "none"}
Give time range, cut/action, visuals, captions, SFX/music, transitions and reasons.
Include hook, dead-air removal, zoom, B-roll, audio cleanup, pacing,
subtitle safe zones, export settings and final quality checklist.
Never claim edits were actually applied.
`, "You are an expert short-form video editor.", 4000);
}

async function motionGraphics(input) {
  let html = await generateText(`
Return ONLY a self-contained HTML motion graphic.
Brief: ${input.brief || input.title || "Modern title card"}
Format: ${input.aspectRatio || "9:16"}
Style: ${input.style || "dark premium, light-gold accents"}
Text: ${input.text || input.title || ""}
Use embedded CSS and inline SVG. No external libraries, images, fonts,
scripts, network requests or audio. Responsive, readable and safe margins.
`, "You generate safe HTML CSS SVG video overlay templates.", 3500);

  return html.replace(/^```html\s*/i, "").replace(/\s*```$/i, "").trim();
}

async function thumbnailBrief(input) {
  return generateText(`
Create 3 YouTube thumbnail concepts.
Topic: ${input.topic}
Main idea: ${input.mainIdea || "derive from topic"}
Brand: ${input.brand || "creator"}
Style: ${input.style || "high contrast professional"}
For each: focal subject, composition, background, 2-5 word text,
color, mobile readability and precise image generation prompt.
Do not add irrelevant text or invent a supplied real person.
`, "You are a professional YouTube thumbnail art director.", 2500);
}

async function adobeAssistant(input) {
  return generateText(`
Prepare Premiere Pro editing instructions.
Goal: ${input.goal || "Professional short-form edit"}
Transcript: ${input.transcript || "not supplied"}
Editing plan: ${input.editingPlan || "not supplied"}
Footage notes: ${input.footageNotes || "not supplied"}
Premiere version: ${input.version || "unknown"}
Give ordered workflow for sequence, cuts, captions, audio, color, B-roll,
reliable shortcuts, export and quality checks.
Do not claim you opened Premiere or edited/exported a timeline.
`, "You are an Adobe Premiere Pro workflow assistant.", 3000);
}

// ---------------- FEEDBACK ----------------

function saveFeedback(input) {
  const item = {
    id: crypto.randomUUID(),
    feedback: input.feedback,
    rating: input.rating || "",
    createdAt: new Date().toISOString()
  };

  feedbackMemory.push(item);
  if (feedbackMemory.length > MAX_FEEDBACK) feedbackMemory.shift();

  return item;
}

// ---------------- HTTP ROUTES ----------------

app.get("/", (_req, res) => {
  res.json({
    name: "Jasmeet AI Connect",
    status: "running",
    endpoints: [
      "/health", "POST /upload", "GET /files",
      "POST /api/transcribe", "POST /api/analyze-video",
      "POST /api/script", "POST /api/editing-plan",
      "POST /api/motion-graphics", "POST /api/thumbnail-brief",
      "POST /api/adobe-assistant", "POST /api/feedback",
      "POST /mcp"
    ]
  });
});

app.get("/health", (_req, res) => {
  res.json({
    status: "OK",
    server: "Jasmeet AI Connect",
    groqConfigured: Boolean(groq),
    authConfigured: Boolean(AUTH_TOKEN),
    mcp: true,
    ffmpeg: Boolean(ffmpegPath),
    textModel: TEXT_MODEL,
    visionModel: VISION_MODEL,
    whisperModel: WHISPER_MODEL,
    uploadLimitMB: MAX_UPLOAD_MB,
    note: "Health checks configuration only, not external API calls."
  });
});

app.post("/upload", requireAuth, upload.single("file"), (req, res) => {
  if (!req.file) return res.status(400).json({ error: "Upload a file using multipart field 'file'." });

  const id = crypto.randomUUID();
  const record = {
    id,
    path: req.file.path,
    originalName: path.basename(req.file.originalname || "upload"),
    mimeType: req.file.mimetype || "application/octet-stream",
    size: req.file.size,
    createdAt: new Date().toISOString()
  };

  mediaFiles.set(id, record);

  res.status(201).json({
    success: true,
    fileId: id,
    fileName: record.originalName,
    mimeType: record.mimeType,
    sizeBytes: record.size
  });
});

app.get("/files", requireAuth, (_req, res) => {
  res.json({
    files: [...mediaFiles.values()].map(({ id, originalName, mimeType, size, createdAt }) =>
      ({ id, originalName, mimeType, size, createdAt }))
  });
});

app.post("/api/transcribe", requireAuth, async (req, res, next) => {
  try {
    res.json(await transcribeMedia(getFile(req.body.fileId)));
  } catch (e) { next(e); }
});

app.post("/api/analyze-video", requireAuth, async (req, res, next) => {
  try {
    const file = getFile(req.body.fileId);
    if (!isVideo(file)) throw new Error("Upload a video file.");
    res.json(await analyzeVideo(file.path));
  } catch (e) { next(e); }
});

app.post("/api/script", requireAuth, async (req, res, next) => {
  try {
    if (!req.body.topic) throw new Error("topic is required.");
    res.json({ script: await scriptGenerator(req.body) });
  } catch (e) { next(e); }
});

app.post("/api/editing-plan", requireAuth, async (req, res, next) => {
  try { res.json({ editingPlan: await editingPlan(req.body) }); }
  catch (e) { next(e); }
});

app.post("/api/motion-graphics", requireAuth, async (req, res, next) => {
  try { res.json({ html: await motionGraphics(req.body) }); }
  catch (e) { next(e); }
});

app.post("/api/thumbnail-brief", requireAuth, async (req, res, next) => {
  try {
    if (!req.body.topic) throw new Error("topic is required.");
    res.json({ thumbnailBrief: await thumbnailBrief(req.body) });
  } catch (e) { next(e); }
});

app.post("/api/adobe-assistant", requireAuth, async (req, res, next) => {
  try { res.json({ instructions: await adobeAssistant(req.body) }); }
  catch (e) { next(e); }
});

app.post("/api/feedback", requireAuth, (req, res) => {
  if (!req.body.feedback) return res.status(400).json({ error: "feedback is required." });
  res.json({ success: true, item: saveFeedback(req.body) });
});

// ---------------- MCP TOOLS ----------------

function createMcpServer() {
  const server = new McpServer({
    name: "Jasmeet AI Connect",
    version: "2.0.0"
  });

  server.registerTool("health_check", {
    description: "Check Jasmeet AI Connect server configuration."
  }, async () => ({
    content: [{ type: "text", text: JSON.stringify({
      status: "OK",
      groqConfigured: Boolean(groq),
      ffmpeg: Boolean(ffmpegPath)
    }) }]
  }));

  server.registerTool("generate_script", {
    description: "Generate a factual YouTube or short video script.",
    inputSchema: {
      topic: z.string(),
      platform: z.string().optional(),
      durationSeconds: z.number().optional(),
      language: z.string().optional(),
      tone: z.string().optional(),
      audience: z.string().optional(),
      context: z.string().optional()
    }
  }, async input => ({
    content: [{ type: "text", text: await scriptGenerator(input) }]
  }));

  server.registerTool("create_editing_plan", {
    description: "Create a practical video editing plan.",
    inputSchema: {
      platform: z.string().optional(),
      style: z.string().optional(),
      durationSeconds: z.number().optional(),
      transcript: z.string().optional(),
      visualAnalysis: z.string().optional(),
      instructions: z.string().optional()
    }
  }, async input => ({
    content: [{ type: "text", text: await editingPlan(input) }]
  }));

  server.registerTool("create_motion_graphics", {
    description: "Generate a self-contained HTML motion graphic template.",
    inputSchema: {
      brief: z.string().optional(),
      title: z.string().optional(),
      text: z.string().optional(),
      aspectRatio: z.string().optional(),
      style: z.string().optional()
    }
  }, async input => ({
    content: [{ type: "text", text: await motionGraphics(input) }]
  }));

  server.registerTool("create_thumbnail_brief", {
    description: "Create professional thumbnail concepts and prompts.",
    inputSchema: {
      topic: z.string(),
      mainIdea: z.string().optional(),
      brand: z.string().optional(),
      style: z.string().optional()
    }
  }, async input => ({
    content: [{ type: "text", text: await thumbnailBrief(input) }]
  }));

  server.registerTool("adobe_workflow_assistant", {
    description: "Create Premiere Pro editing workflow instructions.",
    inputSchema: {
      goal: z.string().optional(),
      transcript: z.string().optional(),
      editingPlan: z.string().optional(),
      footageNotes: z.string().optional(),
      version: z.string().optional()
    }
  }, async input => ({
    content: [{ type: "text", text: await adobeAssistant(input) }]
  }));

  return server;
}

// Stateless MCP request. Each POST creates a fresh server/transport.
app.post("/mcp", requireAuth, async (req, res, next) => {
  try {
    const server = createMcpServer();
    const transport = new StreamableHTTPServerTransport({
      sessionIdGenerator: undefined,
      enableJsonResponse: true
    });

    res.on("close", () => {
      transport.close().catch(() => {});
      server.close().catch(() => {});
    });

    await server.connect(transport);
    await transport.handleRequest(req, res, req.body);
  } catch (e) {
    next(e);
  }
});

// ---------------- ERROR HANDLER ----------------

app.use((err, req, res, next) => {
  console.error("Request error:", err?.stack || err);

  if (res.headersSent) return next(err);

  const status = err instanceof multer.MulterError ? 400 : 500;

  res.status(status).json({
    error: err.message || "Internal server error",
    hint: status === 500 ? "Check Render Logs and environment variables." : undefined
  });
});

// ---------------- START SERVER ----------------

app.listen(PORT, "0.0.0.0", () => {
  console.log(`Jasmeet AI Connect listening on port ${PORT}`);
});
