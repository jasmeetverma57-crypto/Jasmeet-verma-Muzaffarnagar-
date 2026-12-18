
/**
 * Jasmeet AI Connect
 * Express + Groq + Whisper + Vision + FFmpeg + MCP
 * Node.js 20+
 *
 * Video AI analyzes sampled frames.
 * Adobe assistant gives instructions, not direct Premiere control.
 * Uploads and feedback are temporary.
 */

import express from "express";
import cors from "cors";
import multer from "multer";
import fs from "node:fs/promises";
import { createReadStream } from "node:fs";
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

const TEXT_MODEL =
  process.env.GROQ_TEXT_MODEL || "openai/gpt-oss-120b";

const VISION_MODEL =
  process.env.GROQ_VISION_MODEL || "qwen/qwen3.8-27b";

const WHISPER_MODEL =
  process.env.GROQ_WHISPER_MODEL || "whisper-large-v3-turbo";

const UPLOAD_DIR = path.join(os.tmpdir(), "jasmeet-ai-connect");
const MAX_UPLOAD_MB = Math.min(
  Math.max(Number(process.env.MAX_UPLOAD_MB || 500), 25),
  2048
);
const MAX_AUDIO_MB = Math.min(
  Math.max(Number(process.env.GROQ_AUDIO_MAX_MB || 25), 5),
  100
);

const groq = GROQ_API_KEY ? new Groq({ apiKey: GROQ_API_KEY }) : null;
const mediaFiles = new Map();
const feedbackMemory = [];

await fs.mkdir(UPLOAD_DIR, { recursive: true });

app.disable("x-powered-by");
app.use(cors());
app.use(express.json({ limit: "10mb" }));

// ---------------- AUTH ----------------

function tokenMatches(a, b) {
  if (!a || !b) return false;
  const x = Buffer.from(String(a));
  const y = Buffer.from(String(b));
  return x.length === y.length && crypto.timingSafeEqual(x, y);
}

function requireAuth(req, res, next) {
  if (!AUTH_TOKEN) {
    return res.status(503).json({
      error: "MCP_AUTH_TOKEN Render Environment mein configure nahi hai."
    });
  }

  const bearer = (req.headers.authorization || "")
    .replace(/^Bearer\s+/i, "")
    .trim();

  const apiKey = req.headers["x-api-key"] || "";
  const queryKey = req.query.key || "";

  if (![bearer, apiKey, queryKey].some((key) => tokenMatches(key, AUTH_TOKEN))) {
    return res.status(401).json({ error: "Unauthorized" });
  }

  next();
}

function requireGroq() {
  if (!groq) throw new Error("GROQ_API_KEY configure nahi hai.");
}

function getFile(fileId) {
  const file = mediaFiles.get(fileId);
  if (!file) {
    throw new Error("File nahi mili. Pehle /upload se upload karo.");
  }
  return file;
}

// ---------------- UPLOAD ----------------

const storage = multer.diskStorage({
  destination: (_req, _file, cb) => cb(null, UPLOAD_DIR),
  filename: (_req, file, cb) => {
    const ext = path.extname(file.originalname || "")
      .slice(0, 12)
      .replace(/[^a-zA-Z0-9.]/g, "");

    cb(null, crypto.randomUUID() + ext);
  }
});

const upload = multer({
  storage,
  limits: {
    fileSize: MAX_UPLOAD_MB * 1024 * 1024,
    files: 1
  },
  fileFilter: (_req, file, cb) => {
    const ext = path.extname(file.originalname || "").toLowerCase();
    const allowed =
      /\.(mp4|mov|m4v|webm|mkv|avi|mp3|wav|m4a|aac|ogg|flac|mpeg|mpga|jpg|jpeg|png|webp)$/i.test(ext);

    if (
      file.mimetype.startsWith("video/") ||
      file.mimetype.startsWith("audio/") ||
      file.mimetype.startsWith("image/") ||
      allowed ||
      file.mimetype === "application/octet-stream"
    ) {
      return cb(null, true);
    }

    cb(new Error("Unsupported media file."));
  }
});

function isVideo(file) {
  return file.mimeType.startsWith("video/") ||
    /\.(mp4|mov|m4v|webm|mkv|avi)$/i.test(file.originalName);
}

function isAudio(file) {
  return file.mimeType.startsWith("audio/") ||
    /\.(mp3|wav|m4a|aac|ogg|flac|mpeg|mpga)$/i.test(file.originalName);
}

// ---------------- GROQ TEXT ----------------

async function generateText({ system, prompt, maxTokens = 3000, temperature = 0.35 }) {
  requireGroq();

  const result = await groq.chat.completions.create({
    model: TEXT_MODEL,
    messages: [
      {
        role: "system",
        content: system || "You are a professional video editing AI assistant."
      },
      { role: "user", content: prompt }
    ],
    temperature,
    max_completion_tokens: maxTokens
  });

  return result.choices?.[0]?.message?.content?.trim() || "Empty AI response.";
}

// ---------------- FFMPEG HELPERS ----------------

async function ffmpeg(args, timeout = 120000) {
  if (!ffmpegPath) throw new Error("FFmpeg binary unavailable.");

  return execFileAsync(ffmpegPath, args, {
    timeout,
    maxBuffer: 10 * 1024 * 1024
  });
}

async function getDuration(filePath) {
  try {
    await ffmpeg(["-hide_banner", "-i", filePath], 30000);
  } catch (error) {
    const text = String(error.stderr || error.message || "");
    const match = text.match(/Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)/);

    if (match) {
      return Number(match[1]) * 3600 +
        Number(match[2]) * 60 +
        Number(match[3]);
    }
  }

  throw new Error("Video duration detect nahi hui.");
}

async function extractAudio(videoPath, outputPath) {
  await ffmpeg([
    "-hide_banner",
    "-loglevel", "error",
    "-i", videoPath,
    "-vn",
    "-ac", "1",
    "-ar", "16000",
    "-b:a", "64k",
    "-y",
    outputPath
  ]);
}

async function extractFrames(videoPath) {
  const duration = await getDuration(videoPath);
  const times = [
    0,
    duration / 2,
    Math.max(0, duration - 0.5)
  ];

  const dir = path.join(UPLOAD_DIR, "frames-" + crypto.randomUUID());
  await fs.mkdir(dir, { recursive: true });

  try {
    const frames = [];

    for (let i = 0; i < times.length; i++) {
      const output = path.join(dir, `frame-${i}.jpg`);

      await ffmpeg([
        "-hide_banner",
        "-loglevel", "error",
        "-ss", String(times[i]),
        "-i", videoPath,
        "-frames:v", "1",
        "-vf", "scale=768:-2",
        "-q:v", "5",
        "-y",
        output
      ]);

      const buffer = await fs.readFile(output);

      frames.push({
        timestamp: Number(times[i].toFixed(2)),
        base64: buffer.toString("base64")
      });
    }

    return { duration, frames };
  } finally {
    await fs.rm(dir, { recursive: true, force: true });
  }
}

// ---------------- WHISPER ----------------

async function transcribeAudio(filePath, language = "") {
  requireGroq();

  const stat = await fs.stat(filePath);

  if (stat.size > MAX_AUDIO_MB * 1024 * 1024) {
    throw new Error(`Whisper file limit ${MAX_AUDIO_MB} MB se bada hai.`);
  }

  const request = {
    file: createReadStream(filePath),
    model: WHISPER_MODEL,
    response_format: "verbose_json",
    temperature: 0
  };

  if (language && /^[a-z]{2}$/i.test(language)) {
    request.language = language.toLowerCase();
  }

  const result = await groq.audio.transcriptions.create(request);

  return {
    text: result.text || "",
    language: result.language || language || "detected",
    duration: result.duration || null,
    segments: result.segments || []
  };
}

async function transcribeMedia(file, language = "") {
  if (isAudio(file)) {
    return transcribeAudio(file.path, language);
  }

  if (!isVideo(file)) {
    throw new Error("Transcription ke liye audio ya video file chahiye.");
  }

  const audioPath = path.join(UPLOAD_DIR, crypto.randomUUID() + ".mp3");

  try {
    await extractAudio(file.path, audioPath);
    return await transcribeAudio(audioPath, language);
  } finally {
    await fs.rm(audioPath, { force: true });
  }
}

// ---------------- VISION ----------------

async function analyzeVideo(filePath) {
  requireGroq();

  const extracted = await extractFrames(filePath);

  const content = [
    {
      type: "text",
      text: `Professional video scene analysis.
Video duration: ${extracted.duration} seconds.
Analyze only these sampled frames.
Report visible objects, people, setting, lighting, framing,
readable on-screen text, continuity observations, B-roll ideas,
and practical editing opportunities.
Do not invent unseen actions or dialogue.
Mention that this is sample-frame analysis, not continuous video understanding.`
    },
    ...extracted.frames.map((frame) => ({
      type: "image_url",
      image_url: {
        url: `data:image/jpeg;base64,${frame.base64}`
      }
    }))
  ];

  const result = await groq.chat.completions.create({
    model: VISION_MODEL,
    messages: [{ role: "user", content }],
    temperature: 0.2,
    max_completion_tokens: 1800
  });

  return {
    model: VISION_MODEL,
    durationSeconds: extracted.duration,
    framesAnalyzed: extracted.frames.map((f) => f.timestamp),
    analysis: result.choices?.[0]?.message?.content || ""
  };
}

// ---------------- AI FEATURES ----------------

async function createScript(input) {
  return generateText({
    system: "You are a professional YouTube Shorts script writer. Never invent statistics.",
    prompt: `Create a professional ${input.platform || "YouTube Shorts"} script.

Topic: ${input.topic}
Duration: ${input.durationSeconds || 45} seconds
Language: ${input.language || "Roman Hinglish"}
Tone: ${input.tone || "high-retention and factual"}
Audience: ${input.audience || "general"}
Context: ${input.context || "none"}

Return 3 hooks, time-coded script, scene visuals, captions,
music mood, CTA, titles, description, hashtags.
Mark facts needing verification.`,
    temperature: 0.65,
    maxTokens: 3500
  });
}

async function createEditingPlan(input) {
  return generateText({
    system: "You are a professional short-form video editor. Give actionable editing steps.",
    prompt: `Create an editing plan.

Platform: ${input.platform || "YouTube Shorts"}
Style: ${input.style || "professional fast-paced"}
Duration: ${input.durationSeconds || "unknown"}
Transcript: ${input.transcript || "none"}
Vision analysis: ${input.visualAnalysis || "none"}
Instructions: ${input.instructions || "none"}

Return time ranges, cuts, visual layers, captions, sound cues,
transitions and reasons. Include hook, dead-air removal, zoom,
B-roll, audio cleanup, pacing, subtitle safe zones and export settings.
This is a plan only; do not claim edits were applied.`,
    maxTokens: 4000
  });
}

async function createMotionGraphics(input) {
  let html = await generateText({
    system: "Generate safe self-contained HTML/CSS/SVG motion graphics. No remote scripts or URLs.",
    prompt: `Return ONLY one HTML file for a video motion graphic.
Brief: ${input.brief || input.title || "Modern title card"}
Aspect ratio: ${input.aspectRatio || "9:16"}
Style: ${input.style || "premium dark with light gold accents"}
Text: ${input.text || input.title || ""}
Embedded CSS and inline SVG only. No external libraries, images,
fonts, network requests or audio. Include subtle CSS animation.
Keep text inside safe margins.`,
    maxTokens: 3500
  });

  return html.replace(/^```html?\s*/i, "").replace(/\s*```$/i, "").trim();
}

async function createThumbnailBrief(input) {
  return generateText({
    system: "You are a professional mobile-first YouTube thumbnail art director.",
    prompt: `Create 3 thumbnail concepts.
Topic: ${input.topic}
Main idea: ${input.mainIdea || "derive from topic"}
Brand: ${input.brand || "creator"}
Style: ${input.style || "high contrast, clean"}

Each concept: focal subject, composition, short text,
colors, background, contrast, mobile readability,
and precise image-generation prompt.
Do not add irrelevant text.`,
    maxTokens: 2500
  });
}

async function adobeAssistant(input) {
  return generateText({
    system: "You are an accurate Adobe Premiere Pro workflow assistant.",
    prompt: `Give ordered Premiere Pro editing instructions.
Goal: ${input.goal || "Professional short video"}
Transcript: ${input.transcript || "none"}
Editing plan: ${input.editingPlan || "none"}
Footage notes: ${input.footageNotes || "none"}
Version: ${input.version || "unspecified"}

Include sequence setup, cutting, captions, audio, color, B-roll,
shortcuts, export and quality checks.
Do not claim Premiere was opened, edited or exported.`,
    maxTokens: 3000
  });
}

// ---------------- HTTP ROUTES ----------------

app.get("/", (_req, res) => {
  res.json({
    name: "Jasmeet AI Connect",
    status: "running",
    endpoints: [
      "/health", "/upload", "/files",
      "/api/transcribe", "/api/analyze-video",
      "/api/script", "/api/editing-plan",
      "/api/motion-graphics", "/api/thumbnail-brief",
      "/api/adobe-assistant", "/api/feedback", "/mcp"
    ]
  });
});

app.get("/health", (_req, res) => {
  res.json({
    status: "OK",
    server: "Jasmeet AI Connect",
    groqConfigured: Boolean(groq),
    authConfigured: Boolean(AUTH_TOKEN),
    ffmpegConfigured: Boolean(ffmpegPath),
    mcp: true,
    textModel: TEXT_MODEL,
    visionModel: VISION_MODEL,
    whisperModel: WHISPER_MODEL,
    uploadLimitMB: MAX_UPLOAD_MB,
    whisperLimitMB: MAX_AUDIO_MB,
    note: "Health checks configuration, not actual API calls."
  });
});

app.post("/upload", requireAuth, upload.single("file"), (req, res) => {
  if (!req.file) {
    return res.status(400).json({ error: "Multipart field name 'file' se file bhejo." });
  }

  const record = {
    id: crypto.randomUUID(),
    path: req.file.path,
    originalName: path.basename(req.file.originalname || "upload"),
    mimeType: req.file.mimetype || "application/octet-stream",
    size: req.file.size,
    createdAt: new Date().toISOString()
  };

  mediaFiles.set(record.id, record);

  res.status(201).json({
    success: true,
    fileId: record.id,
    fileName: record.originalName,
    mimeType: record.mimeType,
    sizeBytes: record.size
  });
});

app.get("/files", requireAuth, (_req, res) => {
  res.json({
    files: [...mediaFiles.values()].map(({ id, originalName, mimeType, size, createdAt }) => ({
      id, originalName, mimeType, size, createdAt
    }))
  });
});

app.post("/api/transcribe", requireAuth, async (req, res) => {
  try {
    const file = getFile(req.body.fileId);
    res.json(await transcribeMedia(file, req.body.language || ""));
  } catch (error) {
    res.status(400).json({ error: error.message });
  }
});

app.post("/api/analyze-video", requireAuth, async (req, res) => {
  try {
    const file = getFile(req.body.fileId);
    if (!isVideo(file)) throw new Error("Video file required.");
    res.json(await analyzeVideo(file.path));
  } catch (error) {
    res.status(400).json({ error: error.message });
  }
});

app.post("/api/script", requireAuth, async (req, res) => {
  try {
    res.json({ result: await createScript(req.body) });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

app.post("/api/editing-plan", requireAuth, async (req, res) => {
  try {
    res.json({ result: await createEditingPlan(req.body) });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

app.post("/api/motion-graphics", requireAuth, async (req, res) => {
  try {
    res.json({ html: await createMotionGraphics(req.body) });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

app.post("/api/thumbnail-brief", requireAuth, async (req, res) => {
  try {
    res.json({ result: await createThumbnailBrief(req.body) });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

app.post("/api/adobe-assistant", requireAuth, async (req, res) => {
  try {
    res.json({ result: await adobeAssistant(req.body) });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

app.post("/api/feedback", requireAuth, (req, res) => {
  const feedback = String(req.body.feedback || "").trim();

  if (!feedback) {
    return res.status(400).json({ error: "feedback required" });
  }

  const entry = {
    id: crypto.randomUUID(),
    feedback: feedback.slice(0, 5000),
    rating: String(req.body.rating || "").slice(0, 100),
    createdAt: new Date().toISOString()
  };

  feedbackMemory.push(entry);

  while (feedbackMemory.length > 100) feedbackMemory.shift();

  res.json({
    success: true,
    entry,
    message: "Feedback temporary in-memory storage mein save hua."
  });
});

// ---------------- MCP SERVER ----------------

function createMcpServer() {
  const server = new McpServer({
    name: "Jasmeet AI Connect",
    version: "2.0.0"
  });

  server.registerTool(
    "generate_video_script",
    {
      description: "Generate a professional YouTube video script.",
      inputSchema: {
        topic: z.string(),
        platform: z.string().optional(),
        durationSeconds: z.number().optional(),
        language: z.string().optional(),
        tone: z.string().optional(),
        audience: z.string().optional(),
        context: z.string().optional()
      }
    },
    async (args) => ({
      content: [{ type: "text", text: await createScript(args) }]
    })
  );

  server.registerTool(
    "create_editing_plan",
    {
      description: "Create an actionable short video editing plan.",
      inputSchema: {
        platform: z.string().optional(),
        style: z.string().optional(),
        durationSeconds: z.number().optional(),
        transcript: z.string().optional(),
        visualAnalysis: z.string().optional(),
        instructions: z.string().optional()
      }
    },
    async (args) => ({
      content: [{ type: "text", text: await createEditingPlan(args) }]
    })
  );

  server.registerTool(
    "create_thumbnail_brief",
    {
      description: "Generate professional YouTube thumbnail concepts.",
      inputSchema: {
        topic: z.string(),
        mainIdea: z.string().optional(),
        brand: z.string().optional(),
        style: z.string().optional()
      }
    },
    async (args) => ({
      content: [{ type: "text", text: await createThumbnailBrief(args) }]
    })
  );

  server.registerTool(
    "adobe_premiere_assistant",
    {
      description: "Provide Adobe Premiere Pro editing instructions.",
      inputSchema: {
        goal: z.string().optional(),
        transcript: z.string().optional(),
        editingPlan: z.string().optional(),
        footageNotes: z.string().optional(),
        version: z.string().optional()
      }
    },
    async (args) => ({
      content: [{ type: "text", text: await adobeAssistant(args) }]
    })
  );

  server.registerTool(
    "analyze_uploaded_video",
    {
      description: "Analyze sampled frames of a previously uploaded video.",
      inputSchema: { fileId: z.string() }
    },
    async ({ fileId }) => {
      const file = getFile(fileId);
      if (!isVideo(file)) throw new Error("Video required.");
      const result = await analyzeVideo(file.path);
      return {
        content: [{ type: "text", text: JSON.stringify(result, null, 2) }]
      };
    }
  );

  server.registerTool(
    "transcribe_uploaded_media",
    {
      description: "Transcribe audio or video uploaded to this server.",
      inputSchema: {
        fileId: z.string(),
        language: z.string().optional()
      }
    },
    async ({ fileId, language }) => {
      const result = await transcribeMedia(getFile(fileId), language || "");
      return {
        content: [{ type: "text", text: JSON.stringify(result, null, 2) }]
      };
    }
  );

  return server;
}

app.post("/mcp", requireAuth, async (req, res) => {
  const server = createMcpServer();

  const transport = new StreamableHTTPServerTransport({
    sessionIdGenerator: undefined
  });

  try {
    await server.connect(transport);
    await transport.handleRequest(req, res, req.body);
  } catch (error) {
    console.error("MCP error:", error);

    if (!res.headersSent) {
      res.status(500).json({ error: "MCP request failed.