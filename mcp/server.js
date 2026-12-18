
/**
 * JASMEET AI CONNECT V3
 * Express + Groq + Whisper + Vision + FFmpeg + MCP
 * Node.js 22 | ES Modules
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

// ================= CONFIG =================

const PORT = Number(process.env.PORT || 3000);
const AUTH_TOKEN = process.env.MCP_AUTH_TOKEN || "";
const GROQ_API_KEY = process.env.GROQ_API_KEY || "";

const TEXT_MODEL =
  process.env.GROQ_TEXT_MODEL || "openai/gpt-oss-120b";

const VISION_MODEL =
  process.env.GROQ_VISION_MODEL ||
  "meta-llama/llama-4-scout-17b-16e-instruct";

const WHISPER_MODEL =
  process.env.GROQ_WHISPER_MODEL ||
  "whisper-large-v3-turbo";

const MAX_UPLOAD_MB = Math.min(
  Math.max(Number(process.env.MAX_UPLOAD_MB || 200), 10),
  500
);

const MAX_AUDIO_MB = Math.min(
  Math.max(Number(process.env.GROQ_AUDIO_MAX_MB || 25), 5),
  100
);

const UPLOAD_DIR = path.join(
  os.tmpdir(),
  "jasmeet-ai-connect"
);

const groq = GROQ_API_KEY
  ? new Groq({ apiKey: GROQ_API_KEY })
  : null;

const files = new Map();
const feedbackMemory = [];

await fs.mkdir(UPLOAD_DIR, { recursive: true });

app.disable("x-powered-by");
app.use(cors());
app.use(express.json({ limit: "10mb" }));

// ================= AUTH =================

function safeEqual(a, b) {
  if (!a || !b) return false;

  const x = Buffer.from(String(a));
  const y = Buffer.from(String(b));

  return x.length === y.length &&
    crypto.timingSafeEqual(x, y);
}

function auth(req, res, next) {
  if (!AUTH_TOKEN) {
    return res.status(503).json({
      error: "MCP_AUTH_TOKEN Render Environment mein set karo."
    });
  }

  const bearer = (req.headers.authorization || "")
    .replace(/^Bearer\s+/i, "")
    .trim();

  const apiKey = req.headers["x-api-key"] || "";
  const queryKey = req.query.key || "";

  if (![bearer, apiKey, queryKey].some(
    (v) => safeEqual(v, AUTH_TOKEN)
  )) {
    return res.status(401).json({
      error: "Unauthorized. Valid Bearer token required."
    });
  }

  next();
}

function requireGroq() {
  if (!groq) {
    throw new Error("GROQ_API_KEY missing in Render Environment.");
  }
}

function getFile(id) {
  const file = files.get(id);

  if (!file) {
    throw new Error(
      "File not found. Upload again; Render temporary files can disappear after restart."
    );
  }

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

// ================= UPLOAD =================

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

    cb(new Error("Unsupported media type."));
  }
});

// ================= GROQ TEXT =================

async function generateText({
  system,
  prompt,
  maxTokens = 3000,
  temperature = 0.35
}) {
  requireGroq();

  const result = await groq.chat.completions.create({
    model: TEXT_MODEL,

    messages: [
      {
        role: "system",
        content: system ||
          "You are a professional video production AI assistant."
      },
      {
        role: "user",
        content: prompt
      }
    ],

    temperature,
    max_completion_tokens: maxTokens
  });

  return result.choices?.[0]?.message?.content?.trim() ||
    "AI returned an empty response.";
}

// ================= FFMPEG =================

async function runFFmpeg(args, timeout = 120000) {
  if (!ffmpegPath) {
    throw new Error("FFmpeg binary is not available.");
  }

  return execFileAsync(ffmpegPath, args, {
    timeout,
    maxBuffer: 10 * 1024 * 1024
  });
}

async function getDuration(filePath) {
  try {
    await runFFmpeg([
      "-hide_banner",
      "-i",
      filePath
    ], 30000);
  } catch (error) {
    const output = String(error.stderr || error.message || "");

    const match = output.match(
      /Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)/
    );

    if (match) {
      return Number(match[1]) * 3600 +
        Number(match[2]) * 60 +
        Number(match[3]);
    }
  }

  throw new Error("FFmpeg could not detect media duration.");
}

async function extractAudio(input, output) {
  await runFFmpeg([
    "-hide_banner",
    "-loglevel", "error",
    "-i", input,
    "-vn",
    "-ac", "1",
    "-ar", "16000",
    "-b:a", "64k",
    "-y",
    output
  ]);
}

async function extractFrames(videoPath) {
  const duration = await getDuration(videoPath);

  const times = [
    0,
    duration / 2,
    Math.max(0, duration - 0.5)
  ];

  const dir = path.join(
    UPLOAD_DIR,
    "frames-" + crypto.randomUUID()
  );

  await fs.mkdir(dir, { recursive: true });

  try {
    const frames = [];

    for (let i = 0; i < times.length; i++) {
      const output = path.join(dir, `frame-${i}.jpg`);

      await runFFmpeg([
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

// ================= WHISPER =================

async function transcribeAudio(filePath, language = "") {
  requireGroq();

  const stat = await fs.stat(filePath);

  if (stat.size > MAX_AUDIO_MB * 1024 * 1024) {
    throw new Error(
      `Audio ${MAX_AUDIO_MB} MB limit se bada hai. Compress ya split karo.`
    );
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

  const result =
    await groq.audio.transcriptions.create(request);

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
    throw new Error("Audio or video file required.");
  }

  const audioPath = path.join(
    UPLOAD_DIR,
    crypto.randomUUID() + ".mp3"
  );

  try {
    await extractAudio(file.path, audioPath);
    return await transcribeAudio(audioPath, language);
  } finally {
    await fs.rm(audioPath, { force: true });
  }
}

// ================= VISION =================

async function analyzeVideo(filePath) {
  requireGroq();

  const extracted = await extractFrames(filePath);

  const content = [
    {
      type: "text",

      text: `Professional video scene analysis.

Duration: ${extracted.duration} seconds.
Analyze only the supplied sampled frames.

Report:
- Visible objects and people
- Background and environment
- Readable text
- Lighting and framing
- Visual quality
- Continuity observations
- B-roll suggestions
- Editing opportunities

Do not invent unseen events or dialogue.
Clearly state this is sampled-frame analysis, not continuous video understanding.`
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

    messages: [{
      role: "user",
      content
    }],

    temperature: 0.2,
    max_completion_tokens: 1800
  });

  return {
    model: VISION_MODEL,
    durationSeconds: extracted.duration,
    framesAnalyzed: extracted.frames.map((f) => f.timestamp),

    analysis:
      result.choices?.[0]?.message?.content || ""
  };
}

// ================= AI SCRIPT =================

async function createScript(input) {
  return generateText({
    system:
      "You are a professional YouTube Shorts writer. Never invent factual statistics.",

    prompt: `Create a professional ${input.platform || "YouTube Shorts"} script.

Topic: ${input.topic}
Duration: ${input.durationSeconds || 45} seconds
Language: ${input.language || "Roman Hinglish"}
Tone: ${input.tone || "high-retention, engaging, factual"}
Audience: ${input.audience || "general"}
Context: ${input.context || "none"}

Return:
3 hooks, time-coded script, scene visuals, captions,
music mood, CTA, title, description, hashtags.

Mark facts requiring verification.`,

    temperature: 0.65,
    maxTokens: 3500
  });
}

// ================= EDITING PLAN =================

async function createEditingPlan(input) {
  return generateText({
    system:
      "You are a professional short-form video editor. Give practical editing instructions.",

    prompt: `Create a detailed editing plan.

Platform: ${input.platform || "YouTube Shorts"}
Style: ${input.style || "professional and fast paced"}
Duration: ${input.durationSeconds || "unknown"}
Transcript: ${input.transcript || "none"}
Vision analysis: ${input.visualAnalysis || "none"}
Instructions: ${input.instructions || "none"}

Return:
Time ranges, cuts, visual layers, captions, SFX,
music, transitions, hook, dead-air removal,
zoom, B-roll, audio cleanup, pacing, subtitle safe zones,
export settings and final quality checklist.

This is an editing plan only. Never claim an edit was applied.`,

    maxTokens: 4000
  });
}

// ================= MOTION GRAPHICS =================

async function createMotionGraphics(input) {
  let html = await generateText({
    system:
      "Generate safe self-contained HTML CSS SVG motion graphics. No remote scripts or external URLs.",

    prompt: `Return ONLY a complete HTML file.

Brief: ${input.brief || input.title || "Modern title card"}
Aspect ratio: ${input.aspectRatio || "9:16"}
Style: ${input.style || "premium dark with light gold accents"}
Text: ${input.text || input.title || ""}

Use embedded CSS and inline SVG only.
No external libraries, images, fonts, network requests or audio.
Include subtle CSS keyframe animation.
Keep text inside safe margins.`,

    maxTokens: 3500,
    temperature: 0.4
  });

  return html
    .replace(/^```html?\s*/i, "")
    .replace(/\s*```$/i, "")
    .trim();
}

// ================= THUMBNAIL =================

async function createThumbnailBrief(input) {
  return generateText({
    system:
      "You are a professional YouTube thumbnail art director.",

    prompt: `Create three thumbnail concepts.

Topic: ${input.topic}
Main idea: ${input.mainIdea || "derive from topic"}
Brand: ${input.brand || "creator brand"}
Style: ${input.style || "high contrast professional"}

Each concept:
Focal subject, composition, short text,
color direction, background, contrast,
mobile readability, image generation prompt.

Do not add irrelevant text.`,

    maxTokens: 2500
  });
}

// ================= ADOBE ASSISTANT =================

async function adobeAssistant(input) {
  return generateText({
    system:
      "You are a professional Adobe Premiere Pro workflow assistant.",

    prompt: `Prepare Premiere Pro editing instructions.

Goal: ${input.goal || "Professional short video"}
Transcript: ${input.transcript || "none"}
Editing plan: ${input.editingPlan || "none"}
Footage notes: ${input.footageNotes || "none"}
Version: ${input.version || "unspecified"}

Return ordered workflow:
Sequence setup, cutting, captions, audio,
color, B-roll, reliable keyboard shortcuts,
export preset and quality checks.

Do not claim Premiere was opened, edited or exported.`,

    maxTokens: 3000
  });
}

// ================= HTTP ROUTES =================

app.get("/", (_req, res) => {
  res.json({
    name: "Jasmeet AI Connect",
    status: "running",

    endpoints: [
      "/health",
      "POST /upload",
      "GET /files",
      "POST /api/transcribe",
      "POST /api/analyze-video",
      "POST /api/script",
      "POST /api/editing-plan",
      "POST /api/motion-graphics",
      "POST /api/thumbnail-brief",
      "POST /api/adobe-assistant",
      "POST /api/feedback",
      "/mcp"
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
    note: "Health check verifies configuration only."
  });
});

app.post("/upload", auth, upload.single("file"), (req, res) => {
  if (!req.file) {
    return res.status(400).json({
      error: "Multipart field name 'file' se upload karo."
    });
  }

  const record = {
    id: crypto.randomUUID(),
    path: req.file.path,
    originalName: path.basename(req.file.originalname || "upload"),
    mimeType: req.file.mimetype || "application/octet-stream",
    size: req.file.size,
    createdAt: new Date().toISOString()
  };

  files.set(record.id, record);

  res.status(201).json({
    success: true,
    fileId: record.id,
    fileName: record.originalName,
    mimeType: record.mimeType,
    sizeBytes: record.size
  });
});

app.get("/files", auth, (_req, res) => {
  res.json({
    files: [...files.values()].map(
      ({ id, originalName, mimeType, size, createdAt }) => ({
        id, originalName, mimeType, size, createdAt
      })
    )
  });
});

app.post("/api/transcribe", auth, async (req, res) => {
  try {
    res.json(await transcribeMedia(
      getFile(req.body.fileId),
      req.body.language || ""
    ));
  } catch (error) {
    res.status(400).json({ error: error.message });
  }
});

app.post("/api/analyze-video", auth, async (req, res) => {
  try {
    const file = getFile(req.body.fileId);

    if (!isVideo(file)) {
      throw new Error("Video file required.");
    }

    res.json(await analyzeVideo(file.path));
  } catch (error) {
    res.status(400).json({ error: error.message });
  }
});

app.post("/api/script", auth, async (req, res) => {
  try {
    res.json({ result: await createScript(req.body) });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

app.post("/api/editing-plan", auth, async (req, res) => {
  try {
    res.json({ result: await createEditingPlan(req.body) });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

app.post("/api/motion-graphics", auth, async (req, res) => {
  try {
    res.json({ html: await createMotionGraphics(req.body) });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

app.post("/api/thumbnail-brief", auth, async (req, res) => {
  try {
    res.json({ result: await createThumbnailBrief(req.body) });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

app.post("/api/adobe-assistant", auth, async (req, res) => {
  try {
    res.json({ result: await adobeAssistant(req.body) });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

app.post("/api/feedback", auth, (req, res) => {
  const feedback = String(req.body.feedback || "").trim();

  if (!feedback) {
    return res.status(400).json({ error: "Feedback required." });
  }

  const entry = {
    id: crypto.randomUUID(),
    feedback: feedback.slice(0, 5000),
    rating: String(req.body.rating || "").slice(0, 100),
    createdAt: new Date().toISOString()
  };

  feedbackMemory.push(entry);

  while (feedbackMemory.length > 100) {
    feedbackMemory.shift();
  }

  res.json({
    success: true,
    entry,
    message: "Feedback temporary memory mein stored hai."
  });
});

// ================= MCP SERVER =================

function createMcpServer() {
  const server = new McpServer({
    name: "Jasmeet AI Connect",
    version: "3.0.0"
  });

  server.registerTool(
    "generate_video_script",
    {
      description: "Generate a professional video script.",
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
      content: [{
        type: "text",
        text: await createScript(args)
      }]
    })
  );

  server.registerTool(
    "create_editing_plan",
    {
      description: "Create a professional video editing plan.",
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
      content: [{
        type: "text",
        text: await createEditingPlan(args)
      }]
    })
  );

  server.registerTool(
    "create_thumbnail_brief",
    {
      description: "Generate YouTube thumbnail concepts.",
      inputSchema: {
        topic: z.string(),
        mainIdea: z.string().optional(),
        brand: z.string().optional(),
        style: z.string().optional()
      }
    },
    async (args) => ({
      content: [{
        type: "text",
        text: await createThumbnailBrief(args)
      }]
    })
  );

  server.registerTool(
    "create_motion_graphics",
    {
      description: "Generate a self-contained HTML motion graphic.",
      inputSchema: {
        brief: z.string().optional(),
        title: z.string().optional(),
        text: z.string().optional(),
        aspectRatio: z.string().optional(),
        style: z.string().optional()
      }
    },
    async (args) => ({
      content: [{
        type: "text",
        text: await createMotionGraphics(args)
      }]
    })
  );

  server.registerTool(
    "adobe_premiere_assistant",
    {
      description: "Provide Premiere Pro editing instructions.",
      inputSchema: {
        goal: z.string().optional(),
        transcript: z.string().optional(),
        editingPlan: z.string().optional(),
        footageNotes: z.string().optional(),
        version: z.string().optional()
      }
    },
    async (args) => ({
      content: [{
        type: "text",
        text: await adobeAssistant(args)
      }]
    })
  );

  server.registerTool(
    "analyze_uploaded_video",
    {
      description: "Analyze sampled frames of an uploaded video.",
      inputSchema: