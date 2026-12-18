
/**
 * Jasmeet AI Connect
 * Express + Groq + Whisper + Vision + FFmpeg + MCP
 * Node.js 20+ | ES Modules
 *
 * Note:
 * - AI video analysis sampled frames par hota hai.
 * - Adobe assistant instructions deta hai, Premiere timeline directly control nahi karta.
 * - Uploads aur feedback temporary storage mein hain.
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

// ---------------- CONFIG ----------------

const PORT = Number(process.env.PORT || 3000);
const MCP_AUTH_TOKEN = process.env.MCP_AUTH_TOKEN || "";
const GROQ_API_KEY = process.env.GROQ_API_KEY || "";

const TEXT_MODEL =
  process.env.GROQ_TEXT_MODEL || "openai/gpt-oss-120b";

const VISION_MODEL =
  process.env.GROQ_VISION_MODEL || "qwen/qwen3.8-27b";

const WHISPER_MODEL =
  process.env.GROQ_WHISPER_MODEL || "whisper-large-v3-turbo";

const UPLOAD_DIR = path.join(
  os.tmpdir(),
  "jasmeet-ai-connect"
);

const MAX_UPLOAD_MB = Math.max(
  25,
  Math.min(Number(process.env.MAX_UPLOAD_MB || 500), 2048)
);

const MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024;

const GROQ_AUDIO_MAX_MB = Math.max(
  5,
  Math.min(Number(process.env.GROQ_AUDIO_MAX_MB || 25), 100)
);

const GROQ_AUDIO_MAX_BYTES =
  GROQ_AUDIO_MAX_MB * 1024 * 1024;

const MAX_FEEDBACK_ITEMS = 100;

const groq = GROQ_API_KEY
  ? new Groq({ apiKey: GROQ_API_KEY })
  : null;

const mediaFiles = new Map();
const editingMemory = [];

await fs.mkdir(UPLOAD_DIR, { recursive: true });

const allowedOrigins = (process.env.CORS_ORIGIN || "*")
  .split(",")
  .map((value) => value.trim())
  .filter(Boolean);

app.use(cors({
  origin:
    allowedOrigins.length === 1 && allowedOrigins[0] === "*"
      ? "*"
      : allowedOrigins,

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
app.disable("x-powered-by");

// ---------------- AUTH ----------------

function safeTokenEquals(candidate, expected) {
  if (!candidate || !expected) return false;

  const a = Buffer.from(String(candidate));
  const b = Buffer.from(String(expected));

  return (
    a.length === b.length &&
    crypto.timingSafeEqual(a, b)
  );
}

function requireAuth(req, res, next) {
  if (!MCP_AUTH_TOKEN) {
    return res.status(503).json({
      error:
        "Server authentication is not configured. Add MCP_AUTH_TOKEN in Render Environment."
    });
  }

  const authHeader = req.headers.authorization || "";

  const bearer = authHeader.startsWith("Bearer ")
    ? authHeader.slice(7).trim()
    : "";

  const apiKey = req.headers["x-api-key"] || "";

  const queryKey =
    typeof req.query.key === "string"
      ? req.query.key
      : "";

  const valid = [
    bearer,
    apiKey,
    queryKey
  ].some((candidate) =>
    safeTokenEquals(candidate, MCP_AUTH_TOKEN)
  );

  if (!valid) {
    return res.status(401).json({
      error: "Unauthorized. Send the configured Bearer token."
    });
  }

  next();
}

function requireGroq() {
  if (!groq) {
    throw new Error(
      "GROQ_API_KEY is missing. Add it in Render Environment."
    );
  }
}

// ---------------- FILE UPLOAD ----------------

const storage = multer.diskStorage({
  destination: (_req, _file, callback) =>
    callback(null, UPLOAD_DIR),

  filename: (_req, file, callback) => {
    const extension = path.extname(
      file.originalname || ""
    )
      .slice(0, 12)
      .replace(/[^.a-zA-Z0-9]/g, "");

    callback(
      null,
      `${crypto.randomUUID()}${extension}`
    );
  }
});

const upload = multer({
  storage,

  limits: {
    fileSize: MAX_UPLOAD_BYTES,
    files: 1
  },

  fileFilter: (_req, file, callback) => {
    const mime = file.mimetype || "";

    const extension = path.extname(
      file.originalname || ""
    ).toLowerCase();

    const supportedExtension =
      /\.(mp4|mov|m4v|webm|mkv|avi|mp3|wav|m4a|aac|ogg|flac|mpeg|mpga|jpg|jpeg|png|webp)$/i
        .test(extension);

    if (
      mime.startsWith("video/") ||
      mime.startsWith("audio/") ||
      mime.startsWith("image/") ||
      mime === "application/octet-stream" ||
      supportedExtension
    ) {
      return callback(null, true);
    }

    callback(
      new Error(
        "Unsupported file type. Upload a video, audio or image file."
      )
    );
  }
});

function getMediaFile(fileId) {
  if (!fileId || typeof fileId !== "string") {
    throw new Error("A valid fileId is required.");
  }

  const item = mediaFiles.get(fileId);

  if (!item) {
    throw new Error(
      "File not found. Upload the file again; temporary uploads may disappear after a Render restart."
    );
  }

  return item;
}

function isVideoFile(file) {
  return (
    (file.mimeType || "").startsWith("video/") ||
    /\.(mp4|mov|m4v|webm|mkv|avi)$/i.test(
      file.originalName || ""
    )
  );
}

function isAudioOrVideoFile(file) {
  return (
    (file.mimeType || "").startsWith("audio/") ||
    isVideoFile(file) ||
    /\.(mp3|wav|m4a|aac|ogg|flac|mpeg|mpga)$/i.test(
      file.originalName || ""
    )
  );
}

// ---------------- GROQ AI ----------------

async function generateText({
  system,
  prompt,
  temperature = 0.35,
  maxTokens = 3000
}) {
  requireGroq();

  const completion =
    await groq.chat.completions.create({
      model: TEXT_MODEL,

      messages: [
        {
          role: "system",
          content:
            system ||
            "You are a professional video production and editing assistant. Be accurate and practical."
        },
        {
          role: "user",
          content: prompt
        }
      ],

      temperature,
      max_completion_tokens: maxTokens
    });

  return (
    completion.choices?.[0]?.message?.content?.trim() ||
    "The model returned an empty response."
  );
}

// ---------------- WHISPER AUDIO ----------------

async function transcribeAudio(filePath, language = "") {
  requireGroq();

  const stats = await fs.stat(filePath);

  if (stats.size > GROQ_AUDIO_MAX_BYTES) {
    throw new Error(
      `Audio/video file configured Groq Whisper limit (${GROQ_AUDIO_MAX_MB} MB) se bada hai. File ko compress ya chhote parts mein split karo.`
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
    duration: result.duration ?? null,
    segments: Array.isArray(result.segments)
      ? result.segments
      : []
  };
}

// ---------------- FFMPEG ----------------

async function getVideoDurationSeconds(filePath) {
  if (!ffmpegPath) {
    throw new Error(
      "FFmpeg binary unavailable. Check that ffmpeg-static installed correctly on Render."
    );
  }

  try {
    await execFileAsync(
      ffmpegPath,
      ["-hide_banner", "-i", filePath],
      {
        timeout: 30000,
        maxBuffer: 5 * 1024 * 1024
      }
    );
  } catch (error) {
    const diagnostic = String(
      error.stderr || error.message || ""
    );

    const match = diagnostic.match(
      /Duration:\s*(\d{2}):(\d{2}):(\d{2}(?:\.\d+)?)/i
    );

    if (match) {
      return (
        Number(match[1]) * 3600 +
        Number(match[2]) * 60 +
        Number(match[3])
      );
    }

    throw new Error(
      "FFmpeg video duration read nahi kar paya. File valid video hai ya nahi check karo."
    );
  }

  throw new Error("Video duration detect nahi hui.");
}

async function extractFrames(filePath) {
  if (!ffmpegPath) {
    throw new Error(
      "FFmpeg binary unavailable. Check ffmpeg-static installation."
    );
  }

  const duration =
    await getVideoDurationSeconds(filePath);

  const sampleTimes = [
    0,
    Math.max(0, duration / 2),
    Math.max(
      0,
      duration - Math.min(0.5, duration / 10)
    )
  ];

  const uniqueTimes = [
    ...new Set(
      sampleTimes.map((time) =>
        Math.max(
          0,
          Math.min(time, Math.max(0, duration - 0.05))
        ).toFixed(2)
      )
    )
  ];

  const frameDir = path.join(
    UPLOAD_DIR,
    `frames-${crypto.randomUUID()}`
  );

  await fs.mkdir(frameDir, { recursive: true });

  try {
    const frames = [];

    for (
      let index = 0;
      index < uniqueTimes.length && index < 3;
      index += 1
    ) {
      const framePath = path.join(
        frameDir,
        `frame-${index + 1}.jpg`
      );

      await execFileAsync(
        ffmpegPath,
        [
          "-hide_banner",
          "-loglevel",
          "error",
          "-ss",
          uniqueTimes[index],
          "-i",
          filePath,
          "-frames:v",
          "1",
          "-vf",
          "scale=768:-2",
          "-q:v",
          "5",
          "-y",
          framePath
        ],
        {
          timeout: 60000,
          maxBuffer: 5 * 1024 * 1024
        }
      );

      const imageBuffer =
        await fs.readFile(framePath);

      if (imageBuffer.length > 19 * 1024 * 1024) {
        throw new Error(
          "Extracted frame Groq Vision ki image-size limit ke kareeb/bahar hai."
        );
      }

      frames.push({
        timestampSeconds: Number(uniqueTimes[index]),
        base64: imageBuffer.toString("base64")
      });
    }

    if (!frames.length) {
      throw new Error(
        "Video se koi frame extract nahi hua."
      );
    }

    return {
      durationSeconds: duration,
      frames
    };
  } finally {
    await fs.rm(
      frameDir,
      {
        recursive: true,
        force: true
      }
    );
  }
}

// ---------------- VISION AI ----------------

async function analyzeVideoWithVision(filePath) {
  requireGroq();

  const extracted =
    await extractFrames(filePath);

  const content = [
    {
      type: "text",

      text: `You are a professional video scene analyst.

Analyze the supplied sampled frames only.

Video duration: ${extracted.durationSeconds.toFixed(1)} seconds.

Frame timestamps:
${extracted.frames
  .map((frame) => `${frame.timestampSeconds}s`)
  .join(", ")}.

Report:
- Visible people and objects
- Setting and background
- On-screen text, only if readable
- Camera framing
- Lighting
- Visual quality
- Continuity observations
- Likely strong moments
- B-roll ideas
- Practical editing opportunities

Clearly separate observations from suggestions.
Never invent unseen actions or dialogue.
State that this is sample-frame analysis, not continuous full-video understanding.`
    },

    ...extracted.frames.map((frame) => ({
      type: "image_url",

      image_url: {
        url: `data:image/jpeg;base64,${frame.base64}`
      }
    }))
  ];

  const completion =
    await groq.chat.completions.create({
      model: VISION_MODEL,

      messages: [
        {
          role: "user",
          content
        }
      ],

      temperature: 0.2,
      max_completion_tokens: 1800
    });

  return {
    model: VISION_MODEL,
    durationSeconds: extracted.durationSeconds,

    framesAnalyzed:
      extracted.frames.map(
        (frame) => frame.timestampSeconds
      ),

    analysis:
      completion.choices?.[0]?.message?.content?.trim() ||
      "Vision model returned an empty response."
  };
}

// ---------------- AI SCRIPT GENERATOR ----------------

async function generateVideoScript(input) {
  const prompt = `
Create a professional ${input.platform || "YouTube Shorts"} video script.

Topic: ${input.topic}
Duration: ${input.durationSeconds || 45} seconds
Language: ${input.language || "Hindi / simple Roman Hinglish"}
Tone: ${input.tone || "high-retention, clear and engaging"}
Target audience: ${input.audience || "general audience"}
Extra context: ${input.context || "none"}

Return:
1. Three hook options
2. One complete time-coded script
3. Suggested visuals and B-roll per scene
4. On-screen captions
5. Sound/music mood
6. CTA
7. Title ideas
8. Description and hashtags

Do not invent factual statistics.
Mark facts needing verification.
`;

  return generateText({
    system:
      "You are a senior YouTube Shorts writer and factual content producer. Optimize clarity and retention without clickbait deception.",

    prompt,
    temperature: 0.65,
    maxTokens: 3500
  });
}

// ---------------- AI EDITING PLAN ----------------

async function createEditingPlan(input) {
  const prompt = `
Build an actionable editing plan for this video.

Platform: ${input.platform || "YouTube Shorts"}
Style: ${input.style || "professional, fast-paced, clean"}
Duration: ${input.durationSeconds || "not specified"}

Transcript:
${input.transcript || "not supplied"}

Vision analysis:
${input.visualAnalysis || "not supplied"}

Creator instructions:
${input.instructions || "none"}

Return a table-like sequence with:
- Time range
- Cut/action
- Visual layer
- Captions
- SFX/music cue
- Transition
- Reason

Include:
- Hook placement
- Dead-air removal
- Zoom/crop guidance
- B-roll
- Audio cleanup
- Pacing
- Subtitle safe zones
- Export settings
- Final quality checklist

Never claim an edit was applied.
This is a plan only.
`;

  return generateText({
    system:
      "You are a senior short-form video editor. Give precise, realistic steps that can be followed in Premiere Pro or CapCut.",

    prompt,
    temperature: 0.35,
    maxTokens: 4000
  });
}

// ---------------- MOTION GRAPHICS ----------------

async function createMotionGraphics(input) {
  const prompt = `
Generate one self-contained HTML file for a motion-graphic overlay.

Brief: ${input.brief || input.title || "A clean modern title card"}
Format: ${input.aspectRatio || "9:16 vertical"}
Brand/style: ${input.style || "premium dark background, light-gold accents, clean typography"}
Text to show: ${input.text || input.title || ""}

Requirements:
- Return ONLY valid HTML
- Embedded CSS and inline SVG only
- Responsive layout
- No external libraries
- No external images or fonts
- No network requests
- No audio
- Readable contrast
- Subtle CSS keyframe animation
- Keep text inside safe margins

This output is a visual asset template, not an exported video.
`;

  let html = await generateText({
    system:
      "You create safe, self-contained HTML/CSS/SVG motion graphic templates for video overlays. Never include remote scripts or external URLs.",

    prompt,
    temperature: 0.45,
    maxTokens: 3500
  });

  html = html
    .replace(/^```(?:html)?\s*/i, "")
    .replace(/\s*```$/i, "")
    .trim();

  return html;
}

// ---------------- THUMBNAIL BRIEF ----------------

async function createThumbnailBrief(input) {
  const prompt = `
Create a YouTube thumbnail design brief.

Video topic: ${input.topic}
Main idea: ${input.mainIdea || "derive from topic"}
Brand: ${input.brand || "creator brand"}
Style: ${input.style || "high contrast, professional, simple"}

Return three thumbnail concepts.

Each concept must include:
- Focal subject
- Composition
- Expression/pose if a person is supplied
- 2-5 word text
- Color direction
- Background
- Contrast
- Mobile readability
- Precise image-generation prompt

Do not add irrelevant text.
Do not claim a real person is present when none was supplied.
`;

  return generateText({
    system:
      "You are a senior YouTube thumbnail art director focused on clear mobile-first design.",

    prompt,
    temperature: 0.6,
    maxTokens: 2500
  });
}

// ---------------- ADOBE ASSISTANT ----------------

async function adobeEditingAssistant(input) {
  const prompt = `
Prepare Adobe Premiere Pro editing instructions.

Goal: ${input.goal || "Edit a professional short-form video"}

Transcript:
${input.transcript || "not supplied"}

Editing plan:
${input.editingPlan || "not supplied"}

Footage notes:
${input.footageNotes || "not supplied"}

Version/platform notes:
${input.version || "not supplied"}

Return an ordered Premiere workflow with:
- Sequence setup
- Cutting
- Captions
- Audio
- Color
- B-roll
- Keyboard shortcuts where reliable
- Export preset guidance
- Quality checks

Clearly label features that depend on Premiere version or installed plugins.

Do not say you opened Premiere, changed a timeline or exported a project.
This server only provides instructions.
`;

  return generateText({
    system:
      "You are an Adobe Premiere Pro workflow assistant. Be exact, cautious about version differences, and distinguish instructions from actions actually performed.",

    prompt,
    temperature: 0.3,
    maxTokens: 3000
  });
}

// ---------------- FEEDBACK MEMORY ----------------

function saveEditingFeedback(feedback, rating = "") {
  const entry = {
    id: crypto.randomUUID(),
    feedback,
    rating,
    createdAt: new Date().toISOString()
  };

  editingMemory.push(entry);

  while (editingMemory.length > MAX_FEEDBACK_ITEMS) {
    editingMemory.shift();
  }

  return entry;
}

// ---------------- HTTP ROUTES ----------------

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
    authConfigured: Boolean(MCP_AUTH_TOKEN),
    mcp: true,
    ffmpeg: Boolean(ffmpegPath),
    textModel: TEXT_MODEL,
    visionModel: VISION_MODEL,
    whisperModel: WHISPER_MODEL,
    uploadLimitMB: MAX_UPLOAD_MB,
    whisperFileLimitMB: GROQ_AUDIO_MAX_MB,

    note:
      "Health check verifies configuration, not successful calls to each external service."
  });
});

// Upload video/audio/image
app.post(
  "/upload",
  requireAuth,
  upload.any(),
  async (req, res) => {
    const file = req.files?.[0];

    if (!file) {
      return res.status(400).json({
        error:
          "Multipart form mein file field se file upload karo."
      });
    }

    const fileId = crypto.randomUUID();

    const record = {
      id: fileId,
      path: file.path,
      originalName: path.basename(
        file.originalname || "upload"
      ),
      mimeType: file.mimetype || "application/octet-stream",
      size: file.size,
      createdAt: new Date().toISOString()
    };

    mediaFiles.set(fileId, record);

    res.status(201).json({
      success: true,
      fileId,
      fileName: record.originalName,
      mimeType: record.mimeType,
      sizeBytes: record.size,
      message:
        "Upload successful. Use this fileId with the AI tools."
    });
  }
);

// List uploaded files
app.get("/files", requireAuth, (_req, res) => {
  res.json({
    files: [...mediaFiles.values()].map(
      ({
        id,
        originalName,
        mimeType,
        size,
        createdAt
      }) => ({
        id,
        originalName,
        mimeType,
        size,
        createdAt
      })
    )
  });
});

// Audio/video transcription
app.post(
  "/api/transcribe",
  requireAuth,
  async (req, res, next) => {
    try {
      const file = getMediaF