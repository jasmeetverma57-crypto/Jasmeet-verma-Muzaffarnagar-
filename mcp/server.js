
/**
 * JASMEET AI CONNECT - FULL SERVER
 * Node.js 20+
 * Express + Groq AI + Whisper + Vision + FFmpeg + MCP
 *
 * Features:
 * - 2048 MB upload configuration
 * - Disk based temporary uploads
 * - Groq AI text generation
 * - Groq Whisper transcription
 * - Video frame extraction using FFmpeg
 * - Groq Vision frame analysis
 * - AI Script Generator
 * - AI Editing Plan
 * - Motion Graphics Generator
 * - Thumbnail Brief Generator
 * - Adobe Workflow Assistant
 * - Feedback API
 * - MCP Streamable HTTP endpoint
 *
 * IMPORTANT:
 * Render may not support 2GB requests on every plan.
 * Uploads are temporary and may be deleted on restart.
 */

import express from "express";
import cors from "cors";
import multer from "multer";
import Groq from "groq-sdk";

import fs from "node:fs/promises";
import path from "node:path";
import os from "node:os";
import crypto from "node:crypto";

import { execFile } from "node:child_process";
import { promisify } from "node:util";

import ffmpegPath from "ffmpeg-static";

import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StreamableHTTPServerTransport } from "@modelcontextprotocol/sdk/server/streamableHttp.js";
import { z } from "zod";

// --------------------------------------------------
// CONFIG
// --------------------------------------------------

const app = express();

const PORT = Number(process.env.PORT || 10000);

const MAX_UPLOAD_MB = Math.min(
  Math.max(Number(process.env.MAX_UPLOAD_MB || 2048), 1),
  2048
);

const MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024;

const AUDIO_MAX_MB = Math.min(
  Math.max(Number(process.env.AUDIO_MAX_MB || 25), 1),
  100
);

const AUDIO_MAX_BYTES = AUDIO_MAX_MB * 1024 * 1024;

const GROQ_API_KEY = process.env.GROQ_API_KEY || "";

const MCP_AUTH_TOKEN = process.env.MCP_AUTH_TOKEN || "";

const TEXT_MODEL =
  process.env.GROQ_TEXT_MODEL || "openai/gpt-oss-120b";

const VISION_MODEL =
  process.env.GROQ_VISION_MODEL || "qwen/qwen3.8-27b";

const WHISPER_MODEL =
  process.env.GROQ_WHISPER_MODEL || "whisper-large-v3-turbo";

const UPLOAD_DIR = path.join(os.tmpdir(), "jasmeet-ai-uploads");

const execFileAsync = promisify(execFile);

await fs.mkdir(UPLOAD_DIR, { recursive: true });

const groq = GROQ_API_KEY
  ? new Groq({ apiKey: GROQ_API_KEY })
  : null;

// --------------------------------------------------
// MIDDLEWARE
// --------------------------------------------------

app.use(cors());

app.use(
  express.json({
    limit: "10mb"
  })
);

app.use(
  express.urlencoded({
    extended: true,
    limit: "10mb"
  })
);

app.use((req, res, next) => {
  res.setHeader("X-Powered-By", "Jasmeet AI Connect");
  next();
});

// --------------------------------------------------
// AUTHENTICATION
// --------------------------------------------------

function auth(req, res, next) {
  if (!MCP_AUTH_TOKEN) {
    return res.status(503).json({
      error: "MCP_AUTH_TOKEN is not configured"
    });
  }

  const authHeader = req.headers.authorization || "";

  const token = authHeader.startsWith("Bearer ")
    ? authHeader.slice(7)
    : "";

  if (!token || token !== MCP_AUTH_TOKEN) {
    return res.status(401).json({
      error: "Unauthorized. Invalid Bearer token."
    });
  }

  next();
}

// --------------------------------------------------
// GROQ CHECK
// --------------------------------------------------

function requireGroq(res) {
  if (!groq) {
    res.status(503).json({
      error: "GROQ_API_KEY is not configured"
    });

    return false;
  }

  return true;
}

// --------------------------------------------------
// AI TEXT HELPER
// --------------------------------------------------

async function generateText(prompt, systemPrompt = "") {
  if (!groq) {
    throw new Error("GROQ_API_KEY is missing");
  }

  const messages = [];

  if (systemPrompt) {
    messages.push({
      role: "system",
      content: systemPrompt
    });
  }

  messages.push({
    role: "user",
    content: prompt
  });

  const completion = await groq.chat.completions.create({
    model: TEXT_MODEL,
    messages,
    temperature: 0.7,
    max_completion_tokens: 4096
  });

  return (
    completion.choices?.[0]?.message?.content ||
    "No AI response received"
  );
}

// --------------------------------------------------
// UPLOAD CONFIGURATION
// --------------------------------------------------

const storage = multer.diskStorage({
  destination: async (req, file, callback) => {
    callback(null, UPLOAD_DIR);
  },

  filename: (req, file, callback) => {
    const ext = path.extname(file.originalname || "")
      .replace(/[^a-zA-Z0-9.]/g, "")
      .slice(0, 15);

    const filename =
      crypto.randomUUID() + ext;

    callback(null, filename);
  }
});

const upload = multer({
  storage,

  limits: {
    fileSize: MAX_UPLOAD_BYTES,
    files: 1,
    fields: 20
  }
});

// --------------------------------------------------
// FILE CLEANUP
// --------------------------------------------------

async function deleteFile(filePath) {
  if (!filePath) return;

  try {
    await fs.unlink(filePath);
  } catch {}
}

async function cleanupOldFiles() {
  try {
    const files = await fs.readdir(UPLOAD_DIR);

    const now = Date.now();

    for (const filename of files) {
      const fullPath = path.join(UPLOAD_DIR, filename);

      try {
        const stat = await fs.stat(fullPath);

        // Temporary files older than 6 hours
        if (now - stat.mtimeMs > 6 * 60 * 60 * 1000) {
          await fs.unlink(fullPath);
        }
      } catch {}
    }
  } catch {}
}

// --------------------------------------------------
// VIDEO FRAME EXTRACTION
// --------------------------------------------------

async function extractFrames(videoPath) {
  if (!ffmpegPath) {
    throw new Error("FFmpeg binary unavailable");
  }

  const outputDir = path.join(
    UPLOAD_DIR,
    crypto.randomUUID()
  );

  await fs.mkdir(outputDir, { recursive: true });

  const outputPattern = path.join(
    outputDir,
    "frame-%03d.jpg"
  );

  try {
    await execFileAsync(
      ffmpegPath,
      [
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        videoPath,
        "-vf",
        "fps=1/20,scale=640:-1",
        "-frames:v",
        "3",
        "-q:v",
        "5",
        outputPattern
      ],
      {
        timeout: 180000,
        maxBuffer: 1024 * 1024
      }
    );

    const filenames = await fs.readdir(outputDir);

    const frames = [];

    for (const filename of filenames) {
      if (!filename.endsWith(".jpg")) continue;

      const framePath = path.join(outputDir, filename);

      const buffer = await fs.readFile(framePath);

      frames.push({
        filename,
        base64: buffer.toString("base64")
      });
    }

    return {
      outputDir,
      frames
    };
  } catch (error) {
    await fs.rm(outputDir, {
      recursive: true,
      force: true
    });

    throw error;
  }
}

// --------------------------------------------------
// GROQ VISION
// --------------------------------------------------

async function analyzeFrames(frames, prompt = "") {
  if (!groq) {
    throw new Error("GROQ_API_KEY is missing");
  }

  if (!frames.length) {
    throw new Error("No video frames available");
  }

  const content = [
    {
      type: "text",
      text:
        prompt ||
        "Analyze these video frames. Describe scenes, objects, actions, camera changes, editing opportunities, visual quality and possible improvements."
    }
  ];

  for (const frame of frames) {
    content.push({
      type: "image_url",
      image_url: {
        url: `data:image/jpeg;base64,${frame.base64}`
      }
    });
  }

  const response = await groq.chat.completions.create({
    model: VISION_MODEL,

    messages: [
      {
        role: "user",
        content
      }
    ],

    temperature: 0.3,
    max_completion_tokens: 2500
  });

  return (
    response.choices?.[0]?.message?.content ||
    "Vision analysis unavailable"
  );
}

// --------------------------------------------------
// HOME
// --------------------------------------------------

app.get("/", (req, res) => {
  res.json({
    name: "Jasmeet AI Connect",
    status: "Online",
    version: "2.0.0",

    features: [
      "Groq AI",
      "Whisper Transcription",
      "Vision AI",
      "FFmpeg Video Processing",
      "AI Script Generator",
      "AI Editing Plan",
      "Motion Graphics",
      "Thumbnail Brief",
      "Adobe Assistant",
      "MCP"
    ],

    endpoints: [
      "/",
      "/health",
      "/upload",
      "/files",
      "/api/transcribe",
      "/api/analyze-video",
      "/api/script",
      "/api/editing-plan",
      "/api/motion-graphics",
      "/api/thumbnail-brief",
      "/api/adobe-assistant",
      "/api/feedback",
      "/mcp"
    ]
  });
});

// --------------------------------------------------
// HEALTH
// --------------------------------------------------

app.get("/health", (req, res) => {
  res.json({
    status: "OK",
    server: "Jasmeet AI Connect",

    groqConfigured: Boolean(GROQ_API_KEY),
    authConfigured: Boolean(MCP_AUTH_TOKEN),

    mcp: true,
    ffmpeg: Boolean(ffmpegPath),

    textModel: TEXT_MODEL,
    visionModel: VISION_MODEL,
    whisperModel: WHISPER_MODEL,

    uploadLimitMB: MAX_UPLOAD_MB,
    uploadLimitGB: MAX_UPLOAD_MB / 1024,

    audioLimitMB: AUDIO_MAX_MB,

    note:
      "Health checks configuration only. External AI calls and large uploads are not tested here."
  });
});

// --------------------------------------------------
// UPLOAD
// --------------------------------------------------

app.post(
  "/upload",
  auth,
  upload.single("file"),
  async (req, res) => {
    if (!req.file) {
      return res.status(400).json({
        error: "No file uploaded. Use multipart field: file"
      });
    }

    res.json({
      status: "uploaded",

      file: {
        id: req.file.filename,
        originalName: req.file.originalname,
        sizeMB: Number(
          (req.file.size / 1024 / 1024).toFixed(2)
        ),

        sizeGB: Number(
          (req.file.size / 1024 / 1024 / 1024).toFixed(3)
        ),

        path: req.file.path
      },

      note:
        "File is temporary. Render restarts or cleanup may delete it."
    });
  }
);

// --------------------------------------------------
// FILE LIST
// --------------------------------------------------

app.get("/files", auth, async (req, res) => {
  try {
    const filenames = await fs.readdir(UPLOAD_DIR);

    const files = [];

    for (const filename of filenames) {
      const filePath = path.join(UPLOAD_DIR, filename);

      try {
        const stat = await fs.stat(filePath);

        files.push({
          filename,
          sizeMB: Number(
            (stat.size / 1024 / 1024).toFixed(2)
          )
        });
      } catch {}
    }

    res.json({
      count: files.length,
      files
    });
  } catch (error) {
    res.status(500).json({
      error: error.message
    });
  }
});

// --------------------------------------------------
// WHISPER TRANSCRIPTION
// --------------------------------------------------

app.post(
  "/api/transcribe",
  auth,
  upload.single("file"),
  async (req, res) => {
    if (!requireGroq(res)) {
      await deleteFile(req.file?.path);
      return;
    }

    if (!req.file) {
      return res.status(400).json({
        error: "Audio file required"
      });
    }

    try {
      if (req.file.size > AUDIO_MAX_BYTES) {
        return res.status(413).json({
          error: `Audio exceeds ${AUDIO_MAX_MB} MB limit`
        });
      }

      const transcription =
        await groq.audio.transcriptions.create({
          file: await fs.readFile(req.file.path),
          model: WHISPER_MODEL,
          response_format: "verbose_json"
        });

      res.json({
        status: "success",
        model: WHISPER_MODEL,
        text: transcription.text,
        transcription
      });
    } catch (error) {
      res.status(500).json({
        error: error.message
      });
    } finally {
      await deleteFile(req.file?.path);
    }
  }
);

// --------------------------------------------------
// VIDEO ANALYSIS
// --------------------------------------------------

app.post(
  "/api/analyze-video",
  auth,
  upload.single("file"),
  async (req, res) => {
    if (!requireGroq(res)) {
      await deleteFile(req.file?.path);
      return;
    }

    if (!req.file) {
      return res.status(400).json({
        error: "Video file required"
      });
    }

    let frameResult;

    try {
      frameResult = await extractFrames(req.file.path);

      const analysis = await analyzeFrames(
        frameResult.frames,
        req.body.prompt || ""
      );

      res.json({
        status: "success",
        filename: req.file.originalname,
        framesAnalyzed: frameResult.frames.length,
        analysis
      });
    } catch (error) {
      res.status(500).json({
        error: error.message
      });
    } finally {
      await deleteFile(req.file?.path);

      if (frameResult?.outputDir) {
        await fs.rm(frameResult.outputDir, {
          recursive: true,
          force: true
        });
      }
    }
  }
);

// --------------------------------------------------
// SCRIPT GENERATOR
// --------------------------------------------------

app.post("/api/script", auth, async (req, res) => {
  if (!requireGroq(res)) return;

  try {
    const {
      topic = "Interesting facts",
      platform = "YouTube Shorts",
      durationSeconds = 45,
      language = "Roman Hinglish",
      tone = "viral and engaging"
    } = req.body || {};

    const prompt = `
Create a professional short video script.

Topic: ${topic}
Platform: ${platform}
Duration: ${durationSeconds} seconds
Language: ${language}
Tone: ${tone}

Include:
1. Strong first 2-second hook
2. Clear narration
3. Scene-by-scene visual ideas
4. Captions
5. Sound effect suggestions
6. Ending
7. Call to action

Keep the script engaging and suitable for the platform.
Do not invent statistics or factual claims.
`;

    const result = await generateText(
      prompt,
      "You are a professional short-form video scriptwriter."
    );

    res.json({
      status: "success",
      script: result
    });
  } catch (error) {
    res.status(500).json({
      error: error.message
    });
  }
});

// --------------------------------------------------
// EDITING PLAN
// --------------------------------------------------

app.post("/api/editing-plan", auth, async (req, res) => {
  if (!requireGroq(res)) return;

  try {
    const {
      transcript = "",
      topic = "",
      platform = "YouTube Shorts",
      durationSeconds = 60,
      style = "Professional viral editing"
    } = req.body || {};

    const prompt = `
Create a detailed video editing plan.

Topic: ${topic}
Platform: ${platform}
Duration: ${durationSeconds} seconds
Style: ${style}

Transcript:
${transcript}

Include:
- Timeline with timestamps
- Cuts and pacing
- Visual suggestions
- B-roll
- Zooms
- Captions
- Sound effects
- Music mood
- Transitions
- Color grading
- Hook and retention techniques
- Export settings

Make it practical for a human editor or editing software.
`;

    const result = await generateText(
      prompt,
      "You are a professional video editor and editing workflow designer."
    );

    res.json({
      status: "success",
      editingPlan: result
    });
  } catch (error) {
    res.status(500).json({
      error: error.message
    });
  }
});

// --------------------------------------------------
// MOTION GRAPHICS
// --------------------------------------------------

app.post("/api/motion-graphics", auth, async (req, res) => {
  if (!requireGroq(res)) return;

  try {
    const {
      topic = "",
      style = "Modern professional",
      durationSeconds = 10
    } = req.body || {};

    const prompt = `
Create a motion graphics design brief.

Topic: ${topic}
Style: ${style}
Duration: ${durationSeconds} seconds

Include:
- Scene layout
- Typography
- Text animation
- Background
- Visual effects
- Timing
- Color palette
- Transition details
- Editing instructions

Output a practical design plan.
`;

    const result = await generateText(
      prompt,
      "You are an expert motion graphics designer."
    );

    res.json({
      status: "success",
      motionGraphics: result
    });
  } catch (error) {
    res.status(500).json({
      error: error.message
    });
  }
});

// --------------------------------------------------
// THUMBNAIL BRIEF
// --------------------------------------------------

app.post("/api/thumbnail-brief", auth, async (req, res) => {
  if (!requireGroq(res)) return;

  try {
    const {
      topic = "",
      platform = "YouTube",
      style = "Professional high CTR"
    } = req.body || {};

    const prompt = `
Create a professional thumbnail design brief.

Topic: ${topic}
Platform: ${platform}
Style: ${style}

Include:
- Main subject
- Background
- Composition
- Colors
- Facial expression if applicable
- Text overlay
- Font style
- Lighting
- Contrast
- Visual hierarchy
- Image generation prompt

Do not promise click-through rate or views.
`;

    const result = await generateText(
      prompt,
      "You are an expert YouTube thumbnail art director."
    );

    res.json({
      status: "success",
      thumbnailBrief: result
    });
  } catch (error) {
    res.status(500).json({
      error: error.message
    });
  }
});

// --------------------------------------------------
// ADOBE ASSISTANT
// --------------------------------------------------

app.post("/api/adobe-assistant", auth, async (req, res) => {
  if (!requireGroq(res)) return;

  try {
    const {
      task = "",
      software = "Adobe Premiere Pro",
      footageDescription = "",
      transcript = ""
    } = req.body || {};

    const prompt = `
You are an Adobe editing workflow assistant.

Software: ${software}
Task: ${task}

Footage description:
${footageDescription}

Transcript:
${transcript}

Provide:
- Step-by-step workflow
- Timeline editing instructions
- Effects
- Transitions
- Captions
- Audio improvements
- Export settings
- Keyboard shortcuts when appropriate

Important:
You provide instructions only.
Do not claim that you directly control Adobe or its timeline.
`;

    const result = await generateText(
      prompt,
      "You are a professional Adobe video editing assistant."
    );

    res.json({
      status: "success",
      assistant: result,
      note:
        "This API generates instructions. It does not directly control Adobe Premiere Pro."
    });
  } catch (error) {
    res.status(500).json({
      error: error.message
    });
  }
});

// --------------------------------------------------
// FEEDBACK
// --------------------------------------------------

const feedbackStore = [];

app.post("/api/feedback", auth, (req, res) => {
  const {
    rating = 0,
    feedback = "",
    task = ""
  } = req.body || {};

  const entry = {
    id: crypto.randomUUID(),
    rating,
    feedback,
    task,
    createdAt: new Date().toISOString()
  };

  feedbackStore.push(entry);

  res.json({
    status: "success",
    feedbackId: entry.id,
    note:
      "Feedback is stored in temporary server memory and may be lost after restart."
  });
});

// --------------------------------------------------
// MCP SERVER
// --------------------------------------------------

function createMcpServer() {
  const server = new McpServer({
    name: "Jasmeet AI Connect",
    version: "2.0.0"
  });

  server.registerTool(
    "generate_script",

    {
      description: "Generate a professional video script",

      inputSchema: {
        topic: z.string(),
        platform: z.string().optional(),
        durationSeconds: z.number().optional(),
        language: z.string().optional()
      }
    },

    async ({
      topic,
      platform = "YouTube Shorts",
      durationSeconds = 45,
      language = "Roman Hinglish"
    }) => {
      const