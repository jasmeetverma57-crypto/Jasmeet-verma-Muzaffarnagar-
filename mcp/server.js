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

const groq = GROQ_API_KEY ? new Groq({ apiKey: GROQ_API_KEY }) : null;

function authenticate(req, res, next) {
  if (!API_TOKEN) return next();

  const token = req.headers.authorization?.replace(/^Bearer\s+/i, "");

  if (token !== API_TOKEN) {
    return res.status(401).json({ error: "Unauthorized" });
  }

  next();
}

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
    temperature: 0.7
  });

  return response.choices?.[0]?.message?.content || "";
}

app.get("/", (req, res) => {
  res.json({
    status: "OK",
    server: "Jasmeet AI Connect",
    message: "AI server is running",
    endpoints: [
      "/health",
      "/api/script",
      "/api/editing-plan",
      "/api/motion-graphics",
      "/api/thumbnail-brief",
      "/api/adobe-assistant",
      "/api/transcribe",
      "/api/analyze-video",
      "/api/feedback",
      "/mcp"
    ]
  });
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
    visionModel: process.env.GROQ_VISION_MODEL || "meta-llama/llama-4-scout-17b-16e-instruct",
    whisperModel: "whisper-large-v3"
  });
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

Do not claim to edit the actual timeline. Return an actionable editing plan.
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

const mcp = new McpServer({
  name: "Jasmeet AI Connect",
  version: "1.0.0"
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
Create a video editing plan.
Transcript: ${transcript}
Style: ${style}
Include cuts, B-roll, captions, transitions, SFX and pacing.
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

app.post("/mcp", async (req, res) => {
  const transport = new StreamableHTTPServerTransport({
    sessionIdGenerator: undefined
  });

  await mcp.connect(transport);

  await transport.handleRequest(req, res, req.body);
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