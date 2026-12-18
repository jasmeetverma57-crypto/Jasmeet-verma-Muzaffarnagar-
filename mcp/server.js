import express from "express";
import cors from "cors";
import multer from "multer";
import fs from "node:fs/promises";
import path from "node:path";
import os from "node:os";
import crypto from "node:crypto";

import Groq from "groq-sdk";

import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StreamableHTTPServerTransport } from "@modelcontextprotocol/sdk/server/streamableHttp.js";

import { z } from "zod";

// ==========================================
// JASMEET AI CONNECT - SERVER CONFIGURATION
// ==========================================

const app = express();

app.use(cors());
app.use(express.json({ limit: "20mb" }));

const PORT = process.env.PORT || 3000;

const MCP_AUTH_TOKEN = process.env.MCP_AUTH_TOKEN;
const GROQ_API_KEY = process.env.GROQ_API_KEY;

const groq = GROQ_API_KEY
  ? new Groq({ apiKey: GROQ_API_KEY })
  : null;

const UPLOAD_DIR = path.join(
  os.tmpdir(),
  "jasmeet-ai-connect"
);

await fs.mkdir(UPLOAD_DIR, { recursive: true });

const MAX_FILE_SIZE = 2 * 1024 * 1024 * 1024;

const storage = multer.diskStorage({
  destination: UPLOAD_DIR,
  filename(req, file, cb) {
    cb(
      null,
      crypto.randomUUID() +
      path.extname(file.originalname)
    );
  }
});

const upload = multer({
  storage,
  limits: {
    fileSize: MAX_FILE_SIZE
  }
});

// ==========================================
// SECURITY
// ==========================================

function authenticate(req, res, next) {
  if (!MCP_AUTH_TOKEN) {
    return res.status(503).json({
      error: "MCP_AUTH_TOKEN missing"
    });
  }

  const auth = req.headers.authorization || "";
  const token = auth.startsWith("Bearer ")
    ? auth.slice(7)
    : req.query.key;

  if (token !== MCP_AUTH_TOKEN) {
    return res.status(401).json({
      error: "Unauthorized"
    });
  }

  next();
}

// ==========================================
// TEMP MEMORY
// NOTE: Render restart par ye memory delete ho sakti hai.
// ==========================================

const videos = new Map();
const editingMemory = [];

function rememberFeedback(feedback) {
  editingMemory.push({
    feedback,
    createdAt: new Date().toISOString()
  });

  if (editingMemory.length > 100) {
    editingMemory.shift();
  }
}

// ==========================================
// GROQ AUDIO TRANSCRIPTION
// ==========================================

async function transcribeAudio(filePath) {
  if (!groq) {
    throw new Error("GROQ_API_KEY missing");
  }

  const audio = await fs.readFile(filePath);

  const result = await groq.audio.transcriptions.create({
    file: new File(
      [audio],
      path.basename(filePath),
      { type: "audio/mpeg" }
    ),
    model: "whisper-large-v3-turbo",
    response_format: "json"
  });

  return result.text;
}

// ==========================================
// AI SCRIPT GENERATOR
// ==========================================

async function generateScript({
  channel,
  topic,
  duration
}) {
  if (!groq) {
    throw new Error("GROQ_API_KEY missing");
  }

  const prompt = `
You are a professional YouTube Shorts script writer.

Channel: ${channel}
Topic: ${topic}
Duration: ${duration} seconds

Create:
1. Strong opening hook
2. Interesting factual content
3. Retention-focused storytelling
4. Clear ending
5. Visual suggestions
6. Caption suggestions

Do not invent facts.
If information is uncertain, say so.

Return professional structured output.
`;

  const response = await groq.chat.completions.create({
    model: process.env.GROQ_MODEL ||
      "llama-3.3-70b-versatile",

    messages: [
      {
        role: "system",
        content: "You are Jasmeet AI Connect."
      },
      {
        role: "user",
        content: prompt
      }
    ],

    temperature: 0.7
  });

  return response.choices[0].message.content;
}

// ==========================================
// AI EDITING BRAIN
// ==========================================

async function createEditingPlan({
  transcript,
  visualAnalysis,
  editingStyle
}) {
  if (!groq) {
    throw new Error("GROQ_API_KEY missing");
  }

  const prompt = `
You are an expert short-form video editor.

Editing style:
${editingStyle || "Professional viral YouTube Shorts"}

Transcript:
${transcript || "No transcript"}

Visual analysis:
${visualAnalysis || "No visual analysis"}

User editing feedback:
${JSON.stringify(editingMemory)}

Create an editing plan.

Include:
- Hook timing
- Cut suggestions
- Caption timing ideas
- Visual insert ideas
- Motion graphics
- Background music mood
- Sound effects
- Thumbnail concept
- Final export settings

Never claim the video was edited or exported.
Return an editing plan only.
`;

  const response = await groq.chat.completions.create({
    model: process.env.GROQ_MODEL ||
      "llama-3.3-70b-versatile",

    messages: [
      {
        role: "system",
        content: "You are a professional AI video editing planner."
      },
      {
        role: "user",
        content: prompt
      }
    ],

    temperature: 0.4
  });

  return response.choices[0].message.content;
}

// ==========================================
// HYPERFRAMES MOTION GRAPHICS
// ==========================================

function createMotionGraphics(title, subtitle) {
  const safeTitle = String(title)
    .replace(/[<>&"]/g, "");

  const safeSubtitle = String(subtitle)
    .replace(/[<>&"]/g, "");

  return `
<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">

<style>
body {
  margin: 0;
  width: 1080px;
  height: 1920px;
  background: #101014;
  color: white;
  font-family: Arial, sans-serif;
  display: flex;
  align-items: center;
  justify-content: center;
}

.container {
  text-align: center;
  animation: reveal 1s ease-out;
}

h1 {
  font-size: 100px;
  color: #ffd36a;
  text-shadow: 0 0 30px #c58c25;
}

p {
  font-size: 52px;
  color: white;
}

@keyframes reveal {
  from {
    opacity: 0;
    transform: translateY(100px);
  }
  to {
    opacity: 1;
    transform: translateY(0);
  }
}
</style>
</head>

<body>
<div class="container">
<h1>${safeTitle}</h1>
<p>${safeSubtitle}</p>
</div>
</body>
</html>
`;
}

// ==========================================
// MCP SERVER
// ==========================================

const mcp = new McpServer({
  name: "Jasmeet AI Connect",
  version: "2.0.0"
});

// ------------------------------------------
// LISTEN TO COMMAND
// ------------------------------------------

mcp.tool(
  "listen_to_command",
  "AI audio transcription",
  {
    fileId: z.string()
  },

  async ({ fileId }) => {
    const file = videos.get(fileId);

    if (!file) {
      throw new Error("Video not found");
    }

    const text = await transcribeAudio(file.path);

    return {
      content: [
        {
          type: "text",
          text
        }
      ]
    };
  }
);

// ------------------------------------------
// AI SCRIPT WRITER
// ------------------------------------------

mcp.tool(
  "generate_video_script",
  "Channel based YouTube script generation",

  {
    channel: z.string(),
    topic: z.string(),
    duration: z.number().default(60)
  },

  async ({ channel, topic, duration }) => {
    const script = await generateScript({
      channel,
      topic,
      duration
    });

    return {
      content: [
        {
          type: "text",
          text: script
        }
      ]
    };
  }
);

// ------------------------------------------
// EDITING PLAN
// ------------------------------------------

mcp.tool(
  "create_editing_plan",
  "Create AI video editing plan",

  {
    transcript: z.string(),
    visualAnalysis: z.string().default(""),
    editingStyle: z.string().default("")
  },

  async ({
    transcript,
    visualAnalysis,
    editingStyle
  }) => {
    const plan = await createEditingPlan({
      transcript,
      visualAnalysis,
      editingStyle
    });

    return {
      content: [
        {
          type: "text",
          text: plan
        }
      ]
    };
  }
);

// ------------------------------------------
// SAVE USER FEEDBACK
// ------------------------------------------

mcp.tool(
  "save_editing_feedback",
  "Save editing preferences and corrections",

  {
    feedback: z.string()
  },

  async ({ feedback }) => {
    rememberFeedback(feedback);

    return {
      content: [
        {
          type: "text",
          text: "Feedback saved in temporary server memory."
        }
      ]
    };
  }
);

// ------------------------------------------
// HYPERFRAMES ASSET
// ------------------------------------------

mcp.tool(
  "create_motion_graphics",
  "Generate HTML motion graphics asset",

  {
    title: z.string(),
    subtitle: z.string()
  },

  async ({ title, subtitle }) => {
    const html = createMotionGraphics(
      title,
      subtitle
    );

    return {
      content: [
        {
          type: "text",
          text: html
        }
      ]
    };
  }
);

// ------------------------------------------
// CANVA THUMBNAIL BRIEF
// ------------------------------------------

mcp.tool(
  "create_thumbnail_brief",
  "Generate Canva thumbnail design instructions",

  {
    topic: z.string(),
    channel: z.string()
  },

  async ({ topic, channel }) => {
    const prompt = `
Create a professional YouTube thumbnail concept.

Topic: ${topic}
Channel: ${channel}

Include:
- Main subject
- Background
- Color palette
- Composition
- Thumbnail text
- Emotional hook

Do not claim Canva has created the thumbnail.
`;

    const response = await groq.chat.completions.create({
      model: process.env.GROQ_MODEL ||
        "llama-3.3-70b-versatile",

      messages: [
        {
          role: "user",
          content: prompt
        }
      ]
    });

    return {
      content: [
        {
          type: "text",
          text: response.choices[0].message.content
        }
      ]
    };
  }
);

// ------------------------------------------
// ADOBE EDITING ASSISTANT
// ------------------------------------------

mcp.tool(
  "adobe_editing_assistant",
  "Generate Adobe Premiere editing instructions",

  {
    transcript: z.string(),
    style: z.string().default("Professional YouTube Shorts")
  },

  async ({ transcript, style }) => {
    const response = await groq.chat.completions.create({
      model: process.env.GROQ_MODEL ||
        "llama-3.3-70b-versatile",

      messages: [
        {
          role: "user",
          content: `
Create Adobe Premiere Pro editing instructions.

Style: ${style}

Transcript:
${transcript}

Give:
- Cut plan
- Captions
- Effects
- Transitions
- Audio treatment
- Export settings

Do not claim Premiere has executed the edits.
`
        }
      ]
    });

    return {
      content: [
        {
          type: "text",
          text: response.choices[0].message.content
        }
      ]
    };
  }
);

// ==========================================
// UPLOAD API
// ==========================================

app.post(
  "/upload",
  authenticate,
  upload.single("video"),

  async (req, res) => {
    try {
      if (!req.file) {
        return res.status(400).json({
          error: "Video file missing"
        });
      }

      const id = crypto.randomUUID();

      videos.set(id, {
        id,
        path: req.file.path,
        originalName: req.file.originalname,
        size: req.file.size,
        createdAt: new Date().toISOString()
      });

      res.json({
        success: true,
        id,
        filename: req.file.originalname,
        size: req.file.size
      });

    } catch (error) {
      res.status(500).json({
        error: error.message
      });
    }
  }
);

// ==========================================
// VIDEO LIST
// ==========================================

app.get(
  "/files",
  authenticate,

  (req, res) => {
    res.json(
      Array.from(videos.values()).map(file => ({
        id: file.id,
        name: file.originalName,
        size: file.size
      }))
    );
  }
);

// ==========================================
// HEALTH CHECK
// ==========================================

app.get("/health", (req, res) => {
  res.json({
    status: "OK",
    server: "Jasmeet AI Connect",
    groqConfigured: Boolean(GROQ_API_KEY),
    authConfigured: Boolean(MCP_AUTH_TOKEN),
    mcp: true,
    vision: "Requires configured vision model",
    opusclip: "Requires official API credentials",
    canva: "Requires OAuth integration",
    adobe: "Requires Premiere UXP integration",
    hyperframes: "HTML asset generation available"
  });
});

// ==========================================
// MCP TRANSPORT
// ==========================================

app.post(
  "/mcp",
  authenticate,

  async (req, res) => {
    const transport =
      new StreamableHTTPServerTransport({
        sessionIdGenerator: undefined
      });

    try {
      await mcp.connect(transport);

      await transport.handleRequest(
        req,
        res,
        req.body
      );

    } catch (error) {
      console.error("MCP error:", error);

      if (!res.headersSent) {
        res.status(500).json({
          error: "MCP request failed"
        });
      }
    }
  }
);

// ==========================================
// ROOT
// ==========================================

app.get("/", (req, res) => {
  res.json({
    name: "Jasmeet AI Connect",
    version: "2.0.0",
    status: "Online",
    health: "/health",
    upload: "/upload",
    files: "/files",
    mcp: "/mcp"
  });
});

// ==========================================
// ERROR HANDLER
// ==========================================

app.use((err, req, res, next) => {
  console.error(err);

  res.status(
    err.status || 500
  ).json({
    error: err.message || "Server error"
  });
});

// ==========================================
// START SERVER
// ==========================================

app.listen(PORT, () => {
  console.log(
    `Jasmeet AI Connect running on port ${PORT}`
  );
});