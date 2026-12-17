
import express from "express";
import cors from "cors";
import multer from "multer";
import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

import {
  GoogleGenAI,
  createPartFromUri,
  createUserContent
} from "@google/genai";

import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StreamableHTTPServerTransport } from "@modelcontextprotocol/sdk/server/streamableHttp.js";
import { z } from "zod";

const app = express();
const PORT = process.env.PORT || 3000;
const MODEL = process.env.GEMINI_MODEL || "gemini-3.8-flash";

app.use(cors());
app.use(express.json({ limit: "2mb" }));

const gemini = process.env.GEMINI_API_KEY
  ? new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY })
  : null;

// Temporary upload folder. Uploaded videos are deleted after analysis.
const uploadDir = path.join(os.tmpdir(), "jasmeet-ai-connect");
fs.mkdirSync(uploadDir, { recursive: true });

const VIDEO_MIME_BY_EXT = {
  ".mp4": "video/mp4",
  ".mov": "video/quicktime",
  ".webm": "video/webm",
  ".avi": "video/x-msvideo",
  ".mpeg": "video/mpeg",
  ".mpg": "video/mpeg",
  ".wmv": "video/x-ms-wmv",
  ".flv": "video/x-flv",
  ".3gp": "video/3gpp"
};

// Shared access token protects both the upload API and MCP endpoint.
function requireAccessToken(req, res, next) {
  const expected = process.env.MCP_AUTH_TOKEN;
  const auth = req.get("authorization") || "";
  const provided = auth.startsWith("Bearer ")
    ? auth.slice(7)
    : "";

  if (!expected) {
    return res.status(503).json({
      error: "MCP_AUTH_TOKEN is not configured in Render."
    });
  }

  const expectedBuffer = Buffer.from(expected);
  const providedBuffer = Buffer.from(provided);

  const valid =
    providedBuffer.length === expectedBuffer.length &&
    expectedBuffer.length > 0 &&
    crypto.timingSafeEqual(expectedBuffer, providedBuffer);

  if (!valid) {
    return res.status(401).json({
      error: "Invalid access token."
    });
  }

  next();
}

const upload = multer({
  dest: uploadDir,
  limits: {
    fileSize: 100 * 1024 * 1024,
    files: 1
  },
  fileFilter(req, file, callback) {
    const ext = path.extname(file.originalname).toLowerCase();

    if (VIDEO_MIME_BY_EXT[ext] || file.mimetype.startsWith("video/")) {
      return callback(null, true);
    }

    callback(new Error("Please upload a supported video file."));
  }
});

function wait(ms) {
  return new Promise(resolve => setTimeout(resolve, ms));
}

async function waitForVideoProcessing(file) {
  const deadline = Date.now() + 10 * 60 * 1000;
  let currentFile = file;

  while (String(currentFile.state || "").toUpperCase() !== "ACTIVE") {
    const state = String(currentFile.state || "").toUpperCase();

    if (state === "FAILED") {
      throw new Error("Gemini could not process this video.");
    }

    if (Date.now() > deadline) {
      throw new Error("Video processing timed out. Try a shorter video.");
    }

    await wait(5000);
    currentFile = await gemini.files.get({
      name: currentFile.name
    });
  }

  return currentFile;
}

const analysisPrompt = `
You are a professional YouTube Shorts video editor.

Analyze the uploaded video, including its visual scenes and audible speech.

Return a useful editing report with these sections:

1. VIDEO SUMMARY
Explain what happens in the video.

2. SPEECH TRANSCRIPT
Write the spoken words in their original language.
Add approximate timestamps.
Never invent words. Mark unclear speech as [unclear].

3. CAPTIONS
Create accurate, short subtitle lines matching the speech.
Keep captions readable and preserve the speaker's meaning.
Suggest emphasis for important words.

4. SCENE-BY-SCENE ANALYSIS
Describe important visual changes with approximate timestamps.

5. EDITING PLAN
Suggest unnecessary pauses, possible cuts, zooms, transitions
and places where supporting visuals would help.
Do not suggest cuts that remove important meaning.

6. SHORTS HOOK
Suggest a strong opening hook based on the actual video.

7. AUDIO
Describe voice clarity, background noise and suitable music or sound effects.

8. FINAL EDITING TIMELINE
Give an ordered timeline with approximate timestamps and instructions.

Be honest about uncertainty. Do not claim exact timestamps when they
cannot be determined reliably.
`;

const uploadPage = `<!doctype html>
<html lang="en">
<head>
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Jasmeet AI Connect - Video Analyzer</title>
<style>
body {
  font-family: Arial, sans-serif;
  background: #101522;
  color: white;
  margin: 0;
  padding: 22px;
}
main {
  max-width: 650px;
  margin: 30px auto;
  background: #1b2435;
  padding: 22px;
  border-radius: 16px;
}
h1 { font-size: 25px; }
p { color: #cbd5e1; line-height: 1.5; }
input, button {
  box-sizing: border-box;
  width: 100%;
  padding: 14px;
  margin: 10px 0;
  border-radius: 9px;
  border: 1px solid #526079;
  font-size: 16px;
}
input { background: #fff; color: #111; }
button {
  background: #d8b45a;
  color: #111;
  border: 0;
  font-weight: bold;
}
button:disabled { opacity: .5; }
#status { white-space: pre-wrap; }
pre {
  white-space: pre-wrap;
  overflow-wrap: anywhere;
  background: #0d1320;
  padding: 15px;
  border-radius: 10px;
  line-height: 1.5;
}
small { color: #bac5d8; }
</style>
</head>
<body>
<main>
<h1>🎬 Jasmeet AI Video Analyzer</h1>
<p>Video upload karo. Gemini visuals aur audio analyze karke captions aur editing suggestions dega.</p>

<form id="videoForm">
<label>Access token</label>
<input id="token" type="password" placeholder="Apna Render MCP_AUTH_TOKEN dalo" required>

<label>Select video</label>
<input id="video" type="file"
  accept="video/mp4,video/quicktime,video/webm,video/x-msvideo,video/*"
  required>

<small>Maximum upload size: 100 MB. MP4 video recommended.</small>
<button id="submitButton" type="submit">Upload & Analyze Video</button>
</form>

<p id="status"></p>
<pre id="result" hidden></pre>
</main>

<script>
const form = document.getElementById("videoForm");
const statusBox = document.getElementById("status");
const resultBox = document.getElementById("result");
const button = document.getElementById("submitButton");

form.addEventListener("submit", async function(event) {
  event.preventDefault();

  const file = document.getElementById("video").files[0];
  const token = document.getElementById("token").value;

  if (!file) {
    statusBox.textContent = "Please select a video.";
    return;
  }

  if (file.size > 100 * 1024 * 1024) {
    statusBox.textContent = "Video 100 MB se chhoti honi chahiye.";
    return;
  }

  const formData = new FormData();
  formData.append("video", file);

  button.disabled = true;
  resultBox.hidden = true;
  statusBox.textContent =
    "Video upload ho rahi hai. Gemini processing mein kuch samay lag sakta hai...";

  try {
    const response = await fetch("/api/analyze-video", {
      method: "POST",
      headers: {
        "Authorization": "Bearer " + token
      },
      body: formData
    });

    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.error || "Video analysis failed.");
    }

    statusBox.textContent = "✅ Analysis complete!";
    resultBox.textContent = data.analysis;
    resultBox.hidden = false;
  } catch (error) {
    statusBox.textContent = "Error: " + error.message;
  } finally {
    button.disabled = false;
  }
});
</script>
</body>
</html>`;

app.get("/", (req, res) => {
  res.json({
    name: "Jasmeet AI Connect",
    protocol: "MCP",
    status: "online",
    videoUpload: "/upload"
  });
});

app.get("/health", (req, res) => {
  res.json({
    status: "OK",
    gemini: Boolean(gemini),
    accessTokenConfigured: Boolean(process.env.MCP_AUTH_TOKEN)
  });
});

app.get("/upload", (req, res) => {
  res.type("html").send(uploadPage);
});

// Mobile browser video upload and AI analysis.
app.post(
  "/api/analyze-video",
  requireAccessToken,
  upload.single("video"),
  async (req, res) => {
    let geminiFile = null;
    const localPath = req.file?.path;

    try {
      if (!gemini) {
        return res.status(503).json({
          error: "GEMINI_API_KEY is missing in Render."
        });
      }

      if (!req.file) {
        return res.status(400).json({
          error: "Please select a video first."
        });
      }

      const ext = path.extname(req.file.originalname).toLowerCase();
      const mimeType =
        VIDEO_MIME_BY_EXT[ext] ||
        req.file.mimetype;

      geminiFile = await gemini.files.upload({
        file: localPath,
        config: {
          mimeType,
          displayName: path.basename(req.file.originalname).slice(0, 100)
        }
      });

      geminiFile = await waitForVideoProcessing(geminiFile);

      const response = await gemini.models.generateContent({
        model: MODEL,
        contents: createUserContent([
          createPartFromUri(
            geminiFile.uri,
            geminiFile.mimeType || mimeType
          ),
          analysisPrompt
        ]),
        config: {
          temperature: 0.2,
          maxOutputTokens: 6000
        }
      });

      res.json({
        success: true,
        filename: req.file.originalname,
        model: MODEL,
        analysis: response.text || "No analysis text received."
      });
    } catch (error) {
      console.error("Video analysis error:", error);

      if (!res.headersSent) {
        res.status(500).json({
          error: error.message || "Video analysis failed."
        });
      }
    } finally {
      if (geminiFile?.name && gemini) {
        try {
          await gemini.files.delete({
            name: geminiFile.name
          });
        } catch (error) {
          console.error("Gemini file cleanup error:", error.message);
        }
      }

      if (localPath) {
        try {
          await fs.promises.unlink(localPath);
        } catch {}
      }
    }
  }
);

// MCP server tools.
function createMcpServer() {
  const server = new McpServer({
    name: "jasmeet-ai-connect",
    version: "1.0.0"
  });

  server.registerTool(
    "ask_gemini",
    {
      description: "Ask Google Gemini an AI question.",
      inputSchema: {
        question: z.string().min(1).max(10000)
      }
    },
    async ({ question }) => {
      if (!gemini) {
        throw new Error("GEMINI_API_KEY is missing.");
      }

      const result = await gemini.models.generateContent({
        model: MODEL,
        contents: question
      });

      return {
        content: [{
          type: "text",
          text: result.text || "No response received."
        }]
      };
    }
  );

  server.registerTool(
    "analyze_code",
    {
      description: "Analyze and explain source code using Gemini.",
      inputSchema: {
        code: z.string().min(1).max(100000),
        question: z.string().max(10000).default("Explain this code.")
      }
    },
    async ({ code, question }) => {
      if (!gemini) {
        throw new Error("GEMINI_API_KEY is missing.");
      }

      const result = await gemini.models.generateContent({
        model: MODEL,
        contents: question + "\n\nSource code:\n" + code
      });

      return {
        content: [{
          type: "text",
          text: result.text || "No response received."
        }]
      };
    }
  );

  return server;
}

app.post("/mcp", requireAccessToken, async (req, res) => {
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
      res.status(500).json({
        error: "MCP request failed."
      });
    }
  } finally {
    await transport.close();
    await server.close();
  }
});

app.get("/mcp", (req, res) => {
  res.status(405)
    .set("Allow", "POST")
    .send("Use authenticated MCP POST requests.");
});

app.delete("/mcp", (req, res) => {
  res.status(405)
    .set("Allow", "POST")
    .send("Sessions are not supported.");
});

// Friendly upload and request errors.
app.use((error, req, res, next) => {
  console.error("Request error:", error.message);

  if (error instanceof multer.MulterError &&
      error.code === "LIMIT_FILE_SIZE") {
    return res.status(413).json({
      error: "Video size limit is 100 MB."
    });
  }

  res.status(400).json({
    error: error.message || "Request failed."
  });
});

app.listen(PORT, "0.0.0.0", () => {
  console.log("Jasmeet AI Connect running on port " + PORT);
});
