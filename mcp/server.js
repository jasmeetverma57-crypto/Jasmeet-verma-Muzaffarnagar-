import express from "express";
import cors from "cors";
import multer from "multer";
import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import crypto from "node:crypto";
import { execFile } from "node:child_process";
import { promisify } from "node:util";
import ffmpegPath from "ffmpeg-static";

import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StreamableHTTPServerTransport } from "@modelcontextprotocol/sdk/server/streamableHttp.js";
import { z } from "zod";

const app = express();
const PORT = process.env.PORT || 3000;

// Configuration
const MAX_FILE_SIZE = 200 * 1024 * 1024; // 200 MB
const uploadDir = path.join(os.tmpdir(), "jasmeet-cloud");

await fs.mkdir(uploadDir, { recursive: true });

app.use(cors());
// Access: "Authorization: Bearer <token>" header, or "?key=<token>" in the URL.
function requireAccessToken(req, res, next) {
  const expected = process.env.MCP_AUTH_TOKEN || "";
  if (!expected) {
    return res.status(503).json({ error: "MCP_AUTH_TOKEN is not configured in Render." });
  }

  const auth = req.get("authorization") || "";
  let provided = auth.startsWith("Bearer ") ? auth.slice(7) : "";
  if (!provided && typeof req.query.key === "string") {
    provided = req.query.key.replace(/ /g, "+");
  }

  const a = Buffer.from(expected);
  const b = Buffer.from(provided);
  if (a.length !== b.length || !crypto.timingSafeEqual(a, b)) {
    return res.status(401).json({ error: "Invalid access token." });
  }
  next();
}

// ---- Video: frames (see) and speech to text (hear) ----
const run = promisify(execFile);
const ff = args => run(ffmpegPath, ["-hide_banner", "-nostdin", ...args], {
  timeout: 180000,
  maxBuffer: 10 * 1024 * 1024
});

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
    const jpg = path.join(uploadDir, crypto.randomUUID() + ".jpg");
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

async function transcribe(filePath) {
  const key = process.env.GROQ_API_KEY;
  if (!key) throw new Error("GROQ_API_KEY is not set in Render.");
  const info = await probe(filePath);
  if (!info.hasAudio) return "This video has no audio track.";

  const mp3 = path.join(uploadDir, crypto.randomUUID() + ".mp3");
  try {
    await ff(["-i", filePath, "-vn", "-ac", "1", "-ar", "16000", "-b:a", "32k", "-y", mp3]);
    const audio = await fs.readFile(mp3);
    if (audio.length > 24 * 1024 * 1024) throw new Error("Audio is too long for Groq's free tier. Use a shorter video.");

    const form = new FormData();
    form.append("file", new Blob([audio], { type: "audio/mpeg" }), "audio.mp3");
    form.append("model", "whisper-large-v3-turbo");
    form.append("response_format", "verbose_json");

    const r = await fetch("https://api.groq.com/openai/v1/audio/transcriptions", {
      method: "POST",
      headers: { Authorization: "Bearer " + key },
      body: form,
      signal: AbortSignal.timeout(180000)
    });
    if (!r.ok) throw new Error("Groq error " + r.status + ": " + (await r.text()).slice(0, 400));

    const data = await r.json();
    const lines = (data.segments || []).map(
      x => "[" + x.start.toFixed(1) + "s - " + x.end.toFixed(1) + "s] " + x.text.trim()
    );
    return lines.length ? lines.join("\n") : (data.text || "No speech detected.");
  } finally {
    await fs.rm(mp3, { force: true });
  }
}

// Temporary in-memory storage
const files = new Map();
const tasks = new Map();
const results = new Map();

// 100 GB multipart upload configuration
const storage = multer.diskStorage({
  destination: (req, file, cb) => {
    cb(null, uploadDir);
  },

  filename: (req, file, cb) => {
    cb(null, crypto.randomUUID());
  }
});

const upload = multer({
  storage,
  limits: {
    fileSize: MAX_FILE_SIZE,
    files: 1
  }
});

// Home
app.get("/", (req, res) => {
  res.json({
    name: "Jasmeet AI Connect",
    protocol: "MCP",
    status: "online",
    tools: 10,
    uploadLimit: "200 MB",
    authentication: "Token"
  });
});

// Health check
app.get("/health", (req, res) => {
  res.json({
    status: "OK",
    mcp: true,
    accessTokenConfigured: Boolean(process.env.MCP_AUTH_TOKEN),
    hearingConfigured: Boolean(process.env.GROQ_API_KEY),
    timestamp: new Date().toISOString()
  });
});

const uploadPage = `<!doctype html>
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

// Direct multipart file upload
// Send POST /upload with multipart field named "file"
app.get("/upload", (req, res) => {
  res.type("html").send(uploadPage);
});

app.post("/upload", requireAccessToken, upload.single("file"), (req, res) => {
  try {
    if (!req.file) {
      return res.status(400).json({
        error: "No file uploaded. Use multipart field: file"
      });
    }

    const id = crypto.randomUUID();

    files.set(id, {
      id,
      filename: req.file.originalname,
      path: req.file.path,
      size: req.file.size,
      createdAt: new Date().toISOString()
    });

    res.json({
      status: "uploaded",
      fileId: id,
      filename: req.file.originalname,
      sizeBytes: req.file.size,
      sizeGB: (req.file.size / (1024 ** 3)).toFixed(2)
    });
  } catch (error) {
    console.error("Upload error:", error);

    res.status(500).json({
      error: "Upload failed"
    });
  }
});

// List uploaded files
app.get("/files", requireAccessToken, (req, res) => {
  res.json({
    files: Array.from(files.values()).map(file => ({
      id: file.id,
      filename: file.filename,
      size: file.size,
      createdAt: file.createdAt
    }))
  });
});

// MCP server
function createMcpServer() {
  const server = new McpServer({
    name: "Jasmeet AI Connect",
    version: "3.0.0"
  });

  // 1. Listen to command
  server.tool(
    "listen_to_command",
    "Receive a spoken command or speech-to-text transcript.",
    {
      command: z.string().min(1).max(5000)
    },
    async ({ command }) => ({
      content: [{
        type: "text",
        text: JSON.stringify({
          received: true,
          command,
          timestamp: new Date().toISOString()
        })
      }]
    })
  );

  // 2. Execute task
  server.tool(
    "execute_task",
    "Create a cloud task and return its tracking ID.",
    {
      instruction: z.string().min(1).max(5000)
    },
    async ({ instruction }) => {
      const id = crypto.randomUUID();

      const task = {
        id,
        instruction,
        status: "received",
        createdAt: new Date().toISOString()
      };

      tasks.set(id, task);

      return {
        content: [{
          type: "text",
          text: JSON.stringify(task)
        }]
      };
    }
  );

  // 3. Upload small file using base64
  // Large files should use POST /upload instead
  server.tool(
    "upload_file",
    "Upload a small file using base64. For large files use the HTTP /upload endpoint.",
    {
      filename: z.string().min(1).max(200),
      base64Data: z.string().min(1).max(12000000)
    },
    async ({ filename, base64Data }) => {
      const buffer = Buffer.from(base64Data, "base64");

      if (buffer.length > 8 * 1024 * 1024) {
        return {
          content: [{
            type: "text",
            text: "MCP base64 upload limit is 8 MB. Use /upload for larger files."
          }],
          isError: true
        };
      }

      const id = crypto.randomUUID();
      const safeName = path.basename(filename);
      const filePath = path.join(uploadDir, id);

      await fs.writeFile(filePath, buffer);

      files.set(id, {
        id,
        filename: safeName,
        path: filePath,
        size: buffer.length,
        createdAt: new Date().toISOString()
      });

      return {
        content: [{
          type: "text",
          text: JSON.stringify({
            fileId: id,
            filename: safeName,
            size: buffer.length,
            status: "uploaded"
          })
        }]
      };
    }
  );

  // 4. Analyze video metadata
  server.tool(
    "analyze_video",
    "Inspect an uploaded video file and return its metadata.",
    {
      fileId: z.string()
    },
    async ({ fileId }) => {
      const file = files.get(fileId);

      if (!file) {
        return {
          content: [{
            type: "text",
            text: "File not found. Upload it first."
          }],
          isError: true
        };
      }

      return {
        content: [{
          type: "text",
          text: JSON.stringify({
            fileId: file.id,
            filename: file.filename,
            sizeBytes: file.size,
            status: "uploaded",
            note: "Actual AI video analysis is not configured."
          })
        }]
      };
    }
  );

  const fail = text => ({ content: [{ type: "text", text }], isError: true });

  server.tool(
    "list_videos",
    "List the files the user has uploaded, with their fileIds.",
    {},
    async () => ({
      content: [{
        type: "text",
        text: JSON.stringify(Array.from(files.values()).map(({ path: _p, ...f }) => f))
      }]
    })
  );

  server.tool(
    "see_video",
    "Look at an uploaded video: returns still frames as images, spread evenly over the given time range.",
    {
      fileId: z.string(),
      frames: z.number().int().min(1).max(12).default(8),
      startSeconds: z.number().min(0).optional(),
      endSeconds: z.number().min(0).optional()
    },
    async ({ fileId, frames, startSeconds, endSeconds }) => {
      const file = files.get(fileId);
      if (!file) return fail("File not found. Upload it first.");
      try {
        return { content: await extractFrames(file.path, frames, startSeconds, endSeconds) };
      } catch (e) {
        return fail("Could not read frames: " + e.message);
      }
    }
  );

  server.tool(
    "hear_video",
    "Listen to an uploaded video: returns a timestamped speech-to-text transcript of its audio.",
    { fileId: z.string() },
    async ({ fileId }) => {
      const file = files.get(fileId);
      if (!file) return fail("File not found. Upload it first.");
      try {
        return { content: [{ type: "text", text: await transcribe(file.path) }] };
      } catch (e) {
        return fail("Could not transcribe: " + e.message);
      }
    }
  );

  // 5. Get task status
  server.tool(
    "get_task_status",
    "Get the status of a cloud task.",
    {
      taskId: z.string()
    },
    async ({ taskId }) => {
      const task = tasks.get(taskId);

      return {
        content: [{
          type: "text",
          text: task
            ? JSON.stringify(task)
            : "Task not found."
        }]
      };
    }
  );

  // 6. Save result
  server.tool(
    "save_result",
    "Save a task result in server memory.",
    {
      taskId: z.string(),
      result: z.string().max(10000)
    },
    async ({ taskId, result }) => {
      const saved = {
        taskId,
        result,
        savedAt: new Date().toISOString()
      };

      results.set(taskId, saved);

      return {
        content: [{
          type: "text",
          text: JSON.stringify({
            status: "saved",
            taskId
          })
        }]
      };
    }
  );

  // 7. Run cloud workflow
  server.tool(
    "run_cloud_workflow",
    "Create a cloud workflow task and return its tracking ID.",
    {
      instruction: z.string().min(1).max(5000)
    },
    async ({ instruction }) => {
      const id = crypto.randomUUID();

      const task = {
        id,
        instruction,
        status: "received",
        workflow: true,
        createdAt: new Date().toISOString()
      };

      tasks.set(id, task);

      return {
        content: [{
          type: "text",
          text: JSON.stringify({
            workflowId: id,
            status: "received",
            instruction,
            message: "Workflow task created. Execution engine is not configured."
          })
        }]
      };
    }
  );

  return server;
}

app.post("/mcp", requireAccessToken, express.json({ limit: "20mb" }), async (req, res) => {
  let server;
  let transport;

  try {
    server = createMcpServer();

    transport = new StreamableHTTPServerTransport({
      sessionIdGenerator: undefined
    });

    res.on("close", () => {
      transport.close();
      server.close();
    });

    await server.connect(transport);
    await transport.handleRequest(req, res, req.body);
  } catch (error) {
    console.error("MCP error:", error);

    if (!res.headersSent) {
      res.status(500).json({
        error: "MCP request failed"
      });
    }
  }
});

app.get("/mcp", (req, res) => {
  res.status(405).send("MCP requires POST requests.");
});

// Upload errors
app.use((error, req, res, next) => {
  if (error instanceof multer.MulterError) {
    if (error.code === "LIMIT_FILE_SIZE") {
      return res.status(413).json({
        error: "Upload limit is 200 MB."
      });
    }

    return res.status(400).json({
      error: error.message
    });
  }

  console.error(error);

  res.status(500).json({
    error: "Server error"
  });
});

// Start server
app.listen(PORT, "0.0.0.0", () => {
  console.log("Jasmeet AI Connect running on port " + PORT);
  console.log("MCP endpoint: /mcp");
  console.log("Upload endpoint: /upload");
  console.log("Configured upload limit: 200 MB");
  console.log("Authentication: token");
});
