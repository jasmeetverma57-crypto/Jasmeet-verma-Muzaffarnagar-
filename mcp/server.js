
import express from "express";
import cors from "cors";
import multer from "multer";
import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import crypto from "node:crypto";

import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StreamableHTTPServerTransport } from "@modelcontextprotocol/sdk/server/streamableHttp.js";
import { z } from "zod";

const app = express();
const PORT = process.env.PORT || 3000;

// Configuration
const MAX_FILE_SIZE = 100 * 1024 * 1024 * 1024; // 100 GB
const uploadDir = path.join(os.tmpdir(), "jasmeet-cloud");

await fs.mkdir(uploadDir, { recursive: true });

app.use(cors());
app.use(express.json({ limit: "20mb" }));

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
    tools: 7,
    uploadLimit: "100 GB",
    authentication: "Disabled"
  });
});

// Health check
app.get("/health", (req, res) => {
  res.json({
    status: "OK",
    mcp: true,
    timestamp: new Date().toISOString()
  });
});

// Direct multipart file upload
// Send POST /upload with multipart field named "file"
app.post("/upload", upload.single("file"), (req, res) => {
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
app.get("/files", (req, res) => {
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

// MCP endpoint without authentication
app.post("/mcp", async (req, res) => {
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
        error: "Configured upload limit is 100 GB. The hosting provider may impose a lower limit."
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
  console.log("Configured upload limit: 100 GB");
  console.log("Authentication: Disabled");
});
