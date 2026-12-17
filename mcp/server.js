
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

app.use(cors());
// Only requests with the correct MCP_AUTH_TOKEN can use /mcp.
function requireAccessToken(req, res, next) {
  const expected = process.env.MCP_AUTH_TOKEN || "";
  if (!expected) {
    return res.status(503).json({ error: "MCP_AUTH_TOKEN is not configured in Render." });
  }

  const auth = req.get("authorization") || "";
  const provided = auth.startsWith("Bearer ") ? auth.slice(7) : "";
  const a = Buffer.from(expected);
  const b = Buffer.from(provided);

  if (a.length !== b.length || !crypto.timingSafeEqual(a, b)) {
    return res.status(401).json({ error: "Invalid access token." });
  }

  next();
}

const uploadDir = path.join(os.tmpdir(), "jasmeet-cloud");
await fs.mkdir(uploadDir, { recursive: true });

const files = new Map();
const tasks = new Map();
const results = new Map();

app.get("/", (req, res) => {
  res.json({
    name: "Jasmeet AI Connect",
    protocol: "MCP",
    status: "online",
    tools: 7
  });
});

app.get("/health", (req, res) => {
  res.json({
    status: "OK",
    mcp: true,
    accessTokenConfigured: Boolean(process.env.MCP_AUTH_TOKEN),
    timestamp: new Date().toISOString()
  });
});

function createMcpServer() {
  const server = new McpServer({
    name: "Jasmeet AI Connect",
    version: "2.0.0"
  });

  server.tool(
    "listen_to_command",
    "Receive a spoken command as text or a speech-to-text transcript.",
    {
      command: z.string().min(1).max(5000)
    },
    async ({ command }) => ({
      content: [{
        type: "text",
        text: JSON.stringify({
          received: true,
          command
        })
      }]
    })
  );

  server.tool(
    "execute_task",
    "Create and track a cloud task from Claude's instruction.",
    {
      instruction: z.string().min(1).max(5000)
    },
    async ({ instruction }) => {
      const id = crypto.randomUUID();

      tasks.set(id, {
        id,
        instruction,
        status: "received",
        createdAt: new Date().toISOString()
      });

      return {
        content: [{
          type: "text",
          text: JSON.stringify({
            taskId: id,
            status: "received",
            instruction
          })
        }]
      };
    }
  );

  server.tool(
    "upload_file",
    "Upload a small file to the cloud server using base64 data.",
    {
      filename: z.string().min(1).max(200),
      base64Data: z.string().min(1).max(12000000)
    },
    async ({ filename, base64Data }) => {
      const id = crypto.randomUUID();
      const safeName = path.basename(filename);
      const buffer = Buffer.from(base64Data, "base64");

      if (buffer.length > 8 * 1024 * 1024) {
        return {
          content: [{
            type: "text",
            text: "File too large. Maximum 8 MB."
          }],
          isError: true
        };
      }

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
            filename: file.filename,
            sizeBytes: file.size,
            status: "uploaded",
            note: "Actual AI video analysis is not configured yet."
          })
        }]
      };
    }
  );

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

  server.tool(
    "save_result",
    "Save the result of a task in server memory.",
    {
      taskId: z.string(),
      result: z.string().max(10000)
    },
    async ({ taskId, result }) => {
      results.set(taskId, {
        taskId,
        result,
        savedAt: new Date().toISOString()
      });

      return {
        content: [{
          type: "text",
          text: "Result saved successfully."
        }]
      };
    }
  );

  server.tool(
    "run_cloud_workflow",
    "Create a cloud workflow task and return its tracking ID.",
    {
      instruction: z.string().min(1).max(5000)
    },
    async ({ instruction }) => {
      const id = crypto.randomUUID();

      tasks.set(id, {
        id,
        instruction,
        status: "received",
        workflow: true,
        createdAt: new Date().toISOString()
      });

      return {
        content: [{
          type: "text",
          text: JSON.stringify({
            workflowId: id,
            status: "received",
            instruction,
            message: "Task recorded. Workflow execution logic must be configured."
          })
        }]
      };
    }
  );

  return server;
}

app.post("/mcp", requireAccessToken, express.json({ limit: "20mb" }), async (req, res) => {
  try {
    const server = createMcpServer();

    const transport = new StreamableHTTPServerTransport({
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

app.listen(PORT, "0.0.0.0", () => {
  console.log("Jasmeet AI Connect running on port " + PORT);
});
