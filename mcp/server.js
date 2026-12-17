

import express from "express";
import cors from "cors";
import multer from "multer";
import fs from "node:fs";
import path from "node:path";
import os from "node:os";
import crypto from "node:crypto";

import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StreamableHTTPServerTransport } from "@modelcontextprotocol/sdk/server/streamableHttp.js";
import { z } from "zod";

const app = express();
const PORT = process.env.PORT || 3000;

app.use(cors());
app.use(express.json({ limit: "20mb" }));

const upload = multer({
  dest: path.join(os.tmpdir(), "jasmeet-uploads"),
  limits: { fileSize: 100 * 1024 * 1024 }
});

app.get("/", (req, res) => {
  res.json({
    name: "Jasmeet AI Connect",
    protocol: "MCP",
    status: "online",
    ai: "Claude",
    tools: "/mcp"
  });
});

app.get("/health", (req, res) => {
  res.json({
    status: "OK",
    mcp: true,
    timestamp: new Date().toISOString()
  });
});

function createMcpServer() {
  const server = new McpServer({
    name: "Jasmeet AI Connect",
    version: "1.0.0"
  });

  server.tool(
    "execute_task",
    "Execute a task requested by Claude on the cloud server.",
    {
      task: z.string().min(1).max(5000)
    },
    async ({ task }) => {
      return {
        content: [
          {
            type: "text",
            text: `Task received successfully: ${task}\nServer: Jasmeet AI Connect\nNote: This tool receives tasks but does not execute arbitrary code.`
          }
        ]
      };
    }
  );

  server.tool(
    "get_server_status",
    "Check Jasmeet AI Connect cloud server status.",
    {},
    async () => ({
      content: [
        {
          type: "text",
          text: JSON.stringify({
            status: "online",
            server: "Jasmeet AI Connect",
            time: new Date().toISOString()
          })
        }
      ]
    })
  );

  server.tool(
    "create_task_id",
    "Create a unique ID for a cloud task.",
    {},
    async () => ({
      content: [
        {
          type: "text",
          text: crypto.randomUUID()
        }
      ]
    })
  );

  return server;
}

app.post("/mcp", async (req, res) => {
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
  res.status(405).send("MCP endpoint requires POST request");
});

app.listen(PORT, "0.0.0.0", () => {
  console.log(`Jasmeet AI Connect running on port ${PORT}`);
});
