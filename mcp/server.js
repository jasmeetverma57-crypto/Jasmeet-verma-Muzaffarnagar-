
import express from "express";
import cors from "cors";
import { GoogleGenAI } from "@google/genai";
import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StreamableHTTPServerTransport } from "@modelcontextprotocol/sdk/server/streamableHttp.js";
import { z } from "zod";

const app = express();
const PORT = process.env.PORT || 3000;

app.use(cors());
app.use(express.json({ limit: "2mb" }));

const gemini = process.env.GEMINI_API_KEY
  ? new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY })
  : null;

app.get("/", (req, res) => {
  res.json({
    name: "Jasmeet AI Connect",
    protocol: "MCP",
    status: "online"
  });
});

app.get("/health", (req, res) => {
  res.json({ status: "OK", gemini: Boolean(gemini) });
});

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
        model: process.env.GEMINI_MODEL || "gemini-2.5-flash",
        contents: question
      });

      return {
        content: [
          {
            type: "text",
            text: result.text || "No response received."
          }
        ]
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
        model: process.env.GEMINI_MODEL || "gemini-2.5-flash",
        contents: `${question}\n\nSource code:\n${code}`
      });

      return {
        content: [
          {
            type: "text",
            text: result.text || "No response received."
          }
        ]
      };
    }
  );

  return server;
}

app.post("/mcp", async (req, res) => {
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
  res.status(405).set("Allow", "POST").send("Use MCP POST requests.");
});

app.delete("/mcp", (req, res) => {
  res.status(405).set("Allow", "POST").send("Sessions are not supported.");
});

app.listen(PORT, "0.0.0.0", () => {
  console.log(`Jasmeet AI Connect MCP running on ${PORT}`);
});
