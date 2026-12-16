
import express from "express";
import cors from "cors";
import Anthropic from "@anthropic-ai/sdk";

const app = express();

const PORT = process.env.PORT || 3000;
const API_KEY = process.env.ANTHROPIC_API_KEY;
const MODEL = process.env.CLAUDE_MODEL || "claude-sonnet-5";

// Security and middleware
app.disable("x-powered-by");

app.use(cors({
  origin: process.env.ALLOWED_ORIGIN || "*"
}));

app.use(express.json({
  limit: "2mb"
}));

// Claude client
const claude = API_KEY
  ? new Anthropic({ apiKey: API_KEY })
  : null;

// Home route
app.get("/", (req, res) => {
  res.json({
    project: "Jasmeet AI Connect",
    creator: "Jasmeet Verma",
    version: "1.0.0",
    status: "Backend online",
    features: [
      "Claude AI Chat",
      "Code Analysis",
      "Code Explanation",
      "AI Assistance"
    ]
  });
});

// Health check
app.get("/health", (req, res) => {
  res.json({
    status: "OK",
    timestamp: new Date().toISOString()
  });
});

// Claude AI chat and code analysis
app.post("/api/ask", async (req, res) => {
  try {
    if (!claude) {
      return res.status(503).json({
        success: false,
        error: "Claude API key is not configured."
      });
    }

    const { question, code } = req.body || {};

    if (
      typeof question !== "string" ||
      question.trim().length === 0
    ) {
      return res.status(400).json({
        success: false,
        error: "Please provide a question."
      });
    }

    if (question.length > 10000) {
      return res.status(413).json({
        success: false,
        error: "Question is too long."
      });
    }

    if (code !== undefined && typeof code !== "string") {
      return res.status(400).json({
        success: false,
        error: "Code must be text."
      });
    }

    if (code && code.length > 100000) {
      return res.status(413).json({
        success: false,
        error: "Code is too large."
      });
    }

    const prompt = `
You are Jasmeet AI Connect, an expert AI coding assistant.

Help the user with clear, accurate and practical answers.

USER QUESTION:
${question}

SOURCE CODE:
${code || "No source code provided."}

Explain problems and provide corrected code when requested.
Never claim that you executed code unless you actually did.
`;

    const response = await claude.messages.create({
      model: MODEL,
      max_tokens: 3000,
      messages: [
        {
          role: "user",
          content: prompt
        }
      ]
    });

    const answer = response.content
      .filter(block => block.type === "text")
      .map(block => block.text)
      .join("\n");

    return res.json({
      success: true,
      answer,
      model: MODEL
    });

  } catch (error) {
    console.error("AI request failed:", error);

    return res.status(500).json({
      success: false,
      error: "AI request failed. Please try again."
    });
  }
});

// Unknown routes
app.use((req, res) => {
  res.status(404).json({
    success: false,
    error: "Route not found."
  });
});

// Start server
app.listen(PORT, "0.0.0.0", () => {
  console.log(`Jasmeet AI Connect running on port ${PORT}`);
});
