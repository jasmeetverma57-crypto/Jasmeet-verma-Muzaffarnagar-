
import express from "express";
import cors from "cors";
import { GoogleGenAI } from "@google/genai";

const app = express();

const PORT = process.env.PORT || 3000;
const MODEL = process.env.GEMINI_MODEL || "gemini-3.8-flash";

const ai = process.env.GEMINI_API_KEY
  ? new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY })
  : null;

app.disable("x-powered-by");

app.use(cors());
app.use(express.json({ limit: "2mb" }));

// Home
app.get("/", (req, res) => {
  res.json({
    project: "Jasmeet AI Connect",
    creator: "Jasmeet Verma",
    ai: "Google Gemini",
    status: "Online"
  });
});

// Health check
app.get("/health", (req, res) => {
  res.json({
    status: "OK",
    aiConfigured: Boolean(ai),
    timestamp: new Date().toISOString()
  });
});

// Gemini AI chat and code analysis
app.post("/api/ask", async (req, res) => {
  try {
    if (!ai) {
      return res.status(503).json({
        success: false,
        error: "GEMINI_API_KEY is not configured."
      });
    }

    const { question, code } = req.body || {};

    if (
      typeof question !== "string" ||
      !question.trim() ||
      question.length > 10000
    ) {
      return res.status(400).json({
        success: false,
        error: "Provide a valid question (maximum 10000 characters)."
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

Help the user with accurate, clear and practical answers.

USER QUESTION:
${question}

SOURCE CODE:
${code || "No source code provided."}

Explain errors and provide corrected code when requested.
Never claim you executed code unless you actually did.
`;

    const response = await ai.models.generateContent({
      model: MODEL,
      contents: prompt
    });

    return res.json({
      success: true,
      answer: response.text || "No text response received.",
      model: MODEL,
      provider: "Google Gemini"
    });

  } catch (error) {
    console.error("Gemini request failed:", error);

    return res.status(500).json({
      success: false,
      error: "Gemini request failed. Check API configuration and logs."
    });
  }
});

// 404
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
      
