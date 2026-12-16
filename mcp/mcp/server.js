
import express from "express";

const app = express();
app.use(express.json({ limit: "2mb" }));

const PORT = process.env.PORT || 3000;
const API_KEY = process.env.ANTHROPIC_API_KEY;

app.get("/", (req, res) => {
  res.json({
    project: "Jasmeet Verma AI Connect",
    creator: "Jasmeet Verma",
    status: "Backend running",
    features: ["Claude AI", "Code Analysis", "AI Chat"]
  });
});

app.get("/health", (req, res) => {
  res.json({ status: "OK" });
});

app.post("/api/ask", async (req, res) => {
  try {
    if (!API_KEY) {
      return res.status(500).json({
        error: "Claude API key is not configured."
      });
    }

    const { question, code } = req.body;

    if (!question || typeof question !== "string") {
      return res.status(400).json({
        error: "Please provide a question."
      });
    }

    const prompt = `
You are Jasmeet Verma AI Connect.
Help users understand and analyze code.

Question:
${question}

Code:
${typeof code === "string" ? code.slice(0, 30000) : "No code provided"}

Give a clear and beginner-friendly answer.
`;

    const response = await fetch(
      "https://api.anthropic.com/v1/messages",
      {
        method: "POST",
        headers: {
          "content-type": "application/json",
          "x-api-key": API_KEY,
          "anthropic-version": "2023-06-01"
        },
        body: JSON.stringify({
          model: "claude-sonnet-5-5",
          max_tokens: 1500,
          messages: [
            { role: "user", content: prompt }
          ]
        })
      }
    );

    const data = await response.json();

    if (!response.ok) {
      return res.status(response.status).json({
        error: data.error?.message || "Claude API error"
      });
    }

    const answer = data.content
      ?.filter(item => item.type === "text")
      .map(item => item.text)
      .join("\n");

    res.json({
      success: true,
      answer
    });

  } catch (error) {
    res.status(500).json({
      error: "Backend request failed."
    });
  }
});

app.listen(PORT, () => {
  console.log(`AI Backend running on port ${PORT}`);
});
          
