/* Hosted AI client for GitHub Pages.
   Uses Pollinations' public, keyless Classic text endpoint.
   No browser model download, WebGPU, API key, or user account is required. */
(() => {
  "use strict";

  const ENDPOINT = "https://text.pollinations.ai/openai";
  const MODEL = "openai";
  let activeRequests = 0;

  async function generate({conversation = [], context = "", webResults = [], onProgress = () => {}} = {}) {
    const history = Array.isArray(conversation) ? conversation.filter(item =>
      item && (item.role === "user" || item.role === "assistant") && typeof item.content === "string"
    ).slice(-12).map(item => ({ role: item.role, content: item.content.slice(0, 5000) })) : [];

    if (!history.some(item => item.role === "user")) return "What would you like to work on?";
    if (activeRequests) throw new Error("A reply is already being generated. Please wait for it to finish.");

    const research = Array.isArray(webResults) && webResults.length
      ? "Research results (use only when relevant and cite their URLs):\n" +
        webResults.slice(0, 6).map(item =>
          "- " + String(item.title || "Source").slice(0, 180) +
          " — " + String(item.url || "").slice(0, 500) +
          "\n" + String(item.snippet || "").slice(0, 900)
        ).join("\n")
      : "";

    const system = [
      "You are CodeMind AI, a helpful coding-focused assistant.",
      "Be accurate, direct, and practical. Never invent facts, IDs, APIs, citations, or completed actions.",
      "For coding, give working code, check edge cases, and state uncertainty clearly.",
      "Use Markdown. Do not claim you ran code or accessed a repository unless that actually happened.",
      context ? "User preferences and project context:\n" + String(context).slice(0, 7000) : "",
      research
    ].filter(Boolean).join("\n\n");

    activeRequests++;
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 90000);
    try {
      onProgress("Connecting to hosted AI…");
      const response = await fetch(ENDPOINT, {
        method: "POST",
        mode: "cors",
        credentials: "omit",
        headers: { "Content-Type": "application/json", "Accept": "application/json" },
        body: JSON.stringify({
          model: MODEL,
          messages: [{ role: "system", content: system }, ...history],
          private: true,
          temperature: 0.55,
          max_tokens: 1400
        }),
        signal: controller.signal
      });

      const raw = await response.text();
      let data = null;
      try { data = JSON.parse(raw); } catch { /* Classic endpoint may return plain text. */ }
      if (!response.ok) {
        const detail = data?.error?.message || data?.error || data?.message || raw.slice(0, 240);
        throw new Error("Hosted AI returned HTTP " + response.status + (detail ? ": " + String(detail) : "."));
      }
      const answer = typeof data === "string" ? data :
        data?.choices?.[0]?.message?.content || data?.reply || data?.text || raw;
      if (typeof answer !== "string" || !answer.trim()) {
        throw new Error("The hosted AI returned an empty response. Please try again.");
      }
      onProgress("Reply received.");
      return answer.trim();
    } catch (error) {
      if (error.name === "AbortError") throw new Error("The hosted AI took too long to respond. Please try again.");
      if (error instanceof TypeError) {
        throw new Error("Could not reach the free hosted AI service. It may be temporarily unavailable or blocking requests. Please try again later.");
      }
      throw error;
    } finally {
      clearTimeout(timeout);
      activeRequests = Math.max(0, activeRequests - 1);
    }
  }

  window.CodeMindHostedModel = Object.freeze({
    generate,
    getActiveModel: () => "Hosted AI (Pollinations)"
  });
})();
