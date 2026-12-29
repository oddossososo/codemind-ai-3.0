/* CodeMind hosted inference with anonymous provider failover.
   No model downloads, API keys, accounts, or personal server required.
   Public free endpoints can change or impose shared limits. */
(() => {
  "use strict";

  const PROVIDERS = [
    {
      name: "GrexLabs",
      endpoint: "https://www.grexlabs.in/api/v1/chat/completions",
      model: "auto:free"
    },
    {
      name: "LLM7",
      endpoint: "https://api.llm7.io/v1/chat/completions",
      model: "gpt-oss:20b"
    },
    {
      name: "Kilo Gateway",
      endpoint: "https://api.kilo.ai/api/gateway/chat/completions",
      model: "nvidia/nemotron-3.5-super-vl:free",
      extra: { reasoning: { enabled: false } }
    }
  ];

  let activeRequests = 0;
  let preferredProvider = 0;

  async function callProvider(provider, messages, signal) {
    const response = await fetch(provider.endpoint, {
      method: "POST",
      mode: "cors",
      credentials: "omit",
      headers: { "Content-Type": "application/json", "Accept": "application/json" },
      body: JSON.stringify({
        model: provider.model,
        messages,
        temperature: 0.55,
        max_tokens: 1800,
        stream: false,
        ...(provider.extra || {})
      }),
      signal
    });

    const raw = await response.text();
    let data;
    try { data = JSON.parse(raw); } catch { data = null; }

    if (!response.ok) {
      const detail = data?.error?.message || data?.error || data?.message || raw.slice(0, 180);
      throw new Error("HTTP " + response.status + (detail ? " — " + String(detail) : ""));
    }

    const answer = data?.choices?.[0]?.message?.content ||
      data?.choices?.[0]?.text || data?.reply || data?.text ||
      (typeof data === "string" ? data : "");
    if (typeof answer !== "string" || !answer.trim()) {
      throw new Error("Provider returned an empty answer.");
    }
    return answer.trim();
  }

  async function generate({conversation = [], context = "", webResults = [], onProgress = () => {}} = {}) {
    const history = Array.isArray(conversation)
      ? conversation.filter(item =>
          item && (item.role === "user" || item.role === "assistant") &&
          typeof item.content === "string"
        ).slice(-12).map(item => ({ role: item.role, content: item.content.slice(0, 5000) }))
      : [];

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
    const timeout = setTimeout(() => controller.abort(), 35000);
    const failures = [];

    try {
      const messages = [{ role: "system", content: system }, ...history];
      for (let offset = 0; offset < PROVIDERS.length; offset++) {
        const index = (preferredProvider + offset) % PROVIDERS.length;
        const provider = PROVIDERS[index];
        try {
          onProgress("Connecting to " + provider.name + "…");
          const answer = await callProvider(provider, messages, controller.signal);
          preferredProvider = index;
          onProgress("Reply received from " + provider.name + ".");
          return answer;
        } catch (error) {
          failures.push(provider.name + ": " + (error.message || "request failed"));
          if (error.name === "AbortError") break;
        }
      }
      throw new Error(
        "All free AI providers are unavailable right now. " +
        failures.join(" | ") +
        ". Please try again in a little while."
      );
    } catch (error) {
      if (error.name === "AbortError") {
        throw new Error("The AI providers took too long to respond. Please try again.");
      }
      throw error;
    } finally {
      clearTimeout(timeout);
      activeRequests = Math.max(0, activeRequests - 1);
    }
  }

  window.CodeMindHostedModel = Object.freeze({
    generate,
    getActiveModel: () => "Hosted AI (automatic provider failover)"
  });
})();
