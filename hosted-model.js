/* CodeMind AI hosted chat through its Cloudflare Worker API.
   The browser calls one same-origin-allowlisted endpoint; the Worker handles
   free-provider failover server-side, avoiding browser CORS restrictions. */
(() => {
  "use strict";

  const API_URL = "https://codemind-ai-api.codemind-ai.workers.dev/";
  let activeRequests = 0;

  async function generate({conversation = [], context = "", webResults = [], onProgress = () => {}} = {}) {
    const history = Array.isArray(conversation)
      ? conversation.filter(item =>
          item && (item.role === "user" || item.role === "assistant") &&
          typeof item.content === "string"
        ).slice(-12).map(item => ({ role: item.role, content: item.content.slice(0, 5000) }))
      : [];

    if (!history.some(item => item.role === "user")) return "What would you like to work on?";
    if (activeRequests) throw new Error("A reply is already being generated. Please wait for it to finish.");

    let searchResults = [];
    try {
      onProgress("Searching Google…");
      const searchResponse = await fetch(API_URL, {
        method: "POST", mode: "cors", credentials: "omit",
        headers: { "Content-Type": "application/json", "Accept": "application/json" },
        body: JSON.stringify({ action: "search", query: /geometry dash|\bgd\b/i.test(history[history.length - 1].content)
          ? history[history.length - 1].content.slice(0, 180) + " (site:gdbrowser.com OR site:geometrydash.wiki.gg)"
          : history[history.length - 1].content.slice(0, 240) }),
        signal: AbortSignal.timeout(12000)
      });
      if (searchResponse.ok) {
        const searchData = await searchResponse.json();
        if (Array.isArray(searchData.results)) searchResults = searchData.results.slice(0, 8);
      }
    } catch (error) {
      onProgress("Google search unavailable; answering without live search.");
    }
    const combinedResults = [...(Array.isArray(webResults) ? webResults : []), ...searchResults];

    const research = combinedResults.length
      ? "Research results (use only when relevant and cite their URLs):\n" +
        combinedResults.slice(0, 8).map(item =>
          "- " + String(item.title || "Source").slice(0, 180) +
          " — " + String(item.url || "").slice(0, 500) +
          "\n" + String(item.snippet || "").slice(0, 900)
        ).join("\n")
      : "";


    const system = [
      "You are CodeMind AI, a helpful coding-focused assistant.",
      "Be accurate, direct, and practical. Never invent facts, IDs, APIs, citations, or completed actions.",
      "For coding, give working code, check edge cases, and state uncertainty clearly.",
      "Use the supplied Google Search results as live research. Cite the exact result URLs for factual claims. If Google returns no usable results, say live search was unavailable; never pretend you searched.",
      "For Geometry Dash level-name-to-ID questions, use Google results from both GDBrowser and geometrydash.wiki.gg when available. GDBrowser must confirm that the exact level ID resolves and the creator matches. The Wiki is supporting context only and confirms an ID only if that exact numeric ID appears in retrieved page text. Never invent IDs; label uncertain matches as possible matches.",
      "Use Markdown. Do not claim you ran code or accessed a repository unless that actually happened.",
      context ? "User preferences and project context:\n" + String(context).slice(0, 7000) : "",
      research
    ].filter(Boolean).join("\n\n");

    activeRequests++;
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 30000);

    try {
      onProgress("Connecting to CodeMind's Cloudflare API…");
      const response = await fetch(API_URL, {
        method: "POST",
        mode: "cors",
        credentials: "omit",
        headers: { "Content-Type": "application/json", "Accept": "application/json" },
        body: JSON.stringify({
          messages: [{ role: "system", content: system }, ...history],
          max_tokens: 1500
        }),
        signal: controller.signal
      });

      const raw = await response.text();
      let data;
      try { data = JSON.parse(raw); } catch { data = null; }

      if (!response.ok) {
        const detail = data?.error || data?.message || raw.slice(0, 240);
        throw new Error("Cloud AI request failed (HTTP " + response.status + ")" +
          (detail ? ": " + String(detail) : ""));
      }

      const answer = data?.choices?.[0]?.message?.content;
      if (typeof answer !== "string" || !answer.trim()) {
        throw new Error("The Cloudflare API returned an empty answer.");
      }

      onProgress("Reply received" + (data.provider ? " from " + data.provider : "") + ".");
      return answer.trim();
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
    getActiveModel: () => "Cloudflare Workers AI · Llama 3.1 8B FP8"
  });
})();
