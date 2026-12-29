/* CodeMind AI hosted chat through its Cloudflare Worker API.
   Language is detected from the latest user message; the model is asked to
   reply in that language unless the user explicitly requests another one. */
(() => {
  "use strict";
  const API_URL = "https://codemind-ai-api.codemind-ai.workers.dev/";
  let activeRequests = 0;

  function detectLanguage(text) {
    const value = String(text || "");
    if (/[\u3040-\u30ff]/.test(value)) return "Japanese";
    if (/[\u4e00-\u9fff]/.test(value)) return "Chinese";
    if (/[\uac00-\ud7af]/.test(value)) return "Korean";
    if (/[\u0400-\u04ff]/.test(value)) return "Russian";
    if (/[\u0600-\u06ff]/.test(value)) return "Arabic";
    if (/[\u0e00-\u0e7f]/.test(value)) return "Thai";
    if (/[\u0900-\u097f]/.test(value)) return "Hindi";
    const sample = " " + value.toLowerCase().replace(/[^a-zà-ÿ\s]/g, " ") + " ";
    const scores = {
      Spanish: /\b(el|la|los|las|que|de|del|una|un|para|con|hola|gracias)\b/g,
      French: /\b(le|la|les|des|une|un|est|que|pour|avec|bonjour|merci)\b/g,
      German: /\b(der|die|das|und|ist|ein|eine|nicht|mit|für|hallo|danke)\b/g,
      Portuguese: /\b(o|a|os|as|uma|um|não|que|para|com|olá|obrigado)\b/g,
      Italian: /\b(il|lo|gli|una|uno|che|per|con|ciao|grazie)\b/g,
      Dutch: /\b(de|het|een|en|van|niet|voor|met|hallo|bedankt)\b/g
    };
    let best = "English", bestScore = 0;
    for (const [language, pattern] of Object.entries(scores)) {
      const score = (sample.match(pattern) || []).length;
      if (score > bestScore) { best = language; bestScore = score; }
    }
    if (bestScore) return best;
    const locale = (navigator.language || "en").toLowerCase().split("-")[0];
    const names = { en:"English", es:"Spanish", fr:"French", de:"German", pt:"Portuguese",
      it:"Italian", nl:"Dutch", ja:"Japanese", zh:"Chinese", ko:"Korean", ru:"Russian",
      ar:"Arabic", hi:"Hindi", th:"Thai" };
    return names[locale] || "English";
  }

  async function generate({conversation = [], context = "", webResults = [], onProgress = () => {}} = {}) {
    const history = Array.isArray(conversation)
      ? conversation.filter(item => item && (item.role === "user" || item.role === "assistant") &&
          typeof item.content === "string")
        .slice(-12).map(item => ({ role: item.role, content: item.content.slice(0, 5000) }))
      : [];
    if (!history.some(item => item.role === "user")) return "What would you like to work on?";
    if (activeRequests) throw new Error("A reply is already being generated. Please wait for it to finish.");

    const latestUser = [...history].reverse().find(item => item.role === "user");
    const language = detectLanguage(latestUser.content);
    let searchResults = [];
    try {
      onProgress("Searching Google…");
      const searchResponse = await fetch(API_URL, {
        method: "POST", mode: "cors", credentials: "omit",
        headers: { "Content-Type": "application/json", "Accept": "application/json" },
        body: JSON.stringify({ action: "search", query: /geometry dash|\bgd\b/i.test(latestUser.content)
          ? latestUser.content.slice(0, 180) + " (site:gdbrowser.com OR site:geometrydash.wiki.gg)"
          : latestUser.content.slice(0, 240) }),
        signal: AbortSignal.timeout(12000)
      });
      if (searchResponse.ok) {
        const searchData = await searchResponse.json();
        if (Array.isArray(searchData.results)) searchResults = searchData.results.slice(0, 8);
      }
    } catch { onProgress("Google search unavailable; answering without live search."); }
    const combinedResults = [...(Array.isArray(webResults) ? webResults : []), ...searchResults];
    const research = combinedResults.length
      ? "Research results (use only when relevant and cite their URLs):\n" +
        combinedResults.slice(0, 8).map(item => "- " + String(item.title || "Source").slice(0, 180) +
          " — " + String(item.url || "").slice(0, 500) + "\n" + String(item.snippet || "").slice(0, 900)).join("\n")
      : "";
    const system = [
      "You are CodeMind AI, a helpful coding-focused assistant.",
      "Be accurate, direct, and practical. Never invent facts, IDs, APIs, citations, or completed actions.",
      "For coding, give working code, check edge cases, and state uncertainty clearly.",
      "Automatically reply in " + language + ", the language detected from the latest user message, unless the user explicitly requests a different language.",
      "If language detection is uncertain, follow the user's language and the browser locale as a fallback.",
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
        method: "POST", mode: "cors", credentials: "omit",
        headers: { "Content-Type": "application/json", "Accept": "application/json" },
        body: JSON.stringify({ messages: [{ role: "system", content: system }, ...history], max_tokens: 1500 }),
        signal: controller.signal
      });
      const raw = await response.text();
      let data;
      try { data = JSON.parse(raw); } catch { data = null; }
      if (!response.ok) {
        const detail = data?.error || data?.message || raw.slice(0, 240);
        throw new Error("Cloud AI request failed (HTTP " + response.status + ")" + (detail ? ": " + String(detail) : ""));
      }
      const answer = data?.choices?.[0]?.message?.content;
      if (typeof answer !== "string" || !answer.trim()) throw new Error("The Cloudflare API returned an empty answer.");
      onProgress("Reply received" + (data.provider ? " from " + data.provider : "") + ".");
      return answer.trim();
    } catch (error) {
      if (error.name === "AbortError") throw new Error("The AI providers took too long to respond. Please try again.");
      throw error;
    } finally {
      clearTimeout(timeout);
      activeRequests = Math.max(0, activeRequests - 1);
    }
  }

  window.CodeMindHostedModel = Object.freeze({
    generate,
    detectLanguage,
    getActiveModel: () => "Cloudflare Workers AI · Llama 3.1 8B FP8"
  });
})();
