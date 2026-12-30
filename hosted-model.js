/* CodeMind AI — Cloudflare-hosted original model adapter.
   Model weights stay on the server; the browser sends text only. If the
   inference service/checkpoint is not ready yet, use the small local prototype. */
(() => {
  "use strict";
  const API = "https://codemind-ai-api.codemind-ai.workers.dev/web/chat/completions";

  function detectLanguage(text) {
    const value = String(text || "");
    if (/[\\u3040-\\u30ff]/.test(value)) return "Japanese";
    if (/[\\u4e00-\\u9fff]/.test(value)) return "Chinese";
    if (/[\\uac00-\\ud7af]/.test(value)) return "Korean";
    if (/[\\u0400-\\u04ff]/.test(value)) return "Russian";
    if (/[\\u0600-\\u06ff]/.test(value)) return "Arabic";
    return "English";
  }

  function fallback(options, reason) {
    if (!window.CodeMindLocalAI || typeof window.CodeMindLocalAI.generate !== "function") {
      throw new Error("CodeMind's local fallback did not load. " + reason);
    }
    options.onProgress?.("Cloudflare inference is not ready; using CodeMind's lightweight browser prototype.");
    return window.CodeMindLocalAI.generate(options);
  }

  async function generate(options = {}) {
    const conversation = Array.isArray(options.conversation) ? options.conversation : [];
    const context = [options.context, ...(Array.isArray(options.webResults) ? options.webResults.map(item =>
      [item.title, item.snippet, item.url].filter(Boolean).join(" — ")
    ) : [])].filter(Boolean).join("\\n\\n");
    const messages = [];
    if (context) messages.push({ role: "system", content: context.slice(0, 7000) });
    messages.push(...conversation.slice(-12).map(item => ({
      role: item.role,
      content: String(item.content || "").slice(0, 9000)
    })));
    if (!messages.some(item => item.role === "user")) {
      return fallback(options, "No user message was supplied.");
    }
    options.onProgress?.("Sending your prompt to CodeMind on Cloudflare…");
    let response;
    try {
      response = await fetch(API, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model: options.model || "codemind-spark",
          messages,
          max_tokens: 128
        })
      });
    } catch (error) {
      return fallback(options, "Cloudflare could not be reached: " + String(error?.message || error));
    }
    let payload = {};
    try { payload = await response.json(); } catch {}
    if (response.ok) {
      const answer = payload.choices?.[0]?.message?.content;
      if (typeof answer === "string" && answer.trim()) return answer.trim();
      throw new Error("Cloudflare returned an empty CodeMind response.");
    }
    if (response.status === 404 || response.status === 503) {
      const reason = payload.error?.message || payload.error || "The selected model weights are not deployed yet.";
      return fallback(options, String(reason));
    }
    const message = typeof payload.error === "string"
      ? payload.error
      : payload.error?.message || "Cloudflare inference returned HTTP " + response.status;
    throw new Error(message);
  }

  window.CodeMindHostedModel = Object.freeze({
    generate,
    detectLanguage,
    getActiveModel: () => "CodeMind Cloudflare inference (local prototype fallback)"
  });
})();
