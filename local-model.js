/* Dedicated local model bootstrap. This file is intentionally independent
   from the offline Q&A helper so a helper error cannot disable model setup. */
(() => {
  "use strict";
  let engine = null;
  let loading = null;
  let activeModel = "";
  const candidates = ["Qwen3-1.7B-q4f16_1-MLC", "Qwen3-0.6B-q4f16_1-MLC"];

  async function getEngine(onProgress = () => {}) {
    if (engine) return engine;
    if (!navigator.gpu) throw new Error("WebGPU is unavailable in this browser/device. Try a recent Chrome browser with WebGPU support.");
    if (!loading) {
      loading = (async () => {
        onProgress("Loading local model runtime…");
        const webllm = await import("https://esm.run/@mlc-ai/web-llm");
        let lastError;
        for (const modelId of candidates) {
          try {
            const instance = await webllm.CreateMLCEngine(modelId, {
              initProgressCallback: info => onProgress("Downloading local model: " + String(info?.text || info?.progress || "please wait…"))
            });
            engine = instance;
            activeModel = modelId;
            return instance;
          } catch (error) {
            lastError = error;
          }
        }
        throw lastError || new Error("No supported Qwen model could be loaded.");
      })().catch(error => {
        loading = null;
        throw error;
      });
    }
    return loading;
  }

  async function generate({conversation = [], context = "", webResults = [], onProgress = () => {}} = {}) {
    const userMessages = Array.isArray(conversation) ? conversation.filter(item =>
      item && (item.role === "user" || item.role === "assistant") && typeof item.content === "string"
    ).slice(-12) : [];
    if (!userMessages.some(item => item.role === "user")) return "What would you like to work on?";
    const model = await getEngine(onProgress);
    const system = [
      "You are CodeMind AI, a helpful and accurate assistant running locally on the user's device.",
      "Think carefully. Never invent facts, level IDs, citations, or code APIs. Say when uncertain.",
      "Be direct and clear. For coding, provide practical, secure code and mention assumptions.",
      "Use Markdown and concise explanations.",
      context ? "Relevant user preferences and project context:\n" + String(context).slice(0, 7000) : "",
      Array.isArray(webResults) && webResults.length ? "Research results; cite URLs when relevant:\n" + webResults.slice(0, 6).map(item => "- " + String(item.title || "Source") + " " + String(item.url || "") + "\n" + String(item.snippet || "").slice(0, 800)).join("\n") : ""
    ].filter(Boolean).join("\n\n");
    onProgress("Thinking locally with " + activeModel + "…");
    const result = await model.chat.completions.create({
      messages: [{role:"system",content:system}, ...userMessages.map(item => ({role:item.role,content:item.content.slice(0,4500)}))],
      temperature: 0.65,
      top_p: 0.9,
      max_tokens: 1400
    });
    const answer = result?.choices?.[0]?.message?.content;
    if (typeof answer !== "string" || !answer.trim()) throw new Error("The local model returned an empty response.");
    return answer.trim();
  }

  window.CodeMindLocalModel = Object.freeze({generate, getActiveModel: () => activeModel});
})();