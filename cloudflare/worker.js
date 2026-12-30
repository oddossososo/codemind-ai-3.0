const ALLOWED_ORIGINS = new Set([
  "https://codemind-ai-5vw.pages.dev",
  "https://oddossososo.github.io"
]);
const MODELS = [
  {
    id: "codemind-spark", name: "CodeMind Spark",
    description: "Small and fast starter model.",
    profile: { hiddenSize: 128, layers: 2, experts: 4, expertsPerToken: 2, expertWidth: 256 },
    checkpoint: "checkpoints/spark/final.pt"
  },
  {
    id: "codemind-core", name: "CodeMind Core",
    description: "Balanced general-purpose prototype.",
    profile: { hiddenSize: 192, layers: 4, experts: 4, expertsPerToken: 2, expertWidth: 384 },
    checkpoint: "checkpoints/core/final.pt"
  },
  {
    id: "codemind-forge", name: "CodeMind Forge",
    description: "Largest experimental coding and reasoning prototype.",
    profile: { hiddenSize: 256, layers: 6, experts: 8, expertsPerToken: 2, expertWidth: 512 },
    checkpoint: "checkpoints/forge/final.pt"
  }
];


function decodeHtml(value) {
  return String(value || "").replace(/&amp;/g, "&").replace(/&quot;/g, '"')
    .replace(/&#39;|&#x27;/g, "'").replace(/&lt;/g, "<").replace(/&gt;/g, ">")
    .replace(/<[^>]*>/g, " ").replace(/\s+/g, " ").trim();
}
async function googleSearch(query) {
  const url = "https://www.google.com/search?udm=14&num=8&q=" + encodeURIComponent(query);
  const response = await fetch(url, {
    headers: { "User-Agent": "Mozilla/5.0 (compatible; CodeMindAI/1.0)", "Accept": "text/html" }
  });
  if (!response.ok) throw new Error("Google returned HTTP " + response.status);
  const html = await response.text();
  const results = [];
  const seen = new Set();
  const blocks = html.split(/<div class="MjjYud"/i).slice(1, 12);
  for (const block of blocks) {
    const match = block.match(/<a href="(https?:[^"]+)"/i);
    if (!match) continue;
    let target;
    try { target = new URL(match[1]); } catch { continue; }
    if (!/^https?:$/.test(target.protocol) || /google\.com$/.test(target.hostname)) continue;
    const titleMatch = block.match(/<h3[^>]*>([\s\S]*?)<\/h3>/i);
    const snippetMatch = block.match(/<div class="(?:VwiC3b|yXK7lf|s3v9rd)[^"]*"[^>]*>([\s\S]*?)<\/div>/i);
    const title = decodeHtml(titleMatch?.[1] || target.hostname);
    const snippet = decodeHtml(snippetMatch?.[1] || "");
    if (seen.has(target.href)) continue;
    seen.add(target.href);
    results.push({ title, url: target.href, snippet });
  }
  return results;
}

function json(data, status, origin) {
  return new Response(JSON.stringify(data), {
    status: status || 200,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": "no-store",
      "Access-Control-Allow-Origin": origin,
      "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
      "Access-Control-Allow-Headers": "Content-Type",
      "Vary": "Origin"
    }
  });
}

export default {
  async fetch(request, env) {
    const origin = request.headers.get("Origin") || "";
    if (origin && !ALLOWED_ORIGINS.has(origin)) {
      return new Response("Origin not allowed", { status: 403 });
    }
    const allowedOrigin = origin || "https://codemind-ai-5vw.pages.dev";
    if (request.method === "OPTIONS") return new Response(null, {
      status: 204,
      headers: {
        "Access-Control-Allow-Origin": allowedOrigin,
        "Access-Control-Allow-Methods": "POST, OPTIONS",
        "Access-Control-Allow-Headers": "Content-Type",
        "Access-Control-Max-Age": "86400",
        "Vary": "Origin"
      }
    });
    if (request.method === "GET") {
      const url = new URL(request.url);
      if (url.pathname === "/models") {
        return json({
          service: "CodeMind AI",
          provider: "CodeMind original architecture",
          inferenceReady: false,
          models: MODELS.map(({ checkpoint, ...model }) => ({ ...model, checkpointAvailable: false }))
        }, 200, allowedOrigin);
      }
      return json({
        service: "CodeMind AI",
        status: "online",
        provider: "CodeMind original architecture",
        modelCount: MODELS.length,
        inferenceReady: false
      }, 200, allowedOrigin);
    }
    if (request.method !== "POST") return json({ error: "Method not allowed" }, 405, allowedOrigin);

    const length = Number(request.headers.get("Content-Length") || 0);
    if (length > 32000) return json({ error: "Request is too large." }, 413, allowedOrigin);

    let body;
    try { body = await request.json(); } catch {
      return json({ error: "Invalid JSON body." }, 400, allowedOrigin);
    }
    if (body.action === "search") {
      const query = String(body.query || "").trim().slice(0, 240);
      if (!query) return json({ results: [] }, 200, allowedOrigin);
      try {
        const results = await googleSearch(query);
        return json({ results, provider: "Google Search" }, 200, allowedOrigin);
      } catch (error) {
        return json({ error: "Google search failed.", detail: String(error?.message || error).slice(0, 240), results: [] }, 502, allowedOrigin);
      }
    }
    if (!Array.isArray(body.messages) || body.messages.length < 1 || body.messages.length > 14) {
      return json({ error: "Provide between 1 and 14 chat messages." }, 400, allowedOrigin);
    }
    const messages = body.messages.filter(m =>
      m && ["system", "user", "assistant"].includes(m.role) &&
      typeof m.content === "string" && m.content.length <= 9000
    );
    if (messages.length !== body.messages.length || !messages.some(m => m.role === "user")) {
      return json({ error: "Invalid chat messages." }, 400, allowedOrigin);
    }

    const selectedId = String(body.model || "codemind-spark");
    const selected = MODELS.find(model => model.id === selectedId);
    if (!selected) {
      return json({ error: "Unknown CodeMind model.", availableModels: MODELS.map(model => model.id) }, 400, allowedOrigin);
    }
    return json({
      error: "CodeMind model weights are not deployed to an inference runtime yet.",
      code: "MODEL_WEIGHTS_NOT_DEPLOYED",
      selectedModel: selected.id,
      inferenceReady: false
    }, 503, allowedOrigin);
  }
};