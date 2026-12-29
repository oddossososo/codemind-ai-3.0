const ALLOWED_ORIGINS = new Set([
  "https://codemind-ai-5vw.pages.dev",
  "https://oddossososo.github.io"
]);
const MODEL = "@cf/meta/llama-3.1-8b-instruct-fp8";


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
      "Access-Control-Allow-Methods": "POST, OPTIONS",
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
      return json({ service: "CodeMind AI", status: "online", provider: "Cloudflare Workers AI", model: MODEL }, 200, allowedOrigin);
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

    try {
      const result = await env.AI.run(MODEL, {
        messages,
        max_tokens: Math.min(Math.max(Number(body.max_tokens) || 1200, 1), 1800),
        temperature: 0.55,
        chat_template_kwargs: { enable_thinking: false }
      });
      const answer = typeof result?.response === "string" ? result.response :
        result?.choices?.[0]?.message?.content;
      if (typeof answer !== "string" || !answer.trim()) {
        return json({ error: "Workers AI returned an empty response." }, 502, allowedOrigin);
      }
      return json({
        choices: [{ message: { role: "assistant", content: answer.trim() } }],
        provider: "Cloudflare Workers AI",
        model: MODEL
      }, 200, allowedOrigin);
    } catch (error) {
      return json({
        error: "Cloudflare Workers AI request failed.",
        detail: String(error?.message || error).slice(0, 300),
        model: MODEL
      }, 502, allowedOrigin);
    }
  }
};