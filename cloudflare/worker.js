const ALLOWED_ORIGINS = new Set([
  "https://codemind-ai-5vw.pages.dev",
  "https://oddossososo.github.io"
]);
const MODEL = "@cf/zai-org/glm-4.7-flash";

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