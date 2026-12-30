import { DurableObject } from "cloudflare:workers";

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



export class CodeMindInferenceContainer extends DurableObject {
  starting;

  async fetch(request) {
    this.starting ??= this.startAndWaitForHealth().finally(() => {
      this.starting = undefined;
    });
    await this.starting;
    const url = new URL(request.url);
    url.protocol = "http:";
    url.host = "container";
    const forwarded = new Request(url, request);
    forwarded.headers.delete("host");
    return this.ctx.container.getTcpPort(8080).fetch(forwarded);
  }

  async startAndWaitForHealth() {
    const container = this.ctx.container;
    if (!container.running) {
      container.start({
        image: container.images.base,
        instance: "lite",
        enableInternet: false
      });
    }
    await container.setInactivityTimeout(15 * 60 * 1000);
    const port = container.getTcpPort(8080);
    let lastError;
    for (let attempt = 0; attempt < 100; attempt++) {
      try {
        const response = await port.fetch("http://container/health");
        if (response.ok) return;
        lastError = new Error("Inference container health returned HTTP " + response.status);
      } catch (error) {
        lastError = error;
      }
      await new Promise(resolve => setTimeout(resolve, 250));
    }
    throw new Error("CodeMind inference container did not become ready: " + String(lastError || "timeout"));
  }
}


export class CodeMindWebRateLimiter extends DurableObject {
  async fetch() {
    const now = Date.now();
    const windowMs = 60000;
    const limit = 8;
    let bucket = await this.ctx.storage.get("bucket");
    if (!bucket || now - bucket.startedAt >= windowMs) bucket = { startedAt: now, count: 0 };
    if (bucket.count >= limit) return new Response(JSON.stringify({ error: "Rate limit reached." }), { status: 429 });
    bucket.count += 1;
    await this.ctx.storage.put("bucket", bucket);
    return new Response(JSON.stringify({ allowed: true, remaining: limit - bucket.count }), { headers: { "Content-Type": "application/json" } });
  }
}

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


async function sha256Hex(value) {
  const bytes = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(value));
  return [...new Uint8Array(bytes)].map(byte => byte.toString(16).padStart(2, "0")).join("");
}
function secureEqual(a, b) {
  if (typeof a !== "string" || typeof b !== "string" || a.length !== b.length) return false;
  let diff = 0;
  for (let i = 0; i < a.length; i++) diff |= a.charCodeAt(i) ^ b.charCodeAt(i);
  return diff === 0;
}
function createApiKey() {
  const bytes = crypto.getRandomValues(new Uint8Array(32));
  const token = btoa(String.fromCharCode(...bytes)).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/g, "");
  return "cm_live_" + token;
}
async function authenticateApiKey(request, env) {
  if (!env.API_KEYS_DB) return { error: "API key storage is not configured.", status: 503 };
  const match = (request.headers.get("Authorization") || "").match(/^Bearer\s+(cm_live_[A-Za-z0-9_-]{30,})$/);
  if (!match) return { error: "A valid CodeMind API key is required in the Authorization: Bearer header.", status: 401 };
  const hash = await sha256Hex(match[1]);
  const row = await env.API_KEYS_DB.prepare(
    "SELECT id FROM api_keys WHERE key_hash = ? AND revoked_at IS NULL LIMIT 1"
  ).bind(hash).first();
  if (!row) return { error: "Invalid or revoked API key.", status: 401 };
  await env.API_KEYS_DB.prepare(
    "UPDATE api_keys SET last_used_at = ?, request_count = request_count + 1 WHERE id = ?"
  ).bind(new Date().toISOString(), row.id).run();
  return { keyId: row.id };
}
const OWNER_ADMIN_KEY_HASH = "85dc5e3e05a873284a5b6740fc1037ea416eb81ad5c1ab7b2caf486ec981eab3";
async function handleAdminKeys(request, env, url) {
  const supplied = (request.headers.get("Authorization") || "").replace(/^Bearer\s+/, "");
  if (!secureEqual(await sha256Hex(supplied), OWNER_ADMIN_KEY_HASH)) {
    return json({ error: "Unauthorized." }, 401, "*");
  }
  if (request.method !== "POST") return json({ error: "Method not allowed." }, 405, "*");
  let body;
  try { body = await request.json(); } catch { return json({ error: "Invalid JSON." }, 400, "*"); }
  if (url.pathname === "/admin/keys") {
    const name = String(body.name || "").trim().slice(0, 80);
    if (!name) return json({ error: "A project or developer name is required." }, 400, "*");
    const key = createApiKey();
    const id = crypto.randomUUID();
    const now = new Date().toISOString();
    const prefix = key.slice(0, 16);
    await env.API_KEYS_DB.prepare(
      "INSERT INTO api_keys (id, name, prefix, key_hash, created_at) VALUES (?, ?, ?, ?, ?)"
    ).bind(id, name, prefix, await sha256Hex(key), now).run();
    return json({ id, name, key, prefix, created_at: now, warning: "Copy this key now. It cannot be retrieved again." }, 201, "*");
  }
  if (url.pathname === "/admin/keys/revoke") {
    const id = String(body.id || "");
    if (!id) return json({ error: "Key id is required." }, 400, "*");
    const result = await env.API_KEYS_DB.prepare(
      "UPDATE api_keys SET revoked_at = ? WHERE id = ? AND revoked_at IS NULL"
    ).bind(new Date().toISOString(), id).run();
    return json({ revoked: result.meta?.changes > 0 }, 200, "*");
  }
  return json({ error: "Not found." }, 404, "*");
}

function json(data, status, origin) {
  return new Response(JSON.stringify(data), {
    status: status || 200,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": "no-store",
      "Access-Control-Allow-Origin": origin,
      "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
      "Access-Control-Allow-Headers": "Content-Type, Authorization, X-CodeMind-Admin",
      "Vary": "Origin"
    }
  });
}

export default {
  async fetch(request, env) {
    const origin = request.headers.get("Origin") || "";
    const url = new URL(request.url);
    const isPublicApiRoute = url.pathname.startsWith("/v1/");
    const isWebChat = url.pathname === "/web/chat/completions";
    if (origin && !ALLOWED_ORIGINS.has(origin) && !isPublicApiRoute) {
      return new Response("Origin not allowed", { status: 403 });
    }
    const allowedOrigin = isPublicApiRoute ? "*" : (origin || "https://codemind-ai-5vw.pages.dev");
    if (request.method === "OPTIONS") return new Response(null, {
      status: 204,
      headers: {
        "Access-Control-Allow-Origin": allowedOrigin,
        "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
        "Access-Control-Allow-Headers": "Content-Type, Authorization, X-CodeMind-Admin",
        "Access-Control-Max-Age": "86400",
        "Vary": "Origin"
      }
    });
    if (url.pathname.startsWith("/admin/keys")) return handleAdminKeys(request, env, url);
    if (request.method === "GET") {
      if (url.pathname === "/models" || url.pathname === "/v1/models") {
        try {
          const id = env.CODEMIND_INFERENCE.idFromName("codemind-inference");
          const inference = env.CODEMIND_INFERENCE.get(id);
          const upstream = await inference.fetch("http://container/v1/models");
          const payload = await upstream.json();
          const available = Array.isArray(payload.data) ? payload.data : [];
          return json({
            service: "CodeMind AI",
            provider: "CodeMind original architecture",
            inferenceReady: available.some(model => model.checkpointAvailable),
            models: MODELS.map(model => ({
              id: model.id, name: model.name, description: model.description,
              checkpointAvailable: Boolean(available.find(item => item.id === model.id)?.checkpointAvailable)
            }))
          }, 200, allowedOrigin);
        } catch {
          return json({
            service: "CodeMind AI",
            provider: "CodeMind original architecture",
            inferenceReady: false,
            models: MODELS.map(({ checkpoint, ...model }) => ({ ...model, checkpointAvailable: false }))
          }, 200, allowedOrigin);
        }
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
    const isPublicApi = url.pathname === "/v1/chat/completions";
    if (isPublicApi) {
      const auth = await authenticateApiKey(request, env);
      if (auth.error) return json({ error: { message: auth.error, type: "authentication_error" } }, auth.status, allowedOrigin);
    }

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
    if (isPublicApi || isWebChat) {
      if (isWebChat) {
        const origin = request.headers.get("Origin") || "";
        if (!ALLOWED_ORIGINS.has(origin)) return json({ error: "Website origin is not allowed." }, 403, allowedOrigin);
        const ip = request.headers.get("CF-Connecting-IP") || "unknown";
        const limiterId = env.WEB_RATE_LIMITER.idFromName(ip);
        const limiter = env.WEB_RATE_LIMITER.get(limiterId);
        const rate = await limiter.fetch("https://limiter/check", { method: "POST" });
        if (!rate.ok) return json({ error: { message: "Rate limit reached. Try again in a minute.", type: "rate_limit_error" } }, 429, allowedOrigin);
      }
      try {
        const id = env.CODEMIND_INFERENCE.idFromName("codemind-inference");
        const inference = env.CODEMIND_INFERENCE.get(id);
        const upstream = await inference.fetch(new Request("https://container/v1/chat/completions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ ...body, model: selected.id })
        }));
        const payload = await upstream.json();
        return json(payload, upstream.status, allowedOrigin);
      } catch (error) {
        return json({
          error: {
            message: "CodeMind's Cloudflare inference container is unavailable.",
            type: "server_error",
            code: "INFERENCE_CONTAINER_UNAVAILABLE",
            detail: String(error?.message || error).slice(0, 240)
          },
          model: selected.id
        }, 503, allowedOrigin);
      }
    }
    return json({ error: "Unsupported API route.", code: "NOT_FOUND", selectedModel: selected.id }, 404, allowedOrigin);
  }
};