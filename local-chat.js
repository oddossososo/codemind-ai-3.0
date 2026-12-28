/* CodeMind local conversational engine.
   Runs in the page: no API calls, model downloads, or provider keys.
   This is a lightweight rules + example-retrieval assistant, not a pretrained LLM. */
(() => {
  "use strict";

  const clean = value => String(value || "").toLowerCase().replace(/[^a-z0-9+#.\s-]/g, " ").replace(/\s+/g, " ").trim();

  const typoMap = Object.freeze({
    ho:"hi", hllo:"hello", helllo:"hello", helo:"hello", whats:"what is",
    captial:"capital", capitol:"capital", frnace:"france", whta:"what",
    teh:"the", becuase:"because", recieve:"receive", definately:"definitely",
    jsvascript:"javascript", javascrip:"javascript", pyhton:"python",
    htlm:"html", langauge:"language", knowlege:"knowledge", seperate:"separate",
    enviroment:"environment", responsve:"responsive", functon:"function"
  });
  const correctText = value => {
    const raw = String(value || "").toLowerCase();
    if (/^\s*ho\s*[.!?]*\s*$/.test(raw)) return "hi";
    return raw.replace(/[a-z]+/g, word => typoMap[word] || word);
  };

  const words = value => clean(value).split(" ").filter(word => word.length > 2);
  const overlap = (a, b) => {
    const left = new Set(words(a));
    const right = new Set(words(b));
    if (!left.size || !right.size) return 0;
    let hits = 0;
    for (const word of left) if (right.has(word)) hits++;
    return hits / Math.sqrt(left.size * right.size);
  };

  const examples = [
    {q:"what is javascript",a:"JavaScript is a programming language that makes websites interactive. It can respond to clicks, update page content, communicate with servers, and much more."},
    {q:"what is html",a:"HTML describes the structure of a webpage: headings, paragraphs, buttons, images, forms, and other elements. CSS styles it, while JavaScript adds behaviour."},
    {q:"what is css",a:"CSS controls how a webpage looks: colours, spacing, layouts, fonts, animations, and responsive design."},
    {q:"what is an api",a:"An API is a way for two pieces of software to communicate. Your app sends a request, and the API returns data or performs an action."},
    {q:"what is an array in javascript",a:"An array stores an ordered list of values. Example: `const pets = [\"cat\", \"dog\"];` You can read the first item with `pets[0]`."},
    {q:"what is an object in javascript",a:"An object stores related information as key-value pairs. Example: `const user = { name: \"Sam\", level: 3 };` Read a value with `user.name`."},
    {q:"how do promises work",a:"A Promise represents a result that may be available later. Use `.then(...)` to handle it, or `await` inside an `async` function."},
    {q:"how does async await work",a:"Mark a function with `async`, then use `await` to pause that function until a Promise settles. Example:\n\n```js\nasync function loadData() {\n  const response = await fetch('/api/data');\n  if (!response.ok) throw new Error('Request failed');\n  return response.json();\n}\n```"},
    {q:"how do i fix a javascript referenceerror",a:"A ReferenceError usually means code is using a variable that doesn't exist in that scope, or is accessing a `let`/`const` variable before initialization. Check spelling, scope, and declaration order."},
    {q:"how do i fix cannot read properties of undefined",a:"Something you expected to be an object is actually `undefined`. Check where it is created, inspect the value before accessing it, and verify async data has loaded. Optional chaining (`user?.name`) can help when missing data is expected."},
    {q:"how do i debug javascript",a:"Start with the exact console error and line number. Add `console.log(value)` before the failing line, check the value and type, then reduce the problem to the smallest reproducible example."},
    {q:"how do i make a button in html",a:"Use a button element:\n\n```html\n<button id=\"helloButton\" type=\"button\">Click me</button>\n```\n\nThen add behaviour with JavaScript using `addEventListener('click', ...)`."},
    {q:"how do i save data in localstorage",a:"Use `localStorage.setItem(key, value)` to save text and `localStorage.getItem(key)` to read it. For objects, use `JSON.stringify()` when saving and `JSON.parse()` when reading."},
    {q:"what is git",a:"Git is a version-control system. It records changes to files so you can review history, create branches, and collaborate without losing earlier versions."},
    {q:"what is github",a:"GitHub hosts Git repositories and adds collaboration tools such as pull requests, issues, code review, and automated workflows."},
    {q:"what is a function",a:"A function is a reusable block of code. It can accept inputs (parameters), perform work, and return a result."},
    {q:"what is a loop",a:"A loop repeats code. A `for` loop is useful when you know how many times to repeat; a `while` loop continues while a condition is true."},
    {q:"what is a variable",a:"A variable is a named place to store a value. In modern JavaScript, use `const` by default and `let` when you need to reassign it."},
    {q:"what is node js",a:"Node.js lets JavaScript run outside the browser, commonly for servers, command-line tools, build scripts, and automation."},
    {q:"what is json",a:"JSON is a text format for structured data. It supports objects, arrays, strings, numbers, booleans, and null."},
    {q:"how do i make a website responsive",a:"Use flexible layouts (Grid or Flexbox), relative sizing, and media queries. Start with a mobile-friendly layout and test at several screen widths."},
    {q:"how do i center a div",a:"For a simple horizontal and vertical centre, use:\n\n```css\n.parent { display: grid; place-items: center; min-height: 100vh; }\n```"},
    {q:"what is machine learning",a:"Machine learning is a way to build systems that learn patterns from examples rather than relying only on hand-written rules. The quality depends heavily on data, training, and evaluation."},
    {q:"what is a neural network",a:"A neural network is a mathematical model made from connected units with adjustable weights. Training changes those weights to reduce errors on examples."},
    {q:"what is an llm",a:"A large language model is a neural network trained on huge amounts of text to predict and generate language. Its broad conversational ability comes from extensive pretraining and later tuning."},
    {q:"what is the difference between frontend and backend",a:"The frontend is the part users interact with in a browser or app. The backend runs behind the scenes, handling data, authentication, business logic, and server-side operations."}
  ];

  const greetings = /^(hi|hey|hello|yo|hiya|sup|good morning|good afternoon|good evening)[!. ]*$/i;
  const thanks = /^(thanks|thank you|ty|cheers)[!. ]*$/i;
  const identity = /\b(who are you|what are you|are you an ai|what model are you)\b/i;
  const capability = /\b(what can you do|your features|help me use you)\b/i;

  function reply(options = {}) {
    const history = Array.isArray(options.conversation) ? options.conversation : [];
    const latest = String(history.filter(item => item && item.role === "user").at(-1)?.content || "").trim();
    const priorAssistant = history.filter(item => item && item.role === "assistant").at(-1)?.content || "";
    const context = String(options.context || "");
    const research = Array.isArray(options.webResults) ? options.webResults : [];
    const correctedLatest = correctText(latest);
    const message = clean(correctedLatest);


    // Quick local knowledge and arithmetic.
    const mathText = message.replace(/,/g, "").replace(/\b(times|multiplied by)\b/g, "*").replace(/[×x]/g, "*").replace(/\bplus\b/g, "+").replace(/\bminus\b/g, "-").replace(/\bdivided by\b/g, "/");
    const mathMatch = mathText.match(/(?:what is |calculate |solve )?(-?\d+(?:\.\d+)?)\s*([+*/-])\s*(-?\d+(?:\.\d+)?)(?:\s*[?!.])?$/);
    if (mathMatch) {
      const left = Number(mathMatch[1]), right = Number(mathMatch[3]), op = mathMatch[2];
      const result = op === "+" ? left + right : op === "-" ? left - right : op === "*" ? left * right : right !== 0 ? left / right : NaN;
      if (Number.isFinite(result)) return String(Number(result.toPrecision(12)));
      if (right === 0 && op === "/") return "You cannot divide by zero.";
    }
    const capitals = {france:"Paris",australia:"Canberra",japan:"Tokyo",italy:"Rome",germany:"Berlin",spain:"Madrid",portugal:"Lisbon",canada:"Ottawa","united states":"Washington, D.C.",usa:"Washington, D.C.","united kingdom":"London",uk:"London",ireland:"Dublin","new zealand":"Wellington",china:"Beijing",india:"New Delhi",brazil:"Brasília",mexico:"Mexico City",egypt:"Cairo",greece:"Athens",norway:"Oslo",sweden:"Stockholm",finland:"Helsinki",denmark:"Copenhagen","south korea":"Seoul",thailand:"Bangkok",indonesia:"Jakarta",singapore:"Singapore"};
    const capitalMatch = message.match(/(?:what(?:s| is) the )?(?:cap(?:ital|tial)(?: city)? of) ([a-z ]+?)$/);
    if (capitalMatch) {
      const country = capitalMatch[1].trim();
      if (capitals[country]) return "The capital of " + country.replace(/\b\w/g, c => c.toUpperCase()) + " is " + capitals[country] + ".";
    }
    const quickFacts = [
      [/\bwhat is the largest planet\b/, "Jupiter is the largest planet in our Solar System."],
      [/\bwhat planet do we live on\b|\bwhich planet is earth\b/, "We live on Earth, the third planet from the Sun."],
      [/\bhow many continents\b/, "A commonly taught model has seven continents: Africa, Antarctica, Asia, Europe, North America, Australia, and South America."],
      [/\bhow many days in a leap year\b/, "A leap year has 366 days."],
      [/\bwho wrote romeo and juliet\b/, "William Shakespeare wrote Romeo and Juliet."],
      [/\bwhat is the speed of light\b/, "In a vacuum, light travels at 299,792,458 metres per second, about 300,000 km/s."],
      [/\bwhat is photosynthesis\b/, "Photosynthesis is how plants use light energy to turn water and carbon dioxide into sugars, releasing oxygen."],
      [/\bwhat is gravity\b/, "Gravity is the attraction between objects with mass. Earth's gravity pulls objects towards the planet's centre."],
      [/\bwhat is the boiling point of water\b/, "Pure water boils at 100°C at standard atmospheric pressure; the temperature changes with pressure."],
      [/\bwho was the first person on the moon\b/, "Neil Armstrong was the first person to walk on the Moon, during Apollo 11 in 1969."],
      [/\bwhat is the sun\b/, "The Sun is a star at the centre of our Solar System."],
      [/\bwhat is an atom\b/, "An atom is a basic unit of matter, with a nucleus of protons and usually neutrons, surrounded by electrons."]
    ];
    for (const [pattern, answer] of quickFacts) if (pattern.test(message)) return answer;

    // Retrieve the closest matching entry from the bundled offline Q&A pool.
    const pool = Array.isArray(window.CodeMindKnowledgeBase) ? window.CodeMindKnowledgeBase : [];
    const poolMatches = pool.map(item => ({ item, score: overlap(message, item.question) })).sort((a, b) => b.score - a.score);
    if (poolMatches[0]?.score >= 0.30) return poolMatches[0].item.answer;
    if (!latest) return "I'm here. What would you like to work on?";
    if (greetings.test(message)) return "Hey! What is up? 😊 We can chat, explore an idea, or work through some code.";
    if (thanks.test(latest)) return "You're welcome! What would you like to tackle next?";
    if (/^(bye|goodbye|see you|cya)[!. ]*$/i.test(latest)) return "See you! Good luck with what you're building.";
    if (identity.test(latest)) return "I'm CodeMind AI, a lightweight assistant running locally in your browser. I can chat, explain concepts, and help with common coding questions. I don't have the broad learned knowledge of a pretrained ChatGPT-sized model.";
    if (capability.test(latest)) return "I can have simple conversations, explain programming concepts, suggest code, help reason through common errors, and use the conversation history for follow-ups. This local version doesn't call a cloud AI provider.";

    if (/\b(what did i just ask|what was my last question|remember what i said)\b/i.test(latest)) {
      const previous = history.filter(item => item?.role === "user").slice(-2, -1)[0];
      return previous ? "Your previous message was: “" + String(previous.content).slice(0, 500) + "”" : "This is the first question in the conversation I can see.";
    }
    if (/\b(explain|show|give|write|make|create|build|code|example|help|how do i|how to)\b/i.test(message) && /\b(javascript|html|css|python|function|array|object|async|await|promise|api|json|git|github|node|loop|variable|localstorage|neural network|machine learning|llm)\b/i.test(message)) {
      const ranked = examples.map(item => ({...item, score: overlap(latest, item.q)})).sort((a,b) => b.score-a.score);
      if (ranked[0]?.score > 0.13) return ranked[0].a;
    }
    if (/\b(continue|go on|tell me more|explain more|why|how so)\b/i.test(message) && priorAssistant) {
      return "Sure — the key idea is: " + priorAssistant.slice(0, 700) + "\n\nWhich part should I unpack further?";
    }

    if (research.length) {
      const useful = research.slice(0, 5).filter(item => item && item.url);
      if (useful.length) {
        const terms = new Set(words(correctText(latest)));
        const sentences = [];
        for (const item of useful) {
          const text = String(item.snippet || "").replace(/<[^>]*>/g, " ").replace(/\s+/g, " ").trim();
          for (const sentence of text.split(/(?<=[.!?])\s+/)) {
            const score = words(sentence).filter(word => terms.has(word)).length;
            if (sentence.length > 35) sentences.push({ sentence, score, title: item.title, url: item.url });
          }
        }
        sentences.sort((a,b) => b.score-a.score);
        const summary = sentences.slice(0, 2).map(item => item.sentence).join(" ");
        const citations = useful.slice(0, 4).map(item => "- [" + String(item.title || "Source") + "](" + item.url + ")");
        return (summary ? summary + "\n\n" : "I found relevant search results, but their snippets do not contain enough detail for a reliable summary. ") +
          "**Sources**\n" + citations.join("\n");
      }
    }
    const ranked = examples.map(item => ({...item, score: overlap(latest, item.q)})).sort((a,b) => b.score-a.score);
    if (ranked[0]?.score > 0.28) return ranked[0].a;

    const recentTopic = history.filter(item => item?.role === "user").slice(-3).map(item => String(item.content)).join(" ");
    if (/\b(code|javascript|python|html|css|bug|error|website|app|function|script)\b/i.test(latest)) {
      return "I can help with that. I don't have enough detail to give a reliable fix yet. Paste the relevant code and the exact error or describe what you expected to happen versus what actually happened.";
    }
    if (/\b(why|how|what|when|where|who)\b/i.test(latest)) {
      return "Good question. My local knowledge is limited, so I don't want to invent an answer. Could you add a little context or share a source? I'll work through it with you.";
    }
    if (context && recentTopic) return "I can use the saved conversation and project notes, but my local language engine is limited. Tell me what outcome you're aiming for and I'll help break it into steps.";
    return "Got you. Tell me a little more about what you mean, and I'll do my best to help.";
  }

  let enginePromise = null;
  let engine = null;
  let activeModel = "";
  const modelChoices = ["Qwen3-1.7B-q4f16_1-MLC", "Qwen3-0.6B-q4f16_1-MLC"];

  async function loadEngine(onProgress) {
    if (engine) return engine;
    if (!navigator.gpu) throw new Error("WebGPU is unavailable. Use a recent Chrome or Edge browser with WebGPU enabled.");
    if (!enginePromise) {
      enginePromise = (async () => {
        const webllm = await import("https://esm.run/@mlc-ai/web-llm");
        let lastError;
        for (const modelId of modelChoices) {
          try {
            const instance = await webllm.CreateMLCEngine(modelId, {
              initProgressCallback: info => onProgress?.("Loading local model: " + String(info?.text || info?.progress || "downloading weights…"))
            });
            engine = instance;
            activeModel = modelId;
            return instance;
          } catch (error) { lastError = error; }
        }
        throw lastError || new Error("No local model could be loaded.");
      })().catch(error => { enginePromise = null; throw error; });
    }
    return enginePromise;
  }

  async function generate(options = {}) {
    const history = Array.isArray(options.conversation) ? options.conversation : [];
    const onProgress = typeof options.onProgress === "function" ? options.onProgress : () => {};
    const context = String(options.context || "");
    const research = Array.isArray(options.webResults) ? options.webResults : [];
    const latest = String(history.filter(item => item?.role === "user").at(-1)?.content || "");
    if (!latest.trim()) return "I'm here. What would you like to work on?";
    onProgress("Starting local model…");
    const model = await loadEngine(onProgress);
    const system = [
      "You are CodeMind AI, an accurate, helpful assistant running locally on the user's device. Think carefully, never invent facts, and state uncertainty. Give direct answers and practical, secure code. Use Markdown.",
      context ? "User preferences and project notes:\n" + context.slice(0, 8000) : "",
      research.length ? "Use these web results as evidence and cite their URLs when relevant:\n" + research.slice(0, 6).map(item => "- " + String(item.title || "Source") + ": " + String(item.url || "") + "\n" + String(item.snippet || "").slice(0, 900)).join("\n") : ""
    ].filter(Boolean).join("\n\n");
    const messages = [{role:"system",content:system}];
    for (const item of history.slice(-12)) {
      if (item && ["user","assistant"].includes(item.role) && typeof item.content === "string") messages.push({role:item.role,content:item.content.slice(0,5000)});
    }
    onProgress("Thinking locally with " + activeModel + "…");
    const result = await model.chat.completions.create({messages,temperature:0.65,top_p:0.9,max_tokens:1400});
    const answer = result?.choices?.[0]?.message?.content;
    if (typeof answer !== "string" || !answer.trim()) throw new Error("The local model returned an empty response.");
    return answer.trim();
  }

  window.CodeMindLocalAI = Object.freeze({reply,generate,getActiveModel:()=>activeModel});
})();
