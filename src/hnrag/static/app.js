// HN Shelf UI. Plain ES module, no build step.
// All text from the API is inserted with textContent, never innerHTML.

const $ = (sel) => document.querySelector(sel);
const els = {
  form: $("#search-form"), q: $("#q"), chips: $("#chips"), hero: $("#hero"),
  results: $("#results"), summary: $("#summary"), filters: $("#filters"), recs: $("#recs"),
  sources: $("#sources"), timing: $("#timing"), empty: $("#empty"), banner: $("#banner"),
  status: $("#status"), theme: $("#theme"),
  retriever: $("#opt-retriever"), generator: $("#opt-generator"), k: $("#opt-k"),
};
const TYPE_ORDER = ["book", "course", "video", "paper", "article", "repo", "tool"];
let current = null;
let activeType = "all";
let inflight = null;

// ---------- theme ----------
const storedTheme = localStorage.getItem("theme");
const prefersDark = window.matchMedia("(prefers-color-scheme: dark)").matches;
document.documentElement.dataset.theme = storedTheme || (prefersDark ? "dark" : "light");
els.theme.addEventListener("click", () => {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  localStorage.setItem("theme", next);
});

// ---------- boot ----------
async function boot() {
  try {
    const [health, topics] = await Promise.all([
      fetch("/api/health").then((r) => r.json()),
      fetch("/api/topics").then((r) => r.json()),
    ]);
    if (health.ok) {
      const m = health.index;
      els.status.textContent = `${m.chunks.toLocaleString()} comments · ${m.threads} threads · ${health.generator}`;
      els.status.className = "status ok";
      els.status.title = `Index: ${m.embedder}, mode ${health.mode}, built ${m.built_at}`;
    } else {
      els.status.textContent = "no index";
      els.status.className = "status bad";
      showBanner(health.error || "The index is missing. Run `hnrag ingest` and `hnrag index`.", true);
    }
    for (const t of topics.topics) {
      const b = document.createElement("button");
      b.type = "button"; b.className = "chip"; b.textContent = t;
      b.addEventListener("click", () => { els.q.value = t; run(t); });
      els.chips.append(b);
    }
  } catch (e) {
    els.status.textContent = "offline";
    els.status.className = "status bad";
  }
  const params = new URLSearchParams(location.search);
  if (params.get("q")) { els.q.value = params.get("q"); run(params.get("q"), false); }
}

// ---------- search ----------
els.form.addEventListener("submit", (e) => {
  e.preventDefault();
  const q = els.q.value.trim();
  if (q.length >= 2) run(q);
});
document.addEventListener("keydown", (e) => {
  if (e.key === "/" && document.activeElement !== els.q) { e.preventDefault(); els.q.focus(); els.q.select(); }
});
window.addEventListener("popstate", () => {
  const q = new URLSearchParams(location.search).get("q");
  if (q) { els.q.value = q; run(q, false); }
});

async function run(q, push = true) {
  if (push) history.pushState({}, "", `?q=${encodeURIComponent(q)}`);
  document.title = `${q} · HN Shelf`;
  els.hero.classList.add("compact");
  hideBanner();
  showLoading();
  inflight?.abort();
  inflight = new AbortController();
  const params = new URLSearchParams({
    q, k: els.k.value, retriever: els.retriever.value, generator: els.generator.value,
  });
  try {
    const res = await fetch(`/api/search?${params}`, { signal: inflight.signal });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail?.[0]?.msg || data.detail || res.statusText);
    current = data;
    activeType = "all";
    render();
  } catch (e) {
    if (e.name === "AbortError") return;
    els.results.hidden = true;
    showBanner(`Search failed: ${e.message}`, true);
  }
}

// ---------- rendering ----------
function render() {
  const d = current;
  if (d.warning) showBanner(d.warning);
  if (!d.sources.length) {
    els.results.hidden = true;
    els.empty.hidden = false;
    els.empty.replaceChildren(h("h2", "Nothing on Hacker News for that yet"),
      h("p", "Try a broader topic, or another wording."));
    return;
  }
  els.empty.hidden = true;
  els.results.hidden = false;

  // summary
  const threads = new Set(d.sources.map((s) => s.story_id)).size;
  els.summary.replaceChildren(
    h("div", `What HN suggests for “${d.query}”`, "eyebrow"),
    h("p", d.summary || "Here is what commenters recommended."),
    h("div", `${d.recommendations.length} recommendations from ${d.sources.length} comments in ${threads} discussions · ${d.generator} · ${d.retriever} retrieval`, "meta"),
  );

  renderFilters();
  renderRecs();
  renderSources();
  els.timing.textContent = `${Math.round(d.timings_ms.retrieve + d.timings_ms.generate)} ms`;
}

function renderFilters() {
  const counts = {};
  for (const r of current.recommendations) counts[r.type] = (counts[r.type] || 0) + 1;
  const types = TYPE_ORDER.filter((t) => counts[t]);
  els.filters.replaceChildren();
  if (types.length < 2) return;
  const mk = (type, label, n) => {
    const b = h("button", label, "filter");
    b.type = "button";
    b.setAttribute("role", "tab");
    b.setAttribute("aria-selected", String(activeType === type));
    b.append(h("span", String(n), "count"));
    b.addEventListener("click", () => { activeType = type; renderFilters(); renderRecs(); });
    return b;
  };
  els.filters.append(mk("all", "All", current.recommendations.length));
  for (const t of types) els.filters.append(mk(t, plural(t), counts[t]));
}

function renderRecs() {
  const tpl = $("#tpl-rec");
  els.recs.replaceChildren();
  const list = current.recommendations.filter((r) => activeType === "all" || r.type === activeType);
  if (!list.length) {
    els.recs.append(h("p", "The retrieved comments mention no specific resources. See the discussions on the right.", "muted"));
    return;
  }
  for (const r of list) {
    const node = tpl.content.cloneNode(true);
    const badge = node.querySelector(".badge");
    badge.textContent = r.type; badge.dataset.type = r.type;
    node.querySelector(r.grounded ? ".grounded" : ".ungrounded").hidden = false;
    node.querySelector(".rec-title").textContent = r.title;
    node.querySelector(".rec-author").textContent = r.author ? `by ${r.author}` : "";
    node.querySelector(".rec-why").textContent = r.why;
    const cites = node.querySelector(".cites");
    for (const n of r.sources) {
      const b = h("button", `[${n}]`, "cite");
      b.type = "button";
      b.title = "Show the comment";
      b.addEventListener("click", () => flashSource(n));
      cites.append(b);
    }
    if (r.corpus_mentions > 1) node.querySelector(".mentions").textContent = `named in ${r.corpus_mentions} comments`;
    if (r.url && /^https?:\/\//.test(r.url)) {
      const a = node.querySelector(".rec-link");
      a.href = r.url; a.hidden = false;
    }
    els.recs.append(node);
  }
}

function renderSources() {
  const tpl = $("#tpl-source");
  els.sources.replaceChildren();
  for (const s of current.sources) {
    const node = tpl.content.cloneNode(true);
    const li = node.querySelector(".source");
    li.id = `src-${s.n}`;
    node.querySelector(".num").textContent = s.n;
    const thread = node.querySelector(".thread");
    thread.textContent = s.story_title; thread.href = s.story_url;
    const text = node.querySelector(".source-text");
    text.textContent = s.text;
    text.title = "Click to expand";
    text.addEventListener("click", () => text.classList.toggle("open"));
    const date = s.created_at ? new Date(s.created_at).getFullYear() : "";
    node.querySelector(".who").textContent = [s.author, date].filter(Boolean).join(" · ");
    node.querySelector(".hn-link").href = s.url;
    node.querySelector(".ranks").textContent = `dense ${s.dense_rank ?? "–"} · bm25 ${s.bm25_rank ?? "–"}`;
    els.sources.append(node);
  }
}

function flashSource(n) {
  const el = document.getElementById(`src-${n}`);
  if (!el) return;
  el.scrollIntoView({ behavior: "smooth", block: "center" });
  el.querySelector(".source-text").classList.add("open");
  el.classList.add("flash");
  setTimeout(() => el.classList.remove("flash"), 1600);
}

function showLoading() {
  els.empty.hidden = true;
  els.results.hidden = false;
  els.summary.replaceChildren(sk("sk-line", "40%"), sk("sk-line", "95%"), sk("sk-line", "70%"));
  els.filters.replaceChildren();
  els.recs.replaceChildren(...Array.from({ length: 4 }, () => sk("sk-card")));
  els.sources.replaceChildren(...Array.from({ length: 4 }, () => { const li = document.createElement("li"); li.append(sk("sk-card")); return li; }));
  els.timing.textContent = "searching…";
}

// ---------- helpers ----------
function h(tag, text, cls) {
  const el = document.createElement(tag);
  if (text != null) el.textContent = text;
  if (cls) el.className = cls;
  return el;
}
function sk(cls, width) {
  const d = document.createElement("div");
  d.className = `skeleton ${cls}`;
  if (width) d.style.width = width;
  return d;
}
function plural(t) { return { book: "Books", course: "Courses", video: "Videos", paper: "Papers", article: "Articles", repo: "Repos", tool: "Tools" }[t] || t; }
function showBanner(msg, error = false) { els.banner.textContent = msg; els.banner.className = error ? "banner error" : "banner"; els.banner.hidden = false; }
function hideBanner() { els.banner.hidden = true; }

boot();