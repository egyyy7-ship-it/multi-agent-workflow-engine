// agentflow run viewer. Plain JavaScript, no build step. Model and document text is always
// inserted with textContent / text nodes, never innerHTML.
"use strict";

const $ = (id) => document.getElementById(id);
const NS = "http://www.w3.org/2000/svg";
const state = { runId: null, timer: null, health: null };

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v);
  }
  for (const c of children.flat()) if (c != null) node.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return node;
}
function svg(tag, attrs = {}, ...children) {
  const node = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
  for (const c of children.flat()) if (c != null) node.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return node;
}
const css = (name) => getComputedStyle(document.querySelector(".viz-root")).getPropertyValue(name).trim();

async function api(path, options) {
  const res = await fetch(`/api${path}`, { headers: { "content-type": "application/json" }, ...options });
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body.detail || `HTTP ${res.status}`);
  return body;
}

// ---- formatting ----------------------------------------------------------------------------------
const STATUS = {
  completed: ["good", "✓", "Completed"],
  running: ["neutral", "…", "Running"],
  failed: ["critical", "✕", "Failed"],
  approve: ["good", "✓", "Approved"],
  revise: ["warning", "↻", "Revise"],
  done: ["good", "✓", "Done"],
  pending: ["neutral", "·", "Pending"],
};
function badge(key, label) {
  const [cls, icon, text] = STATUS[key] ?? STATUS.pending;
  return el("span", { class: `status ${cls}` }, el("span", { class: "icon", "aria-hidden": "true" }, icon), label ?? text);
}
function formatValue(value, unit) {
  if (value == null) return "n/a";
  if (unit === "USD") return Math.abs(value) >= 100 ? `$${Math.round(value).toLocaleString("en-US")}` : `$${value.toFixed(2)}`;
  const n = Math.abs(value) >= 100 ? Math.round(value).toLocaleString("en-US") : String(Number(value.toFixed(2)));
  return unit === "%" ? `${n}%` : unit ? `${n} ${unit}` : n;
}
const ms = (v) => (v >= 1000 ? `${(v / 1000).toFixed(2)} s` : `${Math.round(v)} ms`);

// ---- tooltip --------------------------------------------------------------------------------------
const tip = $("tooltip");
function showTip(e, head, rows) {
  tip.replaceChildren(el("div", { class: "t-head" }, head),
    ...rows.map(([v, n]) => el("div", { class: "t-row" }, el("span", { class: "t-val" }, v), el("span", { class: "t-name" }, n))));
  tip.hidden = false;
  const r = tip.getBoundingClientRect();
  const x = e.clientX ?? e.target.getBoundingClientRect().left;
  const y = e.clientY ?? e.target.getBoundingClientRect().top;
  tip.style.left = `${Math.min(innerWidth - r.width - 8, x + 14)}px`;
  tip.style.top = `${Math.max(8, y - r.height - 10)}px`;
}
const hideTip = () => { tip.hidden = true; };

// ---- sidebar --------------------------------------------------------------------------------------
async function loadSidebar() {
  const [health, examples, runs] = await Promise.all([api("/health"), api("/examples"), api("/runs")]);
  state.health = health;
  $("mode").textContent = `default agents: ${health.default_mode} · v${health.version}`;
  const select = $("example");
  if (!select.options.length) select.replaceChildren(...examples.map((x) => el("option", { value: x.name }, x.title)));
  $("runs").replaceChildren(...runs.map((r) =>
    el("li", { class: r.id === state.runId ? "active" : "", onclick: () => openRun(r.id) },
      el("div", { class: "q" }, r.question),
      el("div", { class: "meta" }, badge(r.status), `${r.mode} · ${new Date(r.created_at * 1000).toLocaleTimeString()}`))));
}

$("start").addEventListener("submit", async (e) => {
  e.preventDefault();
  const button = e.target.querySelector("button");
  button.disabled = true;
  try {
    const body = { example: $("example").value, mode: $("llm").value, chaos: Number($("chaos").value) };
    const { run_id } = await api("/runs", { method: "POST", body: JSON.stringify(body) });
    await openRun(run_id);
  } catch (err) {
    alert(err.message);
  } finally {
    button.disabled = false;
  }
});

// ---- run detail -----------------------------------------------------------------------------------
async function openRun(runId) {
  state.runId = runId;
  history.replaceState(null, "", `?run=${encodeURIComponent(runId)}`);
  clearTimeout(state.timer);
  await refresh();
}

async function refresh() {
  const runId = state.runId;
  const [detail, events] = await Promise.all([api(`/runs/${encodeURIComponent(runId)}`), api(`/runs/${encodeURIComponent(runId)}/events`)]);
  if (runId !== state.runId) return;
  render(detail, events);
  await loadSidebar();
  if (detail.run.status === "running") state.timer = setTimeout(refresh, 800);
}

function spans(events) {
  const t0 = events.length ? events[0].ts : 0;
  const open = new Map();
  const out = [];
  for (const e of events) {
    if (e.type === "node_started") open.set(e.node, { node: e.node, attempt: e.attempt, start: (e.ts - t0) * 1000, tools: 0, llm: 0, retries: 0 });
    const span = open.get(e.node);
    if (!span) continue;
    if (e.type === "tool_call") span.tools += 1;
    if (e.type === "llm_call") span.llm += 1;
    if (e.type === "retry" && e.call) span.retries += 1;
    if (e.type === "node_completed" || e.type === "node_failed") {
      span.end = (e.ts - t0) * 1000;
      span.ok = e.type === "node_completed";
      out.push(span);
      open.delete(e.node);
    }
  }
  return out;
}

function timeline(container, events) {
  const rows = spans(events);
  if (!rows.length) {
    container.replaceChildren(el("p", { class: "muted" }, "Waiting for the first node…"));
    return;
  }
  const width = Math.max(420, container.clientWidth || 640);
  const rowH = 26;
  const left = 96;
  const right = 64;
  const top = 6;
  const height = top + rows.length * rowH + 24;
  const end = Math.max(...rows.map((r) => r.end), 1);
  const x = (t) => left + (t / end) * (width - left - right);
  const blue = css("--series-1");
  const red = css("--status-critical");
  const root = svg("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": "Node execution timeline" });
  const ticks = 4;
  for (let i = 0; i <= ticks; i++) {
    const t = (end / ticks) * i;
    root.append(svg("line", { class: i ? "grid-line" : "baseline", x1: x(t), x2: x(t), y1: top, y2: height - 20 }));
    root.append(svg("text", { x: x(t), y: height - 6, "text-anchor": "middle" }, ms(t)));
  }
  const counts = {};
  rows.forEach((r, i) => {
    counts[r.node] = (counts[r.node] ?? 0) + 1;
    const label = counts[r.node] > 1 ? `${r.node} #${counts[r.node]}` : r.node;
    const y = top + i * rowH + 5;
    const w = Math.max(3, x(r.end) - x(r.start));
    root.append(svg("text", { class: "ink", x: left - 10, y: y + 12, "text-anchor": "end" }, label));
    const hit = svg("rect", { class: "hit", x: 0, y: y - 4, width, height: rowH, tabindex: 0, "aria-label": `${label}: ${ms(r.end - r.start)}` });
    const bar = svg("rect", { class: "mark", x: x(r.start), y, width: w, height: 16, rx: 3, fill: r.ok ? blue : red });
    const show = (e) => showTip(e, `${label} · attempt ${r.attempt}`, [
      [ms(r.end - r.start), "duration"], [String(r.tools), "tool calls"], [String(r.llm), "LLM calls"],
      [String(r.retries), "call retries"], [r.ok ? "completed" : "failed", "outcome"]]);
    hit.addEventListener("pointermove", show);
    hit.addEventListener("focus", show);
    hit.addEventListener("pointerleave", hideTip);
    hit.addEventListener("blur", hideTip);
    root.append(hit, bar, svg("text", { x: x(r.start) + w + 6, y: y + 12 }, ms(r.end - r.start)));
  });
  const legend = el("ul", { class: "legend" },
    el("li", {}, el("span", { class: "swatch", style: `background:${blue}` }), "Node completed"),
    rows.some((r) => !r.ok) ? el("li", {}, el("span", { class: "swatch", style: `background:${red}` }), "Failed attempt (retried)") : null);
  const table = el("table", {},
    el("thead", {}, el("tr", {}, ...["Node", "Attempt", "Start", "Duration", "Tool calls", "Retries", "Outcome"].map((h, i) => el("th", i > 0 && i < 6 ? { class: "num" } : {}, h)))),
    el("tbody", {}, ...rows.map((r) => el("tr", {}, el("td", {}, r.node), el("td", { class: "num" }, r.attempt),
      el("td", { class: "num" }, ms(r.start)), el("td", { class: "num" }, ms(r.end - r.start)), el("td", { class: "num" }, r.tools),
      el("td", { class: "num" }, r.retries), el("td", {}, r.ok ? "completed" : "failed")))));
  container.replaceChildren(legend, root, el("details", {}, el("summary", {}, "Table view"), el("div", { class: "table-wrap" }, table)));
}

function render(detail, events) {
  const { run, state: s, markdown } = detail;
  const reviews = s?.reviews ?? [];
  const retries = events.filter((e) => e.type === "retry").length;
  const llmCalls = events.filter((e) => e.type === "llm_call").length;
  const toolCalls = events.filter((e) => e.type === "tool_call").length;
  const done = events.find((e) => e.type === "run_completed");
  const head = el("section", { class: "card run-head" },
    el("div", {},
      el("h2", {}, run.question),
      el("div", { class: "facts" },
        el("span", {}, "Run ", el("b", {}, run.id)),
        el("span", {}, "Agents ", el("b", {}, run.mode)),
        el("span", {}, "Reviews ", el("b", {}, reviews.length)),
        el("span", {}, "Tool calls ", el("b", {}, toolCalls)),
        el("span", {}, "LLM calls ", el("b", {}, llmCalls)),
        el("span", {}, "Retries ", el("b", {}, retries)),
        done ? el("span", {}, "Duration ", el("b", {}, ms(done.duration_ms))) : null)),
    badge(run.status));
  const blocks = [head];
  if (run.error) blocks.push(el("section", { class: "card" }, badge("failed", "Error"), el("p", {}, run.error)));

  const timelineCard = el("section", { class: "card" }, el("h2", {}, "Execution timeline"), el("div", { class: "chart", id: "timeline" }));
  blocks.push(timelineCard);

  const steps = s?.plan?.steps ?? [];
  const isDone = (st) => (st.kind === "research" ? Boolean(s.research[st.id]) : Boolean(s.results[st.id]));
  const reruns = (id) => events.filter((e) => e.type === "revise" && (e.pending ?? []).includes(id)).length;
  const planCard = el("section", { class: "card" }, el("h2", {}, "Plan"),
    steps.length ? el("ul", { class: "steps" }, ...steps.map((st) =>
      el("li", {}, el("span", { class: "sid" }, st.id),
        el("div", {}, el("div", {}, st.title), el("div", { class: "kind" }, `${st.kind}${st.depends_on.length ? ` · after ${st.depends_on.join(", ")}` : ""}${reruns(st.id) ? ` · re-run ${reruns(st.id)}×` : ""}`)),
        badge(isDone(st) ? "done" : "pending")))) : el("p", { class: "muted" }, "Planning…"));
  const reviewCard = el("section", { class: "card" }, el("h2", {}, "Review history"),
    reviews.length ? el("div", { class: "reviews" }, ...reviews.map((r, i) =>
      el("div", { class: "review" },
        el("div", { class: "run-head" }, el("h3", {}, `Review ${i + 1} · score ${r.score.toFixed(2)}`), badge(r.verdict)),
        r.issues.length ? el("ul", {}, ...r.issues.map((iss) => el("li", {}, el("code", {}, iss.code), ` ${iss.step_id ?? ""} ${iss.message}`))) : el("p", { class: "muted" }, r.summary)))) :
      el("p", { class: "muted" }, "No review yet."));
  blocks.push(el("div", { class: "grid2" }, planCard, reviewCard));

  if (s?.report) {
    const rep = s.report;
    const figures = el("table", {},
      el("thead", {}, el("tr", {}, el("th", {}, "Figure"), el("th", { class: "num" }, "Value"), el("th", {}, "Formula"))),
      el("tbody", {}, ...rep.key_figures.map((c) => el("tr", {}, el("td", {}, c.name), el("td", { class: "num" }, formatValue(c.result, c.unit)), el("td", {}, el("code", {}, c.expression))))));
    blocks.push(el("section", { class: "card" },
      el("h2", {}, "Answer"), el("div", { class: "answer" }, rep.recommendation),
      rep.key_figures.length ? el("h2", { style: "margin-top:16px" }, "Key figures (computed by the engine, not the model)") : null,
      rep.key_figures.length ? el("div", { class: "table-wrap" }, figures) : null,
      el("h2", { style: "margin-top:16px" }, "Sources"),
      el("ul", { class: "sources" }, ...Object.entries(rep.sources).map(([id, title]) => el("li", {}, el("code", {}, id), ` ${title}`))),
      markdown ? el("details", {}, el("summary", {}, "Full report (Markdown)"), el("pre", { class: "answer" }, markdown)) : null));
  }
  $("detail").replaceChildren(...blocks);
  timeline($("timeline"), events);
}

async function init() {
  await loadSidebar();
  const run = new URLSearchParams(location.search).get("run");
  if (run) await openRun(run);
}
init().catch((err) => { $("detail").replaceChildren(el("div", { class: "empty" }, `API unavailable: ${err.message}`)); });
