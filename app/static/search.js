// The search view: ask a question, stream the answer, compare the four retrieval modes.

import { $, el, ms, reducedMotion, store, svgEl } from "./dom.js";
import { askForUpload, collectionId, selectedCollection, setCollection } from "./library.js";

const STAGES = {
  dense: { label: "Vector search", color: "var(--dense)" },
  lexical: { label: "Keyword search", color: "var(--lexical)" },
  fusion: { label: "Rank fusion", color: "var(--fusion)" },
  rerank: { label: "Rerank", color: "var(--rerank)" },
};

const CHIP_LABELS = { dense: "meaning", lexical: "keywords" };

const MODES = [
  { id: "dense", name: "Meaning", blurb: "pgvector only", color: "var(--dense)" },
  { id: "bm25", name: "Keywords", blurb: "BM25 only", color: "var(--lexical)" },
  { id: "hybrid", name: "Hybrid", blurb: "both lists, fused", color: "var(--fusion)" },
  { id: "hybrid_rerank", name: "Hybrid + rerank", blurb: "fused, then reordered", color: "var(--rerank)" },
];

const STOPWORDS = new Set(
  "the a an and or of to in on for with by is are was were be been does do did can could how what why which who that this these those from as at it its into than then".split(" "),
);

// Symbols the model tends to emit as LaTeX; swap the common ones for real characters.
const LATEX_SYMBOLS = { "\\ge": "≥", "\\geq": "≥", "\\le": "≤", "\\leq": "≤", "\\approx": "≈", "\\times": "×", "\\pm": "±", "\\%": "%" };

const REFUSALS = {
  no_evidence: "No passage was close enough to the question, so the language model was not asked. ",
  evidence_unchecked: "The passages could not be checked against the question in time, so the language model was not asked. ",
  model: "The language model read the passages and did not find the answer in them. ",
};

// How the adaptive mode ordered the passages, by the route the server reports.
const ROUTES = {
  keywords: "Adaptive: the identifier was found word for word, so keyword order was used. ",
  hybrid: "Adaptive: both searches agreed, so full reranking was skipped. ",
  rerank: "Adaptive: the searches were not clear enough, so the passages were reranked. ",
};

const HISTORY_KEY = "retrieval-lab.history";
const HISTORY_SIZE = 6;

let currentRun = 0; // bumped on every submit so late responses from an older question are ignored
let controller = null;
let lastQuery = "";
let lastCollection = "scifact";
let compareFor = ""; // the collection and query the comparison board currently shows

/* ---------- text helpers ---------- */

function searchTerms(query) {
  const words = query.toLowerCase().match(/[a-z0-9]+(?:-[a-z0-9]+)*/g) ?? [];
  // "KS-5003" is marked as a whole where it occurs, and "ten-year" also by its parts
  const all = words.flatMap((w) => (w.includes("-") ? [w, ...w.split("-")] : [w]));
  return [...new Set(all)].filter((w) => w.length > 2 && !STOPWORDS.has(w));
}

/** Text with the query's words wrapped in <mark>, built from nodes so passage text is never parsed as HTML. */
function highlighted(text, terms) {
  const frag = document.createDocumentFragment();
  if (!terms.length) {
    frag.append(text);
    return frag;
  }
  const escaped = terms.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  const pattern = new RegExp(`\\b(${escaped.join("|")})`, "gi");
  let last = 0;
  for (const match of text.matchAll(pattern)) {
    frag.append(text.slice(last, match.index), el("mark", {}, match[0]));
    last = match.index + match[0].length;
  }
  frag.append(text.slice(last));
  return frag;
}

function cleanLatex(text) {
  return text.replace(/\$([^$]{1,40})\$/g, (_, inner) =>
    inner.replace(/\\[a-z%]+/gi, (cmd) => LATEX_SYMBOLS[cmd] ?? cmd).replace(/\s+/g, " ").trim(),
  );
}

const citeButton = (n) => el("button", { type: "button", class: "cite", "data-n": n, "aria-label": `Passage ${n}` }, n);

/** Inline formatting: **bold** and [n] citations that point at the numbered source cards. */
function inline(text) {
  const frag = document.createDocumentFragment();
  // [2] and also [2, 3], which the model writes when several passages back one claim. A full stop or
  // comma stays with the citation before it, so it cannot start the next line.
  for (const part of text.split(/(\*\*[^*]+\*\*|(?:\[\d+(?:\s*,\s*\d+)*\])+[.,;:!?)]*)/)) {
    if (!part) continue;
    if (/^\*\*[^*]+\*\*$/.test(part)) {
      frag.append(el("strong", {}, inline(part.slice(2, -2))));
    } else if (/^\[\d/.test(part)) {
      const [, cites, after] = /^(.*\])(.*)$/.exec(part);
      frag.append(el("span", { class: "cites" }, ...cites.match(/\d+/g).map(citeButton), after));
    } else {
      frag.append(part);
    }
  }
  return frag;
}

const LINE = { heading: /^\s*#{1,6}\s+/, bullet: /^\s*[-*•]\s+/, number: /^\s*\d+[.)]\s+/ };

/** Just enough markdown for what the model returns: headings, paragraphs and lists, line by line. */
function renderAnswer(text, streaming) {
  const nodes = [];
  let open = null; // the paragraph or list that the next line may belong to
  for (const line of cleanLatex(text).trim().split("\n")) {
    const kind = Object.keys(LINE).find((k) => LINE[k].test(line)) ?? (line.trim() ? "text" : null);
    if (!kind) {
      open = open?.kind === "text" ? null : open; // a blank line ends a paragraph, but not a list
      continue;
    }
    const body = kind === "text" ? line.trim() : line.replace(LINE[kind], "");
    if (open?.kind === kind && kind !== "heading") open.lines.push(body);
    else nodes.push((open = { kind, lines: [body] }));
  }
  const items = (lines) => lines.map((l) => el("li", {}, inline(l)));
  const root = $("answer");
  root.replaceChildren(
    ...nodes.map(({ kind, lines }) => {
      if (kind === "bullet") return el("ul", {}, ...items(lines));
      if (kind === "number") return el("ol", {}, ...items(lines));
      return el(kind === "heading" ? "h3" : "p", {}, inline(lines.join(" ")));
    }),
  );
  if (streaming) {
    const last = root.lastElementChild;
    (last?.matches("ul, ol") ? last.lastElementChild : last)?.classList.add("caret");
  }
}

/* ---------- pipeline trace ---------- */

function renderPending() {
  $("trace").replaceChildren(el("p", { class: "trace-note" }, "Searching the documents…"), el("div", { class: "trace-bar pending" }));
}

function renderCacheHit(similarity, totalMs) {
  const bar = el("div", { class: "trace-bar" }, el("div", { class: "trace-seg", style: "--w:1;--c:var(--cache);--i:0" }));
  const legend = el(
    "ul",
    { class: "trace-legend" },
    el("li", { style: "--c:var(--cache)" }, el("i"), "Semantic cache", el("b", {}, `similarity ${Number(similarity).toFixed(2)}`)),
    el("li", { class: "total" }, `Answered in ${ms(totalMs)}, no retrieval or model call`),
  );
  $("trace").replaceChildren(bar, legend);
}

function renderTrace(timings) {
  const stages = Object.keys(STAGES).filter((name) => name in timings);
  const bar = el("div", { class: "trace-bar", role: "img", "aria-label": "Time spent in each retrieval stage" });
  const legend = el("ul", { class: "trace-legend" });
  stages.forEach((name, i) => {
    const { label, color } = STAGES[name];
    bar.append(el("div", { class: "trace-seg", style: `--w:${Math.max(timings[name], 1)};--c:${color};--i:${i}` }));
    legend.append(el("li", { style: `--c:${color}` }, el("i"), label, el("b", {}, ms(timings[name]))));
  });
  legend.append(el("li", { class: "total" }, `Retrieval ${ms(timings.total)}`));
  $("trace").replaceChildren(bar, legend);
}

/* ---------- why this passage ---------- */

const times = (n) => (n === 1 ? "once" : `${n} times`);

/** The keyword score as one bar per question word, then how the two lists were joined. */
function whyPanel(why, ranks) {
  const top = Math.max(...why.words.map((w) => w.score), 0.001);
  const rows = why.words.map((w) =>
    el(
      "li",
      { class: w.score ? "" : "absent" },
      el("b", {}, w.word),
      el("span", { class: "why-bar", "aria-hidden": "true" }, el("i", { style: `--w:${((w.score / top) * 100).toFixed(1)}%` })),
      el("span", { class: "why-score" }, w.score ? `+${w.score.toFixed(2)}` : "0"),
      el(
        "small",
        {},
        w.score
          ? `Here ${times(w.in_passage)}. Found in ${w.passages_with_word.toLocaleString()} of ${why.passages.toLocaleString()} passages.`
          : "Not in this passage.",
      ),
    ),
  );
  const joined = Object.entries(ranks).map(([name, rank]) => `1/(${why.rrf_k} + ${rank}) for ${CHIP_LABELS[name]} #${rank}`);
  const total = Object.values(ranks).reduce((sum, rank) => sum + 1 / (why.rrf_k + rank), 0);
  return el(
    "div",
    { class: "why" },
    el("p", {}, el("strong", {}, `Keyword score (BM25): ${why.total.toFixed(2)}`)),
    rows.length ? el("ul", {}, ...rows) : el("p", {}, "The question has no searchable words."),
    el("p", {}, `Rare words add more. This passage has ${why.length} words that count, the average is ${Math.round(why.average_length)}. Longer passages score a little lower.`),
    ...(joined.length > 1 ? [el("p", {}, `Joining both lists: ${joined.join(" + ")} = ${total.toFixed(4)}.`)] : []),
  );
}

function whyButton(hit, query, collection) {
  const button = el("button", { type: "button", class: "source-toggle", "aria-expanded": "false" }, "Why this passage?");
  let panel = null;
  button.addEventListener("click", async () => {
    if (!panel) {
      button.disabled = true;
      try {
        const res = await fetch("/explain", {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({ query, collection, chunk_id: hit.chunk_id }),
        });
        if (!res.ok) throw new Error(await httpError(res));
        panel = whyPanel(await res.json(), hit.ranks ?? {});
        panel.hidden = true;
        button.after(panel);
      } catch (err) {
        button.textContent = `${err.message || "That did not work."} Try again`;
        return;
      } finally {
        button.disabled = false;
      }
    }
    panel.hidden = !panel.hidden;
    button.setAttribute("aria-expanded", String(!panel.hidden));
    button.textContent = panel.hidden ? "Why this passage?" : "Hide the working";
  });
  return button;
}

/* ---------- sources ---------- */

/** "Travel and Expense Policy", or the bare id for documents stored without a title. */
const docName = (hit) => hit.title || `Document ${hit.doc_id}`;
const docPlace = (hit) => (hit.page ? `Page ${hit.page}` : hit.section);

function sourceCard(hit, i, query) {
  const terms = searchTerms(query);
  const chips = Object.entries(hit.ranks ?? {}).map(([name, rank]) => {
    const stage = STAGES[name];
    return el("span", { class: "chip", style: `--c:${stage.color}`, title: `Ranked #${rank} by ${stage.label.toLowerCase()}` }, `${CHIP_LABELS[name]} #${rank}`);
  });
  const text = el("p", { class: "source-text" }, highlighted(hit.text, terms));
  const card = el(
    "li",
    { class: "source", id: `source-${i + 1}` },
    el(
      "div",
      { class: "source-head" },
      el("span", { class: "source-n" }, String(i + 1)),
      hit.web
        ? el("a", { class: "source-doc", href: hit.url, target: "_blank", rel: "noopener noreferrer" }, hit.title)
        : el("span", { class: "source-doc" }, docName(hit)),
      ...(docPlace(hit) ? [el("span", { class: "chip place" }, docPlace(hit))] : []),
      ...(hit.web ? [el("span", { class: "chip", style: "--c:var(--cache)" }, "Web")] : chips),
      ...(hit.web ? [] : [el("span", { class: "source-score", title: "Score from the last stage that ran" }, hit.score.toFixed(3))]),
    ),
    text,
  );
  if (hit.text.length > 260) {
    const toggle = el("button", { type: "button", class: "source-toggle" }, "Show full passage");
    toggle.addEventListener("click", () => {
      const open = card.classList.toggle("open");
      toggle.textContent = open ? "Show less" : "Show full passage";
    });
    card.append(toggle);
  }
  if (hit.chunk_id) card.append(whyButton(hit, query, lastCollection));
  return card;
}

function renderSources(hits, query) {
  $("sources").replaceChildren(...hits.map((hit, i) => sourceCard(hit, i, query)));
}

function bindCitations() {
  const answer = $("answer");
  const light = (e, on) => {
    const cite = e.target.closest(".cite");
    if (cite) $(`source-${cite.dataset.n}`)?.classList.toggle("lit", on);
  };
  answer.addEventListener("mouseover", (e) => light(e, true));
  answer.addEventListener("mouseout", (e) => light(e, false));
  answer.addEventListener("click", (e) => {
    const cite = e.target.closest(".cite");
    const card = cite && $(`source-${cite.dataset.n}`);
    if (!card) return;
    card.scrollIntoView({ behavior: reducedMotion() ? "auto" : "smooth", block: "center" });
    // not "lit", which goes away as soon as the page scrolls the citation from under the mouse
    card.classList.add("found");
    setTimeout(() => card.classList.remove("found"), 2400);
  });
}

/* ---------- asking ---------- */

export const selectedMode = () => document.querySelector('input[name="mode"]:checked').value;

export function setMode(id) {
  const input = document.querySelector(`input[name="mode"][value="${id}"]`);
  if (input && !input.closest("label").hidden) input.checked = true;
}

function parseEvent(block) {
  const event = /^event: (.*)$/m.exec(block)?.[1];
  const raw = /^data: (.*)$/m.exec(block)?.[1];
  return event && raw !== undefined ? { event, data: JSON.parse(raw) } : null;
}

async function httpError(res) {
  if (res.status === 429) return "You have reached the limit of requests per minute. Wait a moment and ask again.";
  const body = await res.text().catch(() => "");
  return `The server returned ${res.status}. ${body.slice(0, 160)}`;
}

export async function ask(query) {
  const collection = collectionId();
  if (!collection) {
    askForUpload();
    return;
  }
  const run = ++currentRun;
  controller?.abort();
  controller = new AbortController();
  lastQuery = query;
  lastCollection = collection;
  compareFor = ""; // documents may have changed since the same question was compared
  rememberQuery(query);

  $("results").hidden = false;
  showTab("answer");
  renderPending();
  $("sources").replaceChildren();
  $("answer-foot").textContent = "";
  $("answer").replaceChildren(el("p", { class: "waiting" }, "Retrieving passages…"));
  $("go").disabled = true;
  $("results").scrollIntoView({ behavior: reducedMotion() ? "auto" : "smooth", block: "start" });

  const started = performance.now();
  let text = "";
  let webNote = "";
  let frame = 0;
  const paint = (streaming) => {
    cancelAnimationFrame(frame);
    frame = requestAnimationFrame(() => run === currentRun && renderAnswer(text, streaming));
  };

  try {
    const res = await fetch("/ask", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ query, collection, mode: selectedMode(), use_cache: $("use-cache").checked, web: $("use-web").checked }),
      signal: controller.signal,
    });
    if (!res.ok) throw new Error(await httpError(res));

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let end;
      while ((end = buffer.indexOf("\n\n")) >= 0) {
        const message = parseEvent(buffer.slice(0, end));
        buffer = buffer.slice(end + 2);
        if (!message || run !== currentRun) continue;
        const { event, data } = message;

        if (event === "meta") {
          renderSources(data.sources, query);
          webNote = (data.web_error ? `${data.web_error} ` : "") + (ROUTES[data.route?.route] ?? "");
          if (data.cache === "hit") renderCacheHit(data.similarity, performance.now() - started);
          else renderTrace(data.timings_ms);
          $("answer").replaceChildren(el("p", { class: "waiting" }, "Writing an answer…"));
        } else if (event === "token") {
          text += data;
          paint(true);
        } else if (event === "error") {
          $("answer").querySelector(".waiting")?.remove();
          $("answer").prepend(el("p", { class: data.code === "quota" ? "notice calm" : "notice", role: "alert" }, data.message));
        } else if (event === "done") {
          paint(false);
          if (data.refused) webNote += REFUSALS[data.reason] ?? "";
          const first = data.first_token_ms ? `First token after ${ms(data.first_token_ms)}. ` : "";
          $("answer-foot").textContent = `${webNote}${first}Finished in ${ms(data.total_ms)}.`;
        }
      }
    }
    if (!text && run === currentRun && !$("answer").querySelector(".notice")) {
      $("answer").replaceChildren(el("p", { class: "waiting" }, "No answer text came back. The passages on the right are what was retrieved."));
    }
  } catch (err) {
    if (err.name === "AbortError" || run !== currentRun) return;
    $("trace").replaceChildren();
    $("answer").replaceChildren(el("p", { class: "notice", role: "alert" }, err.message || "Something went wrong. Try again."));
  } finally {
    if (run === currentRun) $("go").disabled = false;
  }
}

/* ---------- compare board ---------- */

export function showTab(name) {
  for (const id of ["answer", "compare"]) {
    const active = id === name;
    $(`tab-${id}`).setAttribute("aria-selected", String(active));
    $(`panel-${id}`).hidden = !active;
  }
  if (name === "compare" && lastQuery && compareFor !== compareKey()) loadCompare(lastQuery);
  if (name === "compare") requestAnimationFrame(drawLines);
}

const compareKey = () => `${lastCollection}\n${lastQuery}`;

async function searchMode(mode, query) {
  try {
    const res = await fetch("/search", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ query, collection: lastCollection, mode: mode.id, k: 5 }),
    });
    if (!res.ok) throw new Error(await httpError(res));
    return { mode, ...(await res.json()) };
  } catch (err) {
    return { mode, error: err.message };
  }
}

function column(mode, meta, body) {
  return el(
    "section",
    { class: "col", style: `--c:${mode.color}` },
    el("div", { class: "col-head" }, el("h3", {}, mode.name), el("p", {}, `${mode.blurb}, ${meta}`)),
    body,
  );
}

function cell(hit, i) {
  return el(
    "li",
    { class: "cell", "data-passage": hit.chunk_id },
    el("span", { class: "cell-rank" }, `#${i + 1}`),
    el("div", {}, el("div", { class: "cell-doc" }, [docName(hit), docPlace(hit)].filter(Boolean).join(", ")), el("p", { class: "cell-text" }, hit.text)),
  );
}

async function loadCompare(query) {
  const key = compareKey();
  compareFor = key;
  const board = $("board");
  $("overlap").replaceChildren();
  board.replaceChildren(...MODES.map((m) => column(m, "searching…", el("p", { class: "col-empty" }, "Searching…"))));

  const results = await Promise.all(MODES.map((m) => searchMode(m, query)));
  if (compareFor !== key) return;

  board.replaceChildren(
    svgEl("svg", { class: "board-lines", "aria-hidden": "true" }),
    ...results.map(({ mode, error, hits, timings_ms }) => {
      if (error) return column(mode, "failed", el("p", { class: "col-empty" }, error));
      const body = hits.length ? el("ol", {}, ...hits.map(cell)) : el("p", { class: "col-empty" }, "No passages matched.");
      return column(mode, ms(timings_ms.total), body);
    }),
  );
  bindBoardHover(board);
  drawLines();
  renderOverlap(results.filter((r) => !r.error));
}

/** Curves between the same passage in neighbouring columns. */
function drawLines() {
  const board = $("board");
  const svg = board.querySelector("svg.board-lines");
  if (!svg || $("panel-compare").hidden) return;
  const origin = board.getBoundingClientRect();
  const cols = [...board.querySelectorAll(".col")];
  const paths = [];
  for (let i = 0; i < cols.length - 1; i++) {
    const right = new Map([...cols[i + 1].querySelectorAll(".cell")].map((c) => [c.dataset.passage, c]));
    for (const from of cols[i].querySelectorAll(".cell")) {
      const to = right.get(from.dataset.passage);
      if (!to) continue;
      const a = from.getBoundingClientRect();
      const b = to.getBoundingClientRect();
      const x1 = a.right - origin.left;
      const y1 = a.top + a.height / 2 - origin.top;
      const x2 = b.left - origin.left;
      const y2 = b.top + b.height / 2 - origin.top;
      const mid = (x1 + x2) / 2;
      const path = svgEl("path", { d: `M${x1},${y1} C${mid},${y1} ${mid},${y2} ${x2},${y2}` });
      path.dataset.passage = from.dataset.passage;
      paths.push(path);
    }
  }
  svg.replaceChildren(...paths);
}

function bindBoardHover(board) {
  const set = (passage) => {
    board.classList.toggle("hovering", Boolean(passage));
    board.querySelectorAll("[data-passage]").forEach((n) => n.classList.toggle("on", Boolean(passage) && n.dataset.passage === passage));
  };
  board.addEventListener("mouseover", (e) => set(e.target.closest(".cell")?.dataset.passage ?? null));
  board.addEventListener("mouseleave", () => set(null));
}

/** How many of the top five passages each pair of modes agrees on. */
function renderOverlap(results) {
  if (results.length < 2) return;
  const sets = results.map((r) => new Set(r.hits.map((h) => h.chunk_id)));
  const head = el("tr", {}, el("th"), ...results.map((r) => el("th", { scope: "col" }, r.mode.name)));
  const rows = results.map((row, i) =>
    el(
      "tr",
      {},
      el("th", { scope: "row" }, row.mode.name),
      ...results.map((_, j) => {
        const shared = [...sets[i]].filter((id) => sets[j].has(id)).length;
        const share = sets[i].size ? shared / sets[i].size : 0;
        return el("td", { style: `--v:${share.toFixed(2)}`, class: i === j ? "self" : "" }, String(shared));
      }),
    ),
  );
  $("overlap").replaceChildren(
    el("h3", {}, "Agreement between modes"),
    el("p", { class: "compare-note" }, "How many of their top five passages two modes have in common. Low numbers mean the modes found different evidence."),
    el("table", { class: "matrix" }, el("thead", {}, head), el("tbody", {}, ...rows)),
  );
}

/* ---------- history and sharing ---------- */

function rememberQuery(query) {
  const url = new URL(location.href);
  $("share").hidden = selectedCollection() === "mine";
  if (selectedCollection() === "mine") {
    // questions about private files stay out of the address bar and the history
    url.search = "";
    history.replaceState(null, "", url);
    return;
  }
  const asked = { q: query, in: selectedCollection() };
  const list = [asked, ...recent().filter((r) => r.q !== asked.q || r.in !== asked.in)].slice(0, HISTORY_SIZE);
  store.set(HISTORY_KEY, list);
  renderHistory();
  url.search = new URLSearchParams({ q: query, mode: selectedMode(), in: selectedCollection() }).toString();
  history.replaceState(null, "", url);
}

/** Earlier versions kept only the question. Without its collection it could run in the wrong one, so skip those. */
const recent = () => store.get(HISTORY_KEY, []).filter((r) => r?.q && r.in);

function renderHistory() {
  const list = recent();
  const box = $("history");
  box.hidden = list.length === 0;
  box.replaceChildren(
    el("span", {}, "Recent"),
    ...list.map((r) => el("button", { type: "button", "data-q": r.q, "data-in": r.in, title: r.q }, r.q)),
    el("button", { type: "button", class: "clear", id: "clear-history" }, "Clear"),
  );
}

/** An answer from the visitor's own files goes off the screen when one of those files is deleted. */
function forgetPrivateAnswer() {
  if (!lastCollection || lastCollection === "scifact" || lastCollection === "handbook") return;
  currentRun++;
  controller?.abort();
  $("go").disabled = false;
  $("results").hidden = true;
}

async function copyLink() {
  const button = $("share");
  try {
    await navigator.clipboard.writeText(location.href);
    button.textContent = "Link copied";
  } catch {
    button.textContent = "Copy it from the address bar";
  }
  setTimeout(() => (button.textContent = "Copy link"), 1800);
}

/* ---------- wiring ---------- */

export function initSearch() {
  $("ask-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const query = $("q").value.trim();
    if (query) ask(query);
  });

  for (const box of [$("examples"), $("history")]) {
    box.addEventListener("click", (e) => {
      const button = e.target.closest("button");
      if (!button) return;
      if (button.id === "clear-history") {
        store.set(HISTORY_KEY, []);
        renderHistory();
        return;
      }
      const query = button.dataset.q ?? button.textContent;
      if (button.dataset.in) setCollection(button.dataset.in);
      $("q").value = query;
      ask(query);
    });
  }

  for (const id of ["answer", "compare"]) $(`tab-${id}`).addEventListener("click", () => showTab(id));
  $("share").addEventListener("click", copyLink);
  document.addEventListener("document-deleted", forgetPrivateAnswer);
  new ResizeObserver(drawLines).observe($("board"));
  bindCitations();
  renderHistory();

  // a shared link such as /?q=...&mode=hybrid runs straight away
  const params = new URLSearchParams(location.search);
  if (params.get("mode")) setMode(params.get("mode"));
  if (params.get("in") === "handbook") setCollection("handbook");
  const shared = params.get("q")?.trim();
  if (shared) {
    $("q").value = shared;
    ask(shared);
  }
}
