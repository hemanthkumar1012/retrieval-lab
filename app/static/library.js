// Which documents to search: the science papers, the sample handbook, or files the visitor uploads.
// The workspace id works like a password for the uploads. It stays in this browser and travels in
// a request header or body, never in a link.

import { $, el, store } from "./dom.js";

const WORKSPACE_KEY = "retrieval-lab.workspace";
const MAX_MB = 4;

const EXAMPLES = {
  scifact: [
    "Does smoking cause lung cancer?",
    "Can aspirin prevent colorectal cancer?",
    "How does BRCA1 affect breast cancer risk?",
    "Do statins lower cholesterol in children?",
  ],
  handbook: [
    "What is the hotel limit in Mumbai?",
    "Can I move unused leave into next year?",
    "What does error KS-5003 mean?",
    "Which health insurance do we have?",
  ],
  mine: [],
};

const PLACEHOLDERS = {
  scifact: "Does vitamin D reduce cancer risk?",
  handbook: "How long is parental leave?",
  mine: "Ask something your documents answer",
};

let workspace = store.get(WORKSPACE_KEY);
let count = 0;

export const selectedCollection = () => document.querySelector('input[name="collection"]:checked').value;

export function setCollection(id) {
  const input = document.querySelector(`input[name="collection"][value="${id}"]`);
  if (!input || input.closest("label").hidden) return;
  input.checked = true;
  show();
}

/** What the API expects in `collection`, or null when there is nothing uploaded to search yet. */
export function collectionId() {
  const picked = selectedCollection();
  return picked === "mine" ? (count ? workspace : null) : picked;
}

function headers(extra = {}) {
  return workspace ? { ...extra, "x-workspace": workspace } : extra;
}

function show() {
  const picked = selectedCollection();
  $("shelf").hidden = picked !== "mine";
  $("q").placeholder = PLACEHOLDERS[picked];
  $("examples").hidden = EXAMPLES[picked].length === 0;
  $("examples").replaceChildren(...EXAMPLES[picked].map((q) => el("button", { type: "button" }, q)));
}

function status(text, bad = false) {
  $("shelf-status").textContent = text;
  $("shelf-status").classList.toggle("bad", bad);
}

export function askForUpload() {
  status("Add a document first, then ask your question.", true);
  $("file").focus();
}

const passages = (n) => `${n} passage${n === 1 ? "" : "s"}`;

function renderDocs(docs) {
  count = docs.length;
  $("mine-count").textContent = count ? `${count} document${count === 1 ? "" : "s"}` : "Upload and ask";
  $("docs").replaceChildren(
    ...docs.map((d) => {
      const remove = el("button", { type: "button", "aria-label": `Delete ${d.title}` }, "Delete");
      remove.addEventListener("click", () => removeDoc(d));
      const size = d.pages ? `${d.pages} page${d.pages === 1 ? "" : "s"}, ${passages(d.chunks)}` : passages(d.chunks);
      return el("li", {}, el("b", { title: d.source ?? "" }, d.title), el("span", {}, size), remove);
    }),
  );
}

async function refresh() {
  if (!workspace) return renderDocs([]);
  try {
    const res = await fetch("/documents", { headers: headers() });
    if (res.ok) renderDocs((await res.json()).documents);
  } catch {
    /* the status dot already says the API is unreachable */
  }
}

async function removeDoc(doc) {
  try {
    const res = await fetch(`/documents/${encodeURIComponent(doc.id)}`, { method: "DELETE", headers: headers() });
    const gone = res.ok || res.status === 404;
    status(gone ? `Deleted ${doc.title}.` : "Could not delete that document. Try again.", !gone);
    if (gone) document.dispatchEvent(new Event("document-deleted"));
  } catch {
    status("Could not delete that document. Try again.", true);
  }
  await refresh();
}

async function send(label, path, options) {
  status(`Reading ${label}…`);
  try {
    const res = await fetch(path, { method: "POST", ...options, headers: headers(options.headers) });
    const body = await res.json().catch(() => ({}));
    if (!res.ok) {
      const detail = typeof body.detail === "string" ? body.detail : `The server returned ${res.status}.`;
      return { error: `${label}: ${detail}` };
    }
    workspace = body.workspace;
    store.set(WORKSPACE_KEY, workspace);
    return { ok: `${body.title} is ready (${passages(body.chunks)}).` };
  } catch {
    return { error: `${label}: the upload did not go through. Try again.` };
  }
}

/** One file at a time: the first upload creates the workspace the others join. */
async function addAll(jobs) {
  const shelf = $("shelf");
  if (!jobs.length || shelf.getAttribute("aria-busy") === "true") return;
  shelf.setAttribute("aria-busy", "true");
  const errors = [];
  let last = "";
  for (const job of jobs) {
    const { ok, error } = await job();
    if (error) errors.push(error);
    else last = ok;
    await refresh();
  }
  shelf.removeAttribute("aria-busy");
  status(errors.length ? errors.join(" ") : last, errors.length > 0);
}

function fileJob(file) {
  return async () => {
    if (file.size > MAX_MB * 1024 * 1024) return { error: `${file.name}: larger than ${MAX_MB} MB.` };
    const body = new FormData();
    body.append("file", file);
    return send(file.name, "/documents", { body });
  };
}

/** `info` comes from /health, so the page only offers what this server has. */
export function applyServer(info) {
  $("mode-adaptive").hidden = !info.adaptive;
  document.querySelector('[data-collection="handbook"]').hidden = !info.collections?.handbook;
  document.querySelector('[data-collection="mine"]').hidden = !info.uploads;
  if (document.querySelector('input[name="collection"]:checked').closest("label").hidden) setCollection("scifact");
}

export function initLibrary() {
  $("corpus").addEventListener("change", show);

  const drop = $("drop");
  const picker = $("file");
  picker.addEventListener("change", () => {
    addAll([...picker.files].map(fileJob));
    picker.value = ""; // so the same file can be picked again
  });
  for (const type of ["dragover", "dragleave", "drop"]) {
    drop.addEventListener(type, (e) => {
      e.preventDefault();
      drop.classList.toggle("over", type === "dragover");
      if (type === "drop") addAll([...e.dataTransfer.files].map(fileJob));
    });
  }
  $("page-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const url = $("page-url").value.trim();
    const label = new URL(url).hostname;
    const options = { headers: { "content-type": "application/json" }, body: JSON.stringify({ url }) };
    addAll([async () => {
      const result = await send(label, "/documents/page", options);
      if (result.ok) $("page-url").value = "";
      return result;
    }]);
  });

  show();
  refresh();
}
