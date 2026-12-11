const thread = document.getElementById("thread");
const empty = document.getElementById("empty");
const starters = document.getElementById("starters");
const message = document.getElementById("message");
const send = document.getElementById("send");
const hint = document.getElementById("hint");
const chatModel = document.getElementById("chat-model");
const dataButton = document.getElementById("data-button");
const dataHint = document.getElementById("data-hint");

const messages = [];
const NO_MODEL_LABEL = "Counts only (no LLM)";
let datasets = [];
let datasetId = "";
let currentId = null;
let viewToken = 0;
let latestModel = { has_key: false, model: "", base_url: "" };
let libraryName = "";
let modelNames = [];
let listError = "";
let listReason = "";
let listLive = false;
let modelNotice = "";
let modelsChecked = false;
let modelSynced = false;
let evalCatalog = null;
let evalRunning = false;
let evalSamples = [];
let evalModels = [];
let confirming = null;

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text != null) node.textContent = text;
  return node;
}

function setView(name) {
  document.querySelectorAll(".nav").forEach((button) => {
    button.classList.toggle("is-on", button.dataset.view === name);
  });
  document.getElementById("chat").hidden = name !== "chat";
  document.getElementById("library").hidden = name !== "library";
  document.getElementById("evaluate").hidden = name !== "evaluate";
  if (name === "library") loadLibrary();
  if (name === "evaluate") loadEvaluation();
}

document.querySelectorAll(".nav").forEach((button) => {
  button.addEventListener("click", () => setView(button.dataset.view));
});

function newChat() {
  viewToken += 1;
  currentId = null;
  messages.length = 0;
  thread.querySelectorAll(".turn").forEach((node) => node.remove());
  empty.hidden = false;
  starters.hidden = false;
  dataHint.textContent = "";
  syncFrame();
  setView("chat");
  loadHistory();
}

document.getElementById("new-chat").addEventListener("click", () => {
  newChat();
  message.focus();
});

document.getElementById("composer").addEventListener("submit", (event) => {
  event.preventDefault();
  ask(message.value);
});

message.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    ask(message.value);
  }
});

// One line by default, growing to about four lines as the question gets longer.
function fitMessage() {
  message.style.height = "auto";
  const line = parseFloat(getComputedStyle(message).lineHeight) || 24;
  const style = getComputedStyle(message);
  const pad = parseFloat(style.paddingTop) + parseFloat(style.paddingBottom);
  message.style.height = Math.min(message.scrollHeight, Math.round(line * 4 + pad)) + "px";
}
message.addEventListener("input", fitMessage);

chatModel.addEventListener("change", () => {
  applyHint();
  if (chatModel.value) saveSettings({ model: chatModel.value }, { silent: true });
});

starters.addEventListener("click", (event) => {
  const button = event.target.closest("button");
  if (button) ask(button.textContent);
});

// edit: { turn, answer, saved } when the last question is being replaced in place.
async function ask(text, edit = null) {
  const question = text.trim();
  if (!question || send.disabled) return;
  const token = viewToken;
  const requestChat = currentId;
  // With no key no model is used, so none is sent or saved with the chat.
  const chosenModel = latestModel.has_key ? chatModel.value : "";
  empty.hidden = true;
  starters.hidden = true;
  clearEditButtons();
  if (edit) {
    // The old answer is replaced, not appended: it leaves now and the new one takes its place.
    edit.turn.querySelector(".bubble").textContent = question;
    edit.answer.remove();
    messages.splice(-2, 2);
  } else {
    message.value = "";
    message.style.height = "auto";
    addTurn("user", question);
  }
  messages.push({ role: "user", content: question });
  const pending = addPending();
  send.disabled = true;
  dataButton.disabled = true;
  closeDatasetMenu();
  dataHint.textContent = "";
  const undoEdit = (reason) => {
    // A rejected or failed edit leaves the saved chat as it was, so the screen goes back too.
    edit.turn.querySelector(".bubble").textContent = edit.saved[0].content;
    edit.turn.after(edit.answer);
    messages.splice(-1, 1, ...edit.saved);
    dataHint.textContent = reason;
  };
  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: question, model: chosenModel, chat_id: requestChat, ...(edit ? { replace_last: true } : {}) }),
    });
    const payload = await response.json();
    if (token !== viewToken) return;
    pending.remove();
    if (!response.ok) {
      if (edit) undoEdit(payload.error || "The edit did not go through.");
      else addTurn("assistant", payload.error || "The question did not go through.");
      return;
    }
    currentId = payload.chat_id;
    messages.push({ role: "assistant", content: payload.text });
    addTurn("assistant", payload.text, payload.quotes || [], payload.accuracy, payload.findings || [], payload.dashboard, payload.model, payload.source, { stream: true, token, dataset: payload.dataset });
  } catch (error) {
    if (token !== viewToken) return;
    pending.remove();
    if (edit) undoEdit("The server did not answer. Check that it is still running.");
    else addTurn("assistant", "The server did not answer. Check that it is still running.");
  } finally {
    send.disabled = false;
    dataButton.disabled = false;
    loadHistory();
    if (token === viewToken) {
      refreshEditButton();
      if (!edit) message.focus();
    }
  }
}

// Edit the last question: only the last saved question, only while no answer is pending.
function clearEditButtons() {
  thread.querySelectorAll(".edit-question").forEach((node) => node.remove());
}

function refreshEditButton() {
  clearEditButtons();
  const n = messages.length;
  const saved = n >= 2 && messages[n - 2].role === "user" && messages[n - 1].role === "assistant";
  if (send.disabled || !currentId || !saved || thread.querySelector(".turn.is-editing")) return;
  const turns = Array.from(thread.querySelectorAll(".turn"));
  const answer = turns[turns.length - 1];
  const turn = turns[turns.length - 2];
  if (!answer || !turn || !answer.classList.contains("assistant") || !turn.classList.contains("user")) return;
  const button = el("button", "edit-question");
  button.type = "button";
  button.title = "Edit question";
  button.setAttribute("aria-label", "Edit your last question");
  button.append(icon("M4 20h4L19 9l-4-4L4 16v4zM14 6l4 4"));
  button.addEventListener("click", () => startEdit(turn, answer));
  turn.prepend(button);
}

function startEdit(turn, answer) {
  if (send.disabled) return;
  const bubble = turn.querySelector(".bubble");
  const saved = messages.slice(-2).map((item) => ({ ...item }));
  clearEditButtons();
  turn.classList.add("is-editing");
  bubble.hidden = true;
  const box = el("div", "edit-box");
  const input = document.createElement("textarea");
  input.className = "edit-input";
  input.rows = 2;
  input.value = saved[0].content;
  const help = el("p", "edit-help", "Enter resends · Shift+Enter adds a line · Escape cancels");
  help.id = `edit-help-${Date.now()}`;
  input.setAttribute("aria-label", "Edit your question");
  input.setAttribute("aria-describedby", help.id);
  const actions = el("div", "edit-actions");
  const cancel = el("button", "edit-cancel", "Cancel");
  cancel.type = "button";
  const resend = el("button", "edit-resend", "Resend");
  resend.type = "button";
  actions.append(cancel, resend);
  box.append(input, help, actions);
  turn.append(box);
  const close = () => {
    box.remove();
    bubble.hidden = false;
    turn.classList.remove("is-editing");
  };
  const stop = () => {
    close();
    refreshEditButton();
    const again = turn.querySelector(".edit-question");
    if (again) again.focus();
  };
  const go = () => {
    const text = input.value.trim();
    if (!text || send.disabled) return;
    close();
    ask(text, { turn, answer, saved });
  };
  const fit = () => {
    input.style.height = "auto";
    input.style.height = Math.min(input.scrollHeight, 220) + "px";
  };
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      go();
    } else if (event.key === "Escape") {
      event.preventDefault();
      stop();
    }
  });
  input.addEventListener("input", fit);
  cancel.addEventListener("click", stop);
  resend.addEventListener("click", go);
  fit();
  input.focus();
  input.setSelectionRange(input.value.length, input.value.length);
}

function addPending() {
  const turn = el("div", "turn assistant has-facts pending");
  turn.append(factsShell("Reading…"));
  const reply = el("div", "reply");
  reply.append(el("div", "bubble", "Reading the filtered comments…"));
  turn.append(reply);
  thread.append(turn);
  followThread(true);
  syncFrame();
  return turn;
}

// What the main chart already shows is left out of the rail (UI-8 item 7).
function railAgents(dashboard) {
  const kind = dashboard && CHART_KINDS.has(dashboard.kind) ? dashboard.kind : null;
  if (kind === "groupbars" || kind === "line") return new Set(["Scope"]);
  const agents = new Set(["Scope", "Stance", "Reasons"]);
  if (kind === "donut" || kind === "donuts") agents.delete("Stance");
  if (kind === "bars" || kind === "table") agents.delete("Reasons");
  return agents;
}

function addTurn(role, text, quotes, accuracy, findings, dashboard, modelName, source, options) {
  const turn = el("div", `turn ${role}`);
  const agents = railAgents(dashboard);
  const breakdown = dashboard && (dashboard.kind === "groupbars" || dashboard.kind === "line");
  let railBlocks = (findings || []).filter((block) => agents.has(block.agent));
  // A breakdown keeps only the overall Scope.
  if (breakdown) railBlocks = railBlocks.slice(0, 1);
  const counts = railBlocks;
  const host = counts.length ? el("div", "reply") : turn;
  const status = role === "assistant" && accuracy && accuracy.checks ? statusLine(accuracy, modelName, source, options && options.dataset) : null;
  if (counts.length) {
    turn.classList.add("has-facts");
    if (counts.every((block) => block.agent === "Scope")) turn.classList.add("is-slim");
    const side = factsPanel(counts);
    if (status) side.append(status);
    turn.append(side);
  }
  if (role === "assistant") text = (text || "").split("\n\nThe model call failed", 1)[0];
  const stream = Boolean(options && options.stream) && role === "assistant";
  const bubble = el("div", stream ? "bubble is-streaming" : "bubble", stream ? "" : text);
  if (stream) bubble.setAttribute("aria-busy", "true");
  host.append(bubble);
  const later = [];
  const caveat = caveatLine(findings, dashboard);
  if (caveat) later.push(el("p", "evidence-line", caveat));
  if (dashboard && CHART_KINDS.has(dashboard.kind)) later.push(dashboardPanel(dashboard));
  if (quotes && quotes.length) {
    const list = el("div", "quotes");
    quotes.forEach((quote) => {
      const block = document.createElement("blockquote");
      block.append(el("p", "", quote.text));
      const bits = [];
      if (quote.college) bits.push(quote.college);
      if (quote.year) bits.push(String(quote.year));
      bits.push(`#${quote.id}`);
      block.append(el("footer", "", bits.join(" · ")));
      list.append(block);
    });
    later.push(list);
  }
  if (status && !counts.length) later.push(status);
  later.forEach((node) => {
    if (stream) node.hidden = true;
    host.append(node);
  });
  if (host !== turn) turn.append(host);
  thread.append(turn);
  followThread(true);
  syncFrame();
  if (stream) writeGradually(bubble, text || "", options.token).then(() => {
    const gap = thread.scrollHeight - thread.scrollTop - thread.clientHeight;
    later.forEach((node) => { node.hidden = false; });
    if (gap < 140) thread.scrollTop = thread.scrollHeight;
  });
  return turn;
}

function syncFrame() {
  document.getElementById("chat").classList.toggle("is-open", thread.querySelector(".turn") != null);
}

function followThread(force) {
  const gap = thread.scrollHeight - thread.scrollTop - thread.clientHeight;
  if (force || gap < 140) thread.scrollTop = thread.scrollHeight;
}

function writeGradually(node, text, token) {
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (reduce || text.length < 12) {
    node.textContent = text;
    node.classList.remove("is-streaming");
    node.removeAttribute("aria-busy");
    return Promise.resolve();
  }
  const words = text.split(/(\s+)/);
  let index = 0;
  return new Promise((resolve) => {
    const step = () => {
      if (!node.isConnected || token !== viewToken) {
        resolve();
        return;
      }
      let added = 0;
      while (index < words.length && added < 1) {
        node.textContent += words[index];
        if (words[index].trim()) added += 1;
        index += 1;
      }
      followThread(false);
      if (index >= words.length) {
        node.classList.remove("is-streaming");
        node.removeAttribute("aria-busy");
        resolve();
        return;
      }
      window.setTimeout(step, 28);
    };
    step();
  });
}

function factsShell(wait) {
  const side = el("aside", "facts");
  side.setAttribute("aria-label", "Scope, stance, and reasons");
  ["Scope", "Stance", "Reasons"].forEach((name) => {
    const section = el("section", "fact");
    section.append(el("h3", "", name));
    section.append(factTable([{ label: wait, value: "" }]));
    side.append(section);
  });
  const status = el("p", "status is-wait");
  const waiting = !latestModel.has_key
    ? NO_MODEL_LABEL
    : isLocalEndpoint(latestModel.base_url)
    ? "Loading the local model…"
    : "Asking the LLM…";
  status.append(el("span", "status-dot"), statusCopy(waiting));
  side.append(status);
  return side;
}

function factsPanel(findings) {
  const side = el("aside", "facts");
  side.setAttribute("aria-label", "Scope, stance, and reasons");
  side.append(detailsToggle());
  const groups = new Map();
  (findings || []).forEach((block) => {
    if (block.agent !== "Scope" && block.agent !== "Stance" && block.agent !== "Reasons") return;
    const key = block.label || "";
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(block);
  });
  groups.forEach((blocks, label) => {
    if (label && label !== "All respondents" && label !== "All slices") {
      const title = el("p", "fact-slice", label);
      title.title = label;
      side.append(title);
    }
    blocks.forEach((block) => {
      const section = el("section", "fact");
      section.append(el("h3", "", block.agent));
      const stance = block.agent === "Stance" ? parseStance((block.lines || [])[0] || "") : null;
      if (stance) {
        section.append(stanceDonut(stance, label === "All respondents" || !label ? "" : label, 92));
      } else {
        const lines = block.agent === "Reasons" ? (block.lines || []).slice(0, 3) : block.lines || [];
        const rows = lines.flatMap((line) => factRows(block.agent, line));
        section.append(factTable(rows.length ? rows : [{ label: block.lines[0] || "", value: "" }]));
      }
      side.append(section);
    });
  });
  return side;
}

const DETAILS_KEY = "uds-details";

function detailsHidden() {
  return document.getElementById("chat").classList.contains("details-hidden");
}

function detailsToggle() {
  const button = el("button", "facts-toggle", detailsHidden() ? "Show details" : "Hide details");
  button.type = "button";
  button.setAttribute("aria-expanded", detailsHidden() ? "false" : "true");
  button.addEventListener("click", () => {
    applyDetails(!detailsHidden());
    try {
      localStorage.setItem(DETAILS_KEY, detailsHidden() ? "hidden" : "shown");
    } catch (error) {
      /* storage may be unavailable; the choice just will not persist */
    }
    button.focus();
  });
  return button;
}

function applyDetails(hidden) {
  document.getElementById("chat").classList.toggle("details-hidden", hidden);
  document.querySelectorAll(".facts-toggle").forEach((button) => {
    button.textContent = hidden ? "Show details" : "Hide details";
    button.setAttribute("aria-expanded", hidden ? "false" : "true");
  });
}

(function restoreDetails() {
  let stored = null;
  try {
    stored = localStorage.getItem(DETAILS_KEY);
  } catch (error) {
    stored = null;
  }
  if (stored === "hidden") applyDetails(true);
})();

function factTable(rows) {
  const table = document.createElement("table");
  rows.forEach((row) => {
    const tr = document.createElement("tr");
    const label = document.createElement("th");
    label.scope = "row";
    label.textContent = row.label;
    const value = document.createElement("td");
    value.textContent = row.value;
    if (row.title) {
      label.title = row.title;
      value.title = row.title;
    }
    tr.append(label, value);
    table.append(tr);
  });
  return table;
}

function factRows(agent, line) {
  if (agent === "Scope") {
    if (line.includes("comments in this slice")) {
      const count = line.match(/^([\d,]+)/);
      return [{ label: "Comments", value: count ? count[1] : line, title: line }];
    }
    const explained = line.match(/([\d,]+) explanations/);
    return explained ? [{ label: "Explanations", value: explained[1], title: line }] : [];
  }
  if (agent === "Stance") {
    const yes = line.match(/(\d+%) say yes \(([\d,]+)\)/);
    const no = line.match(/([\d,]+) say no/);
    const clear = line.match(/clear \(([\d,]+) comments\)/);
    const total = clear ? Number(clear[1].replace(/,/g, "")) : 0;
    const rows = [];
    if (yes) rows.push({ label: "Yes", value: yes[1], title: line });
    if (no) rows.push({ label: "No", value: total ? `${Math.round((Number(no[1].replace(/,/g, "")) / total) * 100)}%` : no[1], title: line });
    if (rows.length) return rows;
  }
  if (agent === "Reasons") {
    const match = line.match(/^(.+?): ([\d,]+) explanations \((\d+)% of explanations\), plus ([\d,]+) short labels\.$/);
    if (match) return [{ label: match[1], value: `${match[3]}%`, title: line }];
  }
  return [{ label: line, value: "", title: line }];
}

const STANCE_COLORS = { Yes: "#C8102E", No: "#000000", Mixed: "#7A7A7A", Unsure: "#C9C9C9" };

function parseStance(line) {
  const clear = line.match(/clear \(([\d,]+) comments\)/);
  const yes = line.match(/say yes \(([\d,]+)\)/);
  const no = line.match(/([\d,]+) say no/);
  const mixed = line.match(/([\d,]+) are mixed/);
  const unsure = line.match(/([\d,]+) are unsure/);
  if (!clear || !yes) return null;
  const num = (m) => (m ? Number(m[1].replace(/,/g, "")) : 0);
  return { labeled: num(clear), yes: num(yes), no: num(no), mixed: num(mixed), unsure: num(unsure) };
}

function donutSvg(segments, total, size, title) {
  const svgNS = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(svgNS, "svg");
  const stroke = Math.max(10, Math.round(size * 0.18));
  const r = (size - stroke) / 2;
  const c = 2 * Math.PI * r;
  const cx = size / 2;
  svg.setAttribute("viewBox", `0 0 ${size} ${size}`);
  svg.setAttribute("width", String(size));
  svg.setAttribute("height", String(size));
  // The page-wide icon rule sets svg to 20px; a chart keeps its own size.
  svg.style.width = `${size}px`;
  svg.style.height = `${size}px`;
  svg.setAttribute("class", "donut");
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", title);
  const base = document.createElementNS(svgNS, "circle");
  base.setAttribute("cx", String(cx));
  base.setAttribute("cy", String(cx));
  base.setAttribute("r", String(r));
  base.setAttribute("fill", "none");
  base.setAttribute("stroke", "#ECECEA");
  base.setAttribute("stroke-width", String(stroke));
  svg.append(base);
  let offset = 0;
  segments.forEach((seg) => {
    if (seg.value <= 0 || total <= 0) return;
    const frac = seg.value / total;
    const arc = document.createElementNS(svgNS, "circle");
    arc.setAttribute("cx", String(cx));
    arc.setAttribute("cy", String(cx));
    arc.setAttribute("r", String(r));
    arc.setAttribute("fill", "none");
    arc.setAttribute("stroke", seg.color);
    arc.setAttribute("stroke-width", String(stroke));
    arc.setAttribute("stroke-dasharray", `${frac * c} ${c}`);
    arc.setAttribute("stroke-dashoffset", String(-offset * c));
    arc.setAttribute("transform", `rotate(-90 ${cx} ${cx})`);
    svg.append(arc);
    offset += frac;
  });
  return svg;
}

function donutLegend(segments, total) {
  const list = el("ul", "donut-legend");
  segments.forEach((seg) => {
    const pct = total ? Math.round((100 * seg.value) / total) : 0;
    const item = el("li", "");
    const swatch = el("span", "swatch");
    swatch.style.background = seg.color;
    swatch.setAttribute("aria-hidden", "true");
    item.append(swatch, el("span", "legend-label", seg.label), el("span", "legend-val", `${seg.value.toLocaleString()} · ${pct}%`));
    list.append(item);
  });
  return list;
}

function donutBlock(segments, title, size) {
  const total = segments.reduce((sum, seg) => sum + seg.value, 0);
  const wrap = el("div", "donut-wrap");
  const description = `${title ? title + ". " : ""}` +
    segments.map((seg) => `${seg.label} ${seg.value.toLocaleString()}, ${total ? Math.round((100 * seg.value) / total) : 0} percent`).join("; ") + ".";
  wrap.append(donutSvg(segments, total, size, description));
  wrap.append(donutLegend(segments, total));
  wrap.append(el("p", "sr", description));
  return wrap;
}

function stanceDonut(counts, title, size) {
  const segments = [
    { label: "Yes", value: counts.yes, color: STANCE_COLORS.Yes },
    { label: "No", value: counts.no, color: STANCE_COLORS.No },
    { label: "Mixed", value: counts.mixed, color: STANCE_COLORS.Mixed },
    { label: "Unsure", value: counts.unsure, color: STANCE_COLORS.Unsure },
  ].filter((seg) => seg.value > 0);
  return donutBlock(segments, title ? `Opening position · ${title}` : "Opening position", size);
}

function donutFromRows(rows, title, size) {
  const segments = (rows || []).map((row) => ({
    label: row.label,
    value: Number(row.value) || 0,
    color: STANCE_COLORS[row.label] || "#7A7A7A",
  }));
  return donutBlock(segments, title, size);
}

const CHART_KINDS = new Set(["bars", "table", "donut", "donuts", "groupbars", "line"]);
const SVG_NS = "http://www.w3.org/2000/svg";

function svgEl(tag, attrs) {
  const node = document.createElementNS(SVG_NS, tag);
  Object.entries(attrs || {}).forEach(([key, value]) => node.setAttribute(key, String(value)));
  return node;
}

function dashboardPanel(dashboard) {
  const panel = el("section", "dashboard");
  panel.setAttribute("aria-label", dashboard.title || "Counts");
  panel.append(el("h3", "", dashboard.title || "Counts"));
  if (dashboard.note) panel.append(el("p", "dash-note", dashboard.note));
  if (dashboard.kind === "table") panel.append(dashboardTable(dashboard));
  else if (dashboard.kind === "donut") panel.append(donutFromRows(dashboard.rows, dashboard.title, 150));
  else if (dashboard.kind === "donuts") panel.append(dashboardDonuts(dashboard));
  else if (dashboard.kind === "groupbars") panel.append(dashboardGroupBars(dashboard));
  else if (dashboard.kind === "line") panel.append(dashboardLine(dashboard));
  else panel.append(dashboardBars(dashboard));
  if (dashboard.table) {
    // The counts behind a breakdown chart, one click away.
    const more = el("details", "dash-more");
    more.append(el("summary", "", "Show the counts"));
    more.append(dashboardTable(dashboard.table));
    panel.append(more);
  }
  return panel;
}

// Two groups side by side, each its own yes/no donut with its name above it.
function dashboardDonuts(dashboard) {
  const wrap = el("div", "donuts");
  (dashboard.groups || []).forEach((group) => {
    const cell = el("div", "donuts-cell");
    cell.append(el("h4", "donuts-label", group.label));
    cell.append(donutFromRows(group.rows, `How ${group.label} answered`, 120));
    wrap.append(cell);
  });
  return wrap;
}

function chartLegend(items) {
  const list = el("ul", "chart-legend");
  list.setAttribute("aria-hidden", "true");
  items.forEach(([label, color]) => {
    const item = el("li", "");
    const swatch = el("span", "swatch");
    swatch.style.background = color;
    item.append(swatch, el("span", "", label));
    list.append(item);
  });
  return list;
}

// One split bar per group: red yes, black no, grey mixed or unsure. Small groups last, no bar.
function dashboardGroupBars(dashboard) {
  const wrap = el("div", "gbars-wrap");
  wrap.append(chartLegend([["Yes", STANCE_COLORS.Yes], ["No", STANCE_COLORS.No], ["Mixed or unsure", STANCE_COLORS.Unsure]]));
  const list = el("ul", "gbars");
  list.setAttribute("aria-hidden", "true");
  const said = [];
  (dashboard.rows || []).forEach((row) => {
    const item = el("li", row.enough ? "" : "is-few");
    item.append(el("span", "gbar-label", row.label));
    if (row.enough && row.yes_share != null) {
      const track = el("span", "gbar-track");
      const yes = el("span", "gbar-yes");
      yes.style.width = `${row.yes_share}%`;
      const no = el("span", "gbar-no");
      no.style.width = `${row.no_share || 0}%`;
      track.append(yes, no);
      item.append(track, el("span", "gbar-value", `${row.yes_share}% yes`));
      said.push(`${row.label} ${row.yes_share} percent yes, ${row.no_share || 0} percent no`);
    } else {
      item.append(el("span", "gbar-track is-empty"), el("span", "gbar-value", "Not enough comments"));
      said.push(`${row.label} has not enough comments`);
    }
    list.append(item);
  });
  wrap.append(list);
  wrap.append(el("p", "sr", `${dashboard.title}. ${said.join("; ")}.`));
  return wrap;
}

// Yes share by year: a dot and value for each counted year, a break where a year has too few comments.
function dashboardLine(dashboard) {
  const rows = dashboard.rows || [];
  const width = 640;
  const height = 250;
  const left = 36;
  const right = 24;
  const top = 26;
  const bottom = 44;
  const plotW = width - left - right;
  const plotH = height - top - bottom;
  const step = rows.length > 1 ? plotW / (rows.length - 1) : 0;
  const x = (index) => left + (rows.length > 1 ? index * step : plotW / 2);
  // A yes-share line runs 0-100%; a count or rating line (other surveys) gives its own scale.
  const unit = dashboard.unit || "%";
  const top_ = dashboard.max || 100;
  const fmt = (value) => (unit === "%" ? `${value}%` : String(value));
  const y = (value) => top + plotH - (value / top_) * plotH;
  const svg = svgEl("svg", { viewBox: `0 0 ${width} ${height}`, class: "line-chart", role: "img", "aria-hidden": "true" });
  [0, top_ / 2, top_].forEach((value) => {
    svg.append(svgEl("line", { x1: left, x2: width - right, y1: y(value), y2: y(value), stroke: "#C9C9C9", "stroke-width": 1 }));
    const tick = svgEl("text", { x: left - 6, y: y(value) + 4, "text-anchor": "end", class: "line-axis" });
    tick.textContent = fmt(Math.round(value * 10) / 10);
    svg.append(tick);
  });
  // Lines join consecutive counted years only, so a missing year shows as a gap.
  let run = [];
  const flush = () => {
    if (run.length > 1) {
      svg.append(svgEl("polyline", { points: run.join(" "), fill: "none", stroke: STANCE_COLORS.Yes, "stroke-width": 2.5 }));
    }
    run = [];
  };
  rows.forEach((row, index) => {
    if (row.value == null) flush();
    else run.push(`${x(index)},${y(row.value)}`);
  });
  flush();
  const said = [];
  rows.forEach((row, index) => {
    const year = svgEl("text", { x: x(index), y: height - bottom + 20, "text-anchor": "middle", class: "line-axis" });
    year.textContent = row.label;
    svg.append(year);
    if (row.value == null) {
      const gap = svgEl("text", { x: x(index), y: top + plotH - 6, "text-anchor": "middle", class: "line-gap" });
      gap.textContent = "too few";
      svg.append(gap);
      said.push(`${row.label} has too few comments`);
      return;
    }
    svg.append(svgEl("circle", { cx: x(index), cy: y(row.value), r: 4.5, fill: STANCE_COLORS.Yes, stroke: "#FFFFFF", "stroke-width": 1.5 }));
    const label = svgEl("text", { x: x(index), y: y(row.value) - 10, "text-anchor": "middle", class: "line-value" });
    label.textContent = fmt(row.value);
    svg.append(label);
    said.push(`${row.label} ${unit === "%" ? `${row.value} percent` : row.text || row.value}`);
  });
  const wrap = el("div", "line-wrap");
  wrap.append(svg);
  const counted = rows.filter((row) => row.value != null);
  if (counted.length) {
    const first = counted[0];
    const last = counted[counted.length - 1];
    const end = (row) => (unit === "%" ? `${row.value}% said yes` : row.text || String(row.value));
    wrap.append(el("p", "line-ends", `${first.label}: ${end(first)} · ${last.label}: ${end(last)}`));
  }
  wrap.append(el("p", "sr", `${dashboard.title}. ${said.join("; ")}.`));
  return wrap;
}

function dashboardBars(dashboard) {
  const rows = dashboard.rows || [];
  const max = Math.max(...rows.map((row) => Number(row.value) || 0), 1);
  const list = el("ul", "bars");
  rows.forEach((row) => {
    const item = el("li", "");
    item.append(el("span", "bar-label", row.label));
    const track = el("span", "bar-track");
    const fill = el("span", row.lead ? "bar-fill is-lead" : "bar-fill");
    const width = Math.round(((Number(row.value) || 0) / max) * 100);
    fill.style.width = `${width}%`;
    track.append(fill);
    item.append(track);
    item.append(el("span", "bar-value", row.text || String(row.value)));
    list.append(item);
  });
  return list;
}

function dashboardTable(dashboard) {
  const table = document.createElement("table");
  table.className = "dash-table";
  const head = document.createElement("thead");
  const headRow = document.createElement("tr");
  headRow.append(document.createElement("th"));
  // A cell that starts with a figure is right-aligned; a column of mostly figures has a right-aligned header.
  const isFigure = (value) => /^\s*[-+\u2212]?\d/.test(String(value ?? "")) || /^\s*[\u2013\u2014-]\s*$/.test(String(value ?? ""));
  const numeric = (dashboard.columns || []).map((_, index) => {
    const rows = dashboard.rows || [];
    return rows.length > 0 && rows.filter((row) => isFigure((row.values || [])[index])).length * 2 >= rows.length;
  });
  (dashboard.columns || []).forEach((column, index) => {
    const cell = document.createElement("th");
    cell.scope = "col";
    cell.textContent = column;
    if (numeric[index]) cell.className = "num";
    headRow.append(cell);
  });
  head.append(headRow);
  const body = document.createElement("tbody");
  (dashboard.rows || []).forEach((row) => {
    const line = document.createElement("tr");
    const label = document.createElement("th");
    label.scope = "row";
    label.textContent = row.label;
    line.append(label);
    (row.values || []).forEach((value) => {
      const cell = document.createElement("td");
      cell.textContent = value;
      if (isFigure(value)) cell.className = "num";
      line.append(cell);
    });
    body.append(line);
  });
  table.append(head, body);
  return table;
}

// The state and the check result are separate so a narrow rail can wrap on those boundaries.
function statusCopy(state, checks) {
  const copy = el("span", "status-copy");
  copy.append(el("span", "status-state", state));
  if (checks) copy.append(el("span", "status-checks", `\u00b7 ${checks}`));
  return copy;
}

function statusLine(accuracy, modelName, source, dataset) {
  const answered = source === "model";
  const failed = !answered && Boolean(accuracy.note);
  const state = answered ? "LLM answered" : accuracy.rejected ? "LLM summary not used: a check failed" : failed ? "LLM did not respond" : NO_MODEL_LABEL;
  // A rejected LLM summary is never shown; the counted summary below it is what the checks describe.
  const checks = accuracy.rejected ? "counted summary shown" : accuracy.ok ? "checks passed" : "a check failed";
  const box = document.createElement("details");
  box.className = `status${answered ? "" : " is-off"}${accuracy.ok ? "" : " is-bad"}`;
  if (!accuracy.ok) box.open = true;
  const head = document.createElement("summary");
  const more = el("span", "status-more", box.open ? "Hide" : "Details");
  head.append(el("span", "status-dot"), statusCopy(state, checks), more);
  box.addEventListener("toggle", () => {
    more.textContent = box.open ? "Hide" : "Details";
  });
  box.append(head);
  const body = el("div", "status-body");
  if (modelName) body.append(el("p", "", answered ? modelLabel(modelName) : `${modelLabel(modelName)} · showing the filtered counts`));
  else if (!answered) body.append(el("p", "", NO_MODEL_LABEL));
  if (dataset) body.append(el("p", "", `Data · ${dataset}`));
  if (accuracy.read_as && accuracy.read_as.length) {
    const fixes = accuracy.read_as.map((item) => `“${item.from}” as “${item.to}”`).join(", ");
    body.append(el("p", "", `Read ${fixes}.`));
  }
  if (accuracy.note) body.append(el("p", "", accuracy.note));
  (accuracy.attempts || []).forEach((item) => {
    body.append(el("p", "attempt", `Attempt ${item.attempt}: failed the ${item.check} check. ${item.detail}`));
  });
  const list = el("ul", "");
  accuracy.checks.forEach((check) => {
    const word = !check.ok ? "Fail" : check.warn ? "Note" : "Pass";
    const kind = !check.ok ? "bad" : check.warn ? "warn" : "ok";
    list.append(el("li", kind, `${word} · ${check.label}. ${check.detail}`));
  });
  body.append(list);
  box.append(body);
  return box;
}

function caveatLine(findings, dashboard) {
  const evidence = (findings || []).find((block) => block.agent === "Evidence");
  const line = evidence && evidence.lines && evidence.lines[0];
  if (!line || line.startsWith("Support is insufficient")) return "";
  const rest = line.replace(/^Support is enough to summarize the leading reasons\.\s*/, "");
  if (rest.startsWith("Support is thin") && dashboard && /thin/.test(dashboard.note || "")) return rest.replace(/^Support is thin\.[^.]*\.\s*/, "");
  return rest;
}

async function loadLibrary() {
  const response = await fetch("/api/library");
  const payload = await response.json();
  libraryName = payload.name;
  latestModel = payload.model;
  renderLibrary(payload);
  renderModel(payload.model, !modelSynced);
  modelSynced = true;
  await loadConnections();
}

// The question, then a trailing "Please explain" when the survey item has both.
function surveyGreeting(question) {
  const text = String(question || "").replace(/\s+/g, " ").trim();
  const match = text.match(/^(.*?\?)\s+(please explain\b.*)$/i);
  if (!match) return text ? [text] : [];
  let explain = match[2].trim();
  if (explain && !explain.endsWith(".")) explain += ".";
  return [match[1].trim(), explain];
}

// Start-screen questions and the ask-bar placeholder come from the active profile.
function renderProfile(profile) {
  if (!profile) return;
  const placeholder = profile.placeholder || "Ask about the comments";
  const greet = document.querySelector(".greet-line");
  if (greet) {
    const lines = (profile.greeting
      ? [profile.greeting, profile.greeting_more || ""]
      : surveyGreeting(profile.survey_question)
    ).filter((line) => line);
    const spans = [...greet.querySelectorAll("span")];
    while (spans.length < lines.length) {
      const span = document.createElement("span");
      greet.append(span);
      spans.push(span);
    }
    spans.forEach((span, index) => {
      const line = lines[index] || "";
      span.textContent = line;
      span.hidden = !line;
    });
  }
  message.placeholder = placeholder;
  const label = document.querySelector('label[for="message"]');
  if (label) label.textContent = placeholder;
  const groups = (profile.sample_questions || []).filter((group) => (group.questions || []).length);
  if (!groups.length) return;
  starters.replaceChildren(
    ...groups.map((group) => {
      const box = el("div", "sample-group");
      const heading = group.heading || "Try";
      box.append(el("h2", "", heading));
      group.questions.forEach((question) => {
        const button = el("button", "", question);
        button.type = "button";
        button.dataset.chart = heading;
        box.append(button);
      });
      return box;
    }),
  );
}

function renderLibrary(payload) {
  const card = document.getElementById("file-card");
  card.replaceChildren();
  card.append(el("h3", "", payload.name));
  card.append(el("p", "meta", `${payload.n.toLocaleString()} comments · ${payload.question}`));
  const counts = el("div", "counts");
  Object.entries(payload.bucket_labels).forEach(([key, label]) => {
    counts.append(el("span", "", `${label} ${(payload.buckets[key] || 0).toLocaleString()}`));
  });
  card.append(counts);
  const preview = el("div", "preview");
  payload.preview.forEach((row) => {
    const item = document.createElement("article");
    item.append(el("div", "meta", `${row.bucket_label} · ${row.year || "year not recorded"} · ${row.college} · ID ${row.id}`));
    item.append(el("p", "", row.text));
    preview.append(item);
  });
  card.append(preview);
  renderProfile(payload.profile);
  sideStatus();
  applyHint();
}

function renderModel(model, syncChat) {
  document.getElementById("base-url").value = model.base_url;
  document.getElementById("model-name").value = model.model;
  document.getElementById("api-key").value = "";
  document.getElementById("api-key").placeholder = model.has_key ? "Key saved — paste a new one to replace it" : "sk-…";
  if (syncChat) setChatModel(model.model);
}

function modelLabel(id) {
  if (!id) return "";
  let name = String(id).replace(/^hf\.co\/[^/]+\//, "");
  name = name.replace(/-GGUF(?=:|$)/i, "");
  name = name.replace(/:(?:q|Q)\d[\w.]*$/, "");
  return name || String(id);
}

function listedSelection(saved, names, live, suggested) {
  const list = names || [];
  if (live && list.length && (!saved || !list.includes(saved))) {
    const selected = suggested && list.includes(suggested) ? suggested : list[0];
    return { selected, switched: Boolean(saved) && saved !== selected };
  }
  return { selected: saved || list[0] || "", switched: false };
}

function setChatModel(name) {
  if (!name) return;
  if (listLive && modelNames.length && !modelNames.includes(name)) {
    const choice = listedSelection(name, modelNames, true, modelNames[0]);
    if (choice.switched) {
      modelNotice = `The saved model is not on this booking. Chat will use ${modelLabel(choice.selected)}.`;
    }
    name = choice.selected;
  }
  if (![...chatModel.options].some((option) => option.value === name)) {
    chatModel.add(new Option(name, name));
  }
  chatModel.value = name;
  renderModelMenu();
}


function renderModelMenu() {
  const list = document.getElementById("model-list");
  const current = document.getElementById("model-current");
  const button = document.getElementById("model-button");
  if (!list || !current || !button) return;
  const value = chatModel.value;
  const off = !latestModel.has_key;
  // No key: no model answers, so the menu says so and cannot be opened.
  current.textContent = off ? NO_MODEL_LABEL : modelLabel(value) || "Choose a model";
  button.title = off ? "Add a connection with a key in Library to choose a model" : value || "";
  button.disabled = off;
  button.setAttribute("aria-disabled", off ? "true" : "false");
  if (off) closeModelMenu();
  list.replaceChildren();
  [...chatModel.options].forEach((option) => {
    const row = document.createElement("button");
    row.type = "button";
    row.className = option.value === value ? "model-option is-on" : "model-option";
    row.setAttribute("role", "option");
    row.setAttribute("aria-selected", option.value === value ? "true" : "false");
    row.dataset.value = option.value;
    const short = modelLabel(option.value);
    row.append(el("span", "model-option-name", short));
    if (short !== option.value) row.append(el("span", "model-option-id", option.value));
    row.addEventListener("click", () => chooseModel(option.value));
    list.append(row);
  });
}

function chooseModel(name) {
  modelNotice = "";
  setChatModel(name);
  closeModelMenu();
  chatModel.dispatchEvent(new Event("change"));
}

function closeModelMenu() {
  const list = document.getElementById("model-list");
  const button = document.getElementById("model-button");
  if (!list || !button) return;
  list.hidden = true;
  button.setAttribute("aria-expanded", "false");
}

function openModelMenu() {
  if (!latestModel.has_key) return;
  const list = document.getElementById("model-list");
  const button = document.getElementById("model-button");
  list.hidden = false;
  button.setAttribute("aria-expanded", "true");
  const selected = list.querySelector(".is-on") || list.querySelector(".model-option");
  if (selected) selected.focus();
}

function applyHint() {
  renderLlmStatus();
  renderModelMenu();
  if (!latestModel.has_key) {
    hint.textContent = "Answers use the filtered counts until an LLM key is saved in Library.";
    return;
  }
  if (modelNotice) {
    hint.textContent = modelNotice;
    return;
  }
  if (listError) {
    hint.textContent = listError;
    return;
  }
  hint.textContent = listLive ? "Live model list from the endpoint." : "";
}

const PLANNER_LABELS = {
  off: "Off · rules only",
  hybrid: "Hybrid · LLM when the rules cannot answer",
  on: "On · LLM plans every question",
};

function isLocalEndpoint(url) {
  try {
    return ["localhost", "127.0.0.1", "::1", "0.0.0.0"].includes(new URL(url).hostname);
  } catch {
    return false;
  }
}

function endpointHost(url) {
  try {
    return new URL(url).host;
  } catch {
    return url || "not set";
  }
}

function llmState() {
  if (!latestModel.has_key) return "No key · answers use the filtered counts";
  if (!modelsChecked) return "Checking…";
  if (listReason === "booking") return "Booking inactive";
  if (listReason === "rejected") return "Key rejected";
  if (!listLive && (listReason === "unreachable" || listError)) return "Unreachable · showing saved model names";
  return "Ready";
}

function renderLlmStatus() {
  const list = document.getElementById("llm-status");
  if (!list) return;
  const keys = latestModel.keys || [];
  const keyText = keys.length
    ? keys.map((key) => {
        const hint = key.hint ? ` ••••${key.hint}` : " saved";
        return `${key.name} in ${key.source}${hint}${key.in_use ? " (in use)" : ""}`;
      })
    : ["None saved"];
  const planner = latestModel.planner || "off";
  const rows = [
    ["LLM", modelLabel(chatModel.value || latestModel.model) || "None chosen"],
    ["Endpoint", endpointHost(latestModel.base_url)],
    ["Status", llmState()],
    ["Planner", PLANNER_LABELS[planner] || planner],
    ["Keys", keyText],
  ];
  list.replaceChildren();
  rows.forEach(([term, value]) => {
    const row = el("div", "llm-status-row");
    row.append(el("dt", "", term));
    const detail = document.createElement("dd");
    [].concat(value).forEach((line) => detail.append(el("span", "", line)));
    row.append(detail);
    list.append(row);
  });
}

// One line: where quotes go. The data and model live only in the ask bar (UI-8 item 5).
function sideStatus() {
  renderLlmStatus();
  renderModelMenu();
  document.getElementById("side-status").textContent = !latestModel.has_key
    ? NO_MODEL_LABEL
    : isLocalEndpoint(latestModel.base_url)
    ? "Runs on this laptop"
    : "Sends quotes to an outside service";
}

async function loadModels() {
  const payload = await fetch("/api/models").then((item) => item.json());
  listError = payload.error || "";
  listReason = payload.reason || "";
  listLive = Boolean(payload.live);
  modelsChecked = true;
  modelNames = payload.models || [];
  const saved = chatModel.value || payload.model || "";
  chatModel.replaceChildren();
  modelNames.forEach((name) => chatModel.add(new Option(name, name)));
  const choice = listedSelection(saved, modelNames, listLive, payload.select);
  modelNotice = choice.switched
    ? payload.notice || `The saved model is not on this booking. Chat will use ${modelLabel(choice.selected)}.`
    : "";
  if (choice.selected) {
    if (![...chatModel.options].some((option) => option.value === choice.selected)) {
      chatModel.add(new Option(choice.selected, choice.selected));
    }
    chatModel.value = choice.selected;
  }
  renderModelMenu();
  if (choice.switched && choice.selected) {
    await saveSettings({ model: choice.selected }, { silent: true });
  }
  applyHint();
}

function formatWhen(iso) {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return "";
  return date.toLocaleString(undefined, { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });
}

// The model that wrote the chat's last answer, or none when the counts were shown.
function historyModel(chat) {
  if (chat.source && chat.source !== "model") return { short: NO_MODEL_LABEL, full: `Model · ${NO_MODEL_LABEL}` };
  if (!chat.model) return { short: "", full: "" };
  return { short: shortModel(chat.model), full: `Model · ${chat.model}` };
}

function shortModel(id) {
  const name = modelLabel(id).split("/").pop();
  return name.length > 18 ? `${name.slice(0, 17)}…` : name;
}

function formatDay(iso) {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return "";
  return date.toLocaleDateString(undefined, { month: "short", day: "numeric" });
}

function formatFull(iso) {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return "";
  return date.toLocaleString(undefined, { weekday: "short", year: "numeric", month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });
}

function historyTip() {
  let tip = document.getElementById("history-tip");
  if (!tip) {
    tip = el("div", "history-tip");
    tip.id = "history-tip";
    tip.setAttribute("role", "tooltip");
    tip.hidden = true;
    document.body.append(tip);
  }
  return tip;
}

function showTip(anchor, lines) {
  const tip = historyTip();
  tip.replaceChildren(...lines.map((line, index) => el("span", index === 0 ? "tip-title" : "", line)));
  tip.hidden = false;
  const box = anchor.getBoundingClientRect();
  const width = Math.min(320, window.innerWidth - 16);
  tip.style.maxWidth = `${width}px`;
  let left = box.right + 8;
  if (left + width > window.innerWidth - 8) left = Math.max(8, box.left);
  let top = box.top;
  const height = tip.offsetHeight;
  if (top + height > window.innerHeight - 8) top = Math.max(8, window.innerHeight - 8 - height);
  if (left === box.left) top = Math.min(box.bottom + 4, window.innerHeight - 8 - height);
  tip.style.left = `${left}px`;
  tip.style.top = `${top}px`;
}

function hideTip() {
  historyTip().hidden = true;
}

document.getElementById("history-list").addEventListener("scroll", hideTip, { passive: true });

async function loadHistory() {
  const payload = await fetch("/api/chats").then((item) => item.json());
  const list = document.getElementById("history-list");
  confirming = null;
  hideTip();
  list.replaceChildren();
  const chats = payload.chats || [];
  if (!chats.length) {
    list.append(el("p", "history-empty", "No saved chats yet."));
    return;
  }
  chats.forEach((chat) => {
    const row = el("div", "history-row");
    const button = el("button", chat.id === currentId ? "history-item is-on" : "history-item");
    button.type = "button";
    button.append(el("span", "history-title", chat.title));
    const used = historyModel(chat);
    const meta = [used.short, formatDay(chat.updated)].filter(Boolean).join(" · ");
    if (meta) button.append(el("span", "history-meta", meta));
    const tip = [chat.title, used.full, formatFull(chat.updated)].filter(Boolean);
    button.addEventListener("mouseenter", () => showTip(button, tip));
    button.addEventListener("focus", () => showTip(button, tip));
    button.addEventListener("mouseleave", hideTip);
    button.addEventListener("blur", hideTip);
    button.setAttribute("aria-describedby", "history-tip");
    button.addEventListener("click", () => openChat(chat.id));
    const remove = el("button", "history-delete");
    remove.type = "button";
    remove.setAttribute("aria-label", `Delete ${chat.title}`);
    remove.append(icon("M6 6l12 12M18 6L6 18"));
    remove.addEventListener("click", () => openDeleteConfirm(chat, row));
    row.append(button, remove);
    list.append(row);
  });
}

function icon(path) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("aria-hidden", "true");
  const node = document.createElementNS("http://www.w3.org/2000/svg", "path");
  node.setAttribute("d", path);
  svg.append(node);
  return svg;
}

async function openChat(id) {
  const token = ++viewToken;
  const response = await fetch(`/api/chats?id=${encodeURIComponent(id)}`);
  const chat = await response.json();
  if (token !== viewToken || !response.ok) return;
  currentId = chat.id;
  messages.length = 0;
  thread.querySelectorAll(".turn").forEach((node) => node.remove());
  const turns = chat.messages || [];
  empty.hidden = turns.length > 0;
  starters.hidden = turns.length > 0;
  turns.forEach((turn) => {
    messages.push(turn);
    if (turn.role === "user") addTurn("user", turn.content);
    else addTurn("assistant", turn.content, turn.quotes, turn.accuracy, turn.findings, turn.dashboard, turn.model, turn.source, { dataset: turn.dataset || chat.dataset });
  });
  if (chat.model) setChatModel(chat.model);
  refreshEditButton();
  dataHint.textContent = chat.dataset && libraryName && chat.dataset !== libraryName
    ? `This chat used ${chat.dataset}. New questions here use ${libraryName}.`
    : "";
  syncFrame();
  setView("chat");
  loadHistory();
  message.focus();
}

function closeHistoryConfirm(focusDelete) {
  const open = confirming;
  if (!open || open.busy) return;
  confirming = null;
  if (!open.row.isConnected) return;
  open.row.classList.remove("is-confirming");
  open.row.replaceChildren(...open.nodes);
  if (focusDelete) open.row.querySelector(".history-delete")?.focus();
}

function openDeleteConfirm(chat, row) {
  if (confirming?.row === row || confirming?.busy) return;
  closeHistoryConfirm(false);
  hideTip();
  const nodes = [...row.childNodes];
  row.classList.add("is-confirming");
  const panel = el("div", "history-confirm");
  panel.setAttribute("role", "dialog");
  panel.setAttribute("aria-modal", "false");
  const titleId = `history-confirm-title-${chat.id}`;
  const askId = `history-confirm-ask-${chat.id}`;
  const title = el("p", "history-confirm-title", chat.title);
  title.id = titleId;
  const ask = el("p", "history-confirm-ask", "Delete this chat?");
  ask.id = askId;
  panel.setAttribute("aria-labelledby", askId);
  panel.setAttribute("aria-describedby", titleId);
  const actions = el("div", "history-confirm-actions");
  const cancel = el("button", "history-confirm-cancel", "Cancel");
  cancel.type = "button";
  const yes = el("button", "history-confirm-yes", "Delete");
  yes.type = "button";
  actions.append(cancel, yes);
  panel.append(title, ask, actions);
  row.replaceChildren(panel);
  const state = { id: chat.id, row, nodes, busy: false };
  confirming = state;
  cancel.addEventListener("click", () => closeHistoryConfirm(true));
  yes.addEventListener("click", () => confirmDelete(chat, state, yes, cancel));
  panel.addEventListener("keydown", (event) => {
    if (event.key !== "Escape") return;
    event.preventDefault();
    event.stopPropagation();
    closeHistoryConfirm(true);
  });
  cancel.focus();
}

async function confirmDelete(chat, state, yes, cancel) {
  if (state.busy) return;
  state.busy = true;
  yes.disabled = true;
  cancel.disabled = true;
  const removed = await deleteChat(chat);
  if (removed || confirming !== state) return;
  state.busy = false;
  yes.disabled = false;
  cancel.disabled = false;
  cancel.focus();
}

async function deleteChat(chat) {
  const response = await fetch("/api/chats", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ action: "delete", id: chat.id }),
  });
  if (!response.ok) return false;
  if (currentId === chat.id) {
    viewToken += 1;
    currentId = null;
    messages.length = 0;
    thread.querySelectorAll(".turn").forEach((node) => node.remove());
    empty.hidden = false;
    starters.hidden = false;
    syncFrame();
  }
  loadHistory();
  return true;
}

async function loadEvaluation() {
  const [catalog, models] = await Promise.all([
    fetch("/api/evals").then((item) => item.json()),
    fetch("/api/models").then((item) => item.json()),
  ]);
  evalCatalog = catalog;
  modelNames = models.models || modelNames;
  listError = models.error || "";
  listReason = models.reason || "";
  listLive = Boolean(models.live);
  renderEvalIntro(catalog);
  if (!evalRunning) fillEvalModels();
  renderSavedRuns(catalog.runs || []);
  applyHint();
}

function renderEvalIntro(catalog) {
  const scorers = document.getElementById("eval-scorers");
  const questions = document.getElementById("eval-questions");
  if (!scorers.childElementCount) {
    (catalog.scorers || []).forEach((scorer) => {
      scorers.append(el("li", "", `${scorer.label}. ${scorer.detail}`));
    });
  }
  questions.replaceChildren();
  (catalog.scenarios || []).forEach((scenario) => questions.append(el("li", "", scenario.input)));
  // The evaluation questions belong to one survey's profile; other surveys have none yet.
  const none = !(catalog.scenarios || []).length;
  document.getElementById("eval-run").disabled = none || evalRunning;
  if (none) {
    questions.append(el("li", "", catalog.scenarios_note || "This survey has no evaluation questions."));
  }
}

function fillEvalModels() {
  const box = document.getElementById("eval-model-list");
  const previously = new Set([...box.querySelectorAll("input:checked")].map((input) => input.value));
  const first = box.childElementCount === 0;
  box.replaceChildren();
  box.append(modelChoice("Filtered counts", false, first || previously.has("Filtered counts"), false));
  const current = chatModel.value || latestModel.model;
  modelNames.forEach((name) => {
    const checked = latestModel.has_key && (first ? name === current : previously.has(name));
    box.append(modelChoice(name, true, checked, !latestModel.has_key));
  });
}

function modelChoice(name, useModel, checked, disabled) {
  const label = el("label", "check");
  const input = document.createElement("input");
  input.type = "checkbox";
  input.value = name;
  input.dataset.useModel = useModel ? "1" : "0";
  input.checked = checked && !disabled;
  input.disabled = disabled;
  const shown = modelLabel(name);
  label.append(input, document.createTextNode(shown));
  if (shown !== name) label.title = name;
  return label;
}

const modelButton = document.getElementById("model-button");
modelButton.addEventListener("click", () => {
  const list = document.getElementById("model-list");
  if (list.hidden) openModelMenu();
  else closeModelMenu();
});
modelButton.addEventListener("keydown", (event) => {
  if (event.key === "ArrowDown" || event.key === "ArrowUp") {
    event.preventDefault();
    openModelMenu();
  }
});
document.getElementById("model-list").addEventListener("keydown", (event) => {
  const rows = [...document.querySelectorAll(".model-option")];
  const index = rows.indexOf(document.activeElement);
  if (event.key === "Escape") {
    closeModelMenu();
    modelButton.focus();
  } else if (event.key === "ArrowDown") {
    event.preventDefault();
    rows[Math.min(index + 1, rows.length - 1)]?.focus();
  } else if (event.key === "ArrowUp") {
    event.preventDefault();
    rows[Math.max(index - 1, 0)]?.focus();
  }
});
function datasetLabel(name) {
  return String(name || "").replace(/\.csv$/i, "");
}

async function loadDatasets() {
  const payload = await fetch("/api/datasets").then((item) => item.json());
  datasets = payload.datasets || [];
  datasetId = payload.current || "";
  renderDatasetMenu();
  renderSurveyList();
  if (String(datasetId).startsWith("survey:") && themeBuilder.hidden) openThemeBuilder();
  else if (!String(datasetId).startsWith("survey:")) themeBuilder.hidden = true;
}

function renderDatasetMenu() {
  const current = datasets.find((item) => item.id === datasetId);
  const name = current ? current.name : libraryName;
  document.getElementById("data-current").textContent = datasetLabel(name) || "No data";
  dataButton.title = current ? `${current.name} · ${current.comments.toLocaleString()} comments` : name || "";
  const list = document.getElementById("data-options");
  list.replaceChildren();
  datasets.forEach((item) => {
    const on = item.id === datasetId;
    const row = el("button", on ? "data-option is-on" : "data-option");
    row.type = "button";
    row.setAttribute("role", "option");
    row.setAttribute("aria-selected", on ? "true" : "false");
    row.append(el("span", "model-option-name", datasetLabel(item.name)));
    const where = item.id === "upload" ? " · imported in Library" : item.survey ? " · uploaded survey" : "";
    row.append(el("span", "model-option-id", `${item.comments.toLocaleString()} comments${where}`));
    row.addEventListener("click", () => chooseDataset(item.id));
    list.append(row);
  });
  document.getElementById("data-note").textContent = datasets.length > 1
    ? "Switching starts a new chat."
    : "To add data, put a CSV with a cleaned_text or response_text column in the project folder or datasets/.";
}

async function openDatasetMenu() {
  if (dataButton.disabled) return;
  closeModelMenu();
  const panel = document.getElementById("data-list");
  panel.hidden = false;
  dataButton.setAttribute("aria-expanded", "true");
  try {
    await loadDatasets();
  } catch {
    document.getElementById("data-note").textContent = "The dataset list could not be read.";
  }
  if (panel.hidden) return;
  const selected = panel.querySelector(".data-option.is-on") || panel.querySelector(".data-option");
  if (selected) selected.focus();
}

function closeDatasetMenu() {
  document.getElementById("data-list").hidden = true;
  dataButton.setAttribute("aria-expanded", "false");
}

async function chooseDataset(id) {
  closeDatasetMenu();
  dataButton.focus();
  if (id === datasetId || send.disabled) return;
  const item = datasets.find((entry) => entry.id === id);
  dataButton.disabled = true;
  send.disabled = true;
  dataHint.textContent = `Loading ${item ? item.name : "the dataset"}…`;
  try {
    const response = await fetch("/api/datasets", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id }),
    });
    const payload = await response.json();
    if (!response.ok) {
      dataHint.textContent = payload.error || "That dataset could not be loaded.";
      return;
    }
    datasets = payload.datasets || datasets;
    datasetId = payload.current || id;
    libraryName = payload.library.name;
    latestModel = payload.library.model;
    renderLibrary(payload.library);
    renderDatasetMenu();
    renderSurveyList();
    openThemeBuilder();
    const switched = !document.getElementById("chat").hidden;
    if (switched) newChat();
    dataHint.textContent = `Now using ${payload.library.name} · ${payload.library.n.toLocaleString()} comments.${switched ? " Started a new chat." : ""}`;
  } catch {
    dataHint.textContent = "The server did not answer. Check that it is still running.";
  } finally {
    dataButton.disabled = false;
    send.disabled = false;
    dataButton.focus();
  }
}

dataButton.addEventListener("click", () => {
  if (document.getElementById("data-list").hidden) openDatasetMenu();
  else closeDatasetMenu();
});
dataButton.addEventListener("keydown", (event) => {
  if (event.key === "ArrowDown" || event.key === "ArrowUp") {
    event.preventDefault();
    openDatasetMenu();
  }
});
document.getElementById("data-list").addEventListener("keydown", (event) => {
  const rows = [...document.querySelectorAll(".data-option")];
  const index = rows.indexOf(document.activeElement);
  if (event.key === "Escape") {
    closeDatasetMenu();
    dataButton.focus();
  } else if (event.key === "ArrowDown") {
    event.preventDefault();
    rows[Math.min(index + 1, rows.length - 1)]?.focus();
  } else if (event.key === "ArrowUp") {
    event.preventDefault();
    rows[Math.max(index - 1, 0)]?.focus();
  } else if (event.key === "Home" || event.key === "End") {
    event.preventDefault();
    rows[event.key === "Home" ? 0 : rows.length - 1]?.focus();
  }
});

document.addEventListener("click", (event) => {
  if (!event.target.closest(".model-menu")) closeModelMenu();
  if (!event.target.closest(".data-menu")) closeDatasetMenu();
});
document.addEventListener("keydown", (event) => {
  if (event.key !== "Escape") return;
  const editing = event.target.closest && event.target.closest(".edit-box");
  if (!editing) closeHistoryConfirm(true);
  closeModelMenu();
  closeDatasetMenu();
});

document.getElementById("eval-form").addEventListener("submit", (event) => {
  event.preventDefault();
  runEvaluation();
});

async function runEvaluation() {
  if (evalRunning) return;
  const selected = [...document.querySelectorAll("#eval-model-list input:checked")].map((input) => ({
    name: input.value,
    use_model: input.dataset.useModel === "1",
  }));
  const status = document.getElementById("eval-status");
  if (!selected.length) {
    status.textContent = "Choose at least one model.";
    return;
  }
  evalRunning = true;
  document.getElementById("eval-run").disabled = true;
  evalSamples = [];
  evalModels = selected.map((item) => item.name);
  renderEvalTable();
  try {
    const started = await postEval({ action: "start", models: selected });
    const scenarios = evalCatalog.scenarios || [];
    const total = scenarios.length * selected.length;
    let index = 0;
    for (const model of selected) {
      for (const scenario of scenarios) {
        index += 1;
        status.textContent = `${index} of ${total} · ${model.name}`;
        const payload = await postEval({
          action: "sample",
          id: started.id,
          scenario: scenario.id,
          model: model.name,
          use_model: model.use_model,
        });
        evalSamples.push(payload.sample);
        renderEvalTable();
      }
    }
    status.textContent = "Evaluation saved.";
    const catalog = await fetch("/api/evals").then((item) => item.json());
    evalCatalog = catalog;
    renderSavedRuns(catalog.runs || []);
  } catch (error) {
    status.textContent = error.message || "The evaluation stopped.";
    const catalog = await fetch("/api/evals").then((item) => item.json());
    renderSavedRuns(catalog.runs || []);
  } finally {
    evalRunning = false;
    document.getElementById("eval-run").disabled = false;
  }
}

async function postEval(body) {
  const response = await fetch("/api/evals", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || "The evaluation stopped.");
  return payload;
}

function renderEvalTable() {
  const host = document.getElementById("eval-results");
  const previous = document.getElementById("eval-detail");
  const openId = previous && previous.dataset.sampleId;
  host.replaceChildren();
  if (!evalModels.length) return;
  const scenarios = (evalCatalog && evalCatalog.scenarios) || [];
  const metrics = evalModels.map((name) => {
    const group = evalSamples.filter((sample) => sample.output && sample.output.model === name);
    const correct = group.filter((sample) => sample.ok).length;
    return `${name} ${correct}/${scenarios.length}`;
  }).join(" · ");
  host.append(el("p", "eval-metrics", metrics));
  const scroll = el("div", "eval-scroll");
  const table = document.createElement("table");
  table.className = "dash-table eval-table";
  const head = document.createElement("thead");
  const headRow = document.createElement("tr");
  const corner = document.createElement("th");
  corner.textContent = "Question";
  headRow.append(corner);
  evalModels.forEach((name) => {
    const cell = document.createElement("th");
    cell.scope = "col";
    cell.textContent = name;
    headRow.append(cell);
  });
  head.append(headRow);
  const body = document.createElement("tbody");
  scenarios.forEach((scenario) => {
    const line = document.createElement("tr");
    const label = document.createElement("th");
    label.scope = "row";
    label.textContent = scenario.input;
    line.append(label);
    evalModels.forEach((name) => {
      const cell = document.createElement("td");
      const sample = evalSamples.find((item) => item.metadata && item.metadata.scenario === scenario.id && item.output && item.output.model === name);
      if (!sample) {
        cell.textContent = "—";
      } else {
        const button = el("button", sample.ok ? "score-cell pass" : "score-cell fail", sample.ok ? "Pass" : "Fail");
        button.type = "button";
        button.addEventListener("click", () => showSample(sample));
        cell.append(button);
      }
      line.append(cell);
    });
    body.append(line);
  });
  table.append(head, body);
  scroll.append(table);
  const detail = el("div", "eval-detail");
  detail.id = "eval-detail";
  host.append(scroll, detail);
  if (openId) {
    const sample = evalSamples.find((item) => item.id === openId);
    if (sample) showSample(sample);
  }
}

function showSample(sample) {
  const detail = document.getElementById("eval-detail");
  if (!detail) return;
  detail.dataset.sampleId = sample.id;
  detail.replaceChildren();
  detail.append(el("h3", "", sample.output.model));
  detail.append(el("p", "eval-target", `Target · ${sample.target}`));
  detail.append(el("p", "", sample.output.completion));
  const list = el("ul", "");
  Object.entries(sample.scores || {}).forEach(([name, score]) => {
    const ok = score.value === "C";
    const label = name.charAt(0).toUpperCase() + name.slice(1);
    list.append(el("li", ok ? "ok" : "bad", `${ok ? "Pass" : "Fail"} · ${label}. ${score.explanation}`));
  });
  detail.append(list);
  if (sample.error) detail.append(el("p", "accuracy-note", sample.error));
}

function renderSavedRuns(runs) {
  const host = document.getElementById("eval-saved");
  host.replaceChildren();
  if (!runs.length) {
    host.append(el("p", "lede", "No evaluation is saved yet."));
    return;
  }
  runs.forEach((run) => {
    const button = el("button", "saved-run");
    button.type = "button";
    button.append(el("span", "history-title", (run.models || []).join(", ") || "Evaluation"));
    const scores = run.results && run.results.by_model
      ? Object.entries(run.results.by_model).map(([name, item]) => `${name} ${item.correct}/${item.n}`).join(" · ")
      : run.status;
    button.append(el("span", "history-meta", [formatWhen(run.created), scores].filter(Boolean).join(" · ")));
    button.addEventListener("click", () => openRun(run.id));
    host.append(button);
  });
}

async function openRun(id) {
  const response = await fetch(`/api/evals?id=${encodeURIComponent(id)}`);
  const run = await response.json();
  if (!response.ok) {
    document.getElementById("eval-status").textContent = run.error || "That evaluation is not saved.";
    return;
  }
  evalSamples = run.samples || [];
  evalModels = (run.eval && run.eval.model) || [];
  renderEvalTable();
  document.getElementById("eval-status").textContent = run.status === "success" ? "Saved run." : "This run is still incomplete.";
  document.getElementById("eval-results").scrollIntoView({ block: "nearest" });
}

const fileInput = document.getElementById("file");
const drop = document.getElementById("drop");

fileInput.addEventListener("change", () => {
  if (fileInput.files[0]) importFile(fileInput.files[0]);
});

["dragover", "dragleave", "drop"].forEach((name) => {
  drop.addEventListener(name, (event) => {
    event.preventDefault();
    drop.classList.toggle("is-over", name === "dragover");
    if (name === "drop" && event.dataTransfer.files[0]) importFile(event.dataTransfer.files[0]);
  });
});

async function importFile(file) {
  const status = document.getElementById("import-status");
  status.textContent = `Reading ${file.name}…`;
  const csv = await file.text();
  const response = await fetch("/api/library", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name: file.name, csv }),
  });
  const payload = await response.json();
  if (!response.ok) {
    status.textContent = payload.error || "That file could not be imported.";
    return;
  }
  status.textContent = `${file.name} is the file chat will use.`;
  libraryName = payload.name;
  latestModel = payload.model;
  renderLibrary(payload);
  renderModel(payload.model, false);
  loadDatasets().catch(() => renderDatasetMenu());
}

// Add a new survey (5c): upload, confirm columns and question type, then use it.
const surveyFile = document.getElementById("survey-file");
const surveyDrop = document.getElementById("survey-drop");
const surveyMap = document.getElementById("survey-map");
let surveyUpload = null;

surveyFile.addEventListener("change", () => {
  if (surveyFile.files[0]) uploadSurvey(surveyFile.files[0]);
  surveyFile.value = "";
});
["dragover", "dragleave", "drop"].forEach((name) => {
  surveyDrop.addEventListener(name, (event) => {
    event.preventDefault();
    surveyDrop.classList.toggle("is-over", name === "dragover");
    if (name === "drop" && event.dataTransfer.files[0]) uploadSurvey(event.dataTransfer.files[0]);
  });
});

async function uploadSurvey(file) {
  const status = document.getElementById("survey-status");
  surveyMap.hidden = true;
  document.getElementById("theme-builder").hidden = true;
  status.textContent = `Reading ${file.name}…`;
  let payload;
  try {
    const response = await fetch(`/api/upload?name=${encodeURIComponent(file.name)}`, {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream" },
      body: file,
    });
    payload = await response.json();
    if (!response.ok) {
      status.textContent = payload.error || "That file could not be read.";
      return;
    }
  } catch {
    status.textContent = "The upload did not finish. Check the file size (50 MB at most) and that the app is running.";
    return;
  }
  surveyUpload = payload;
  status.textContent = `${payload.name}: ${payload.rows.toLocaleString()} rows and ${payload.columns.length} columns. Confirm the details below.`;
  renderSurveyMap(payload);
}

function renderSurveyMap(upload) {
  document.getElementById("survey-name").value = upload.name.replace(/\.(csv|xlsx)$/i, "");
  document.getElementById("survey-question").value = "";
  const types = document.getElementById("survey-types");
  types.replaceChildren();
  Object.entries(upload.question_types || {}).forEach(([value, label], index) => {
    const option = el("label");
    const input = el("input");
    input.type = "radio";
    input.name = "survey-type";
    input.value = value;
    input.checked = index === 0;
    option.append(input, document.createTextNode(label));
    types.append(option);
  });
  const body = document.querySelector("#map-table tbody");
  body.replaceChildren();
  upload.mapping.forEach((column) => {
    const row = el("tr", column.sensitive ? "is-sensitive" : "");
    const name = el("th", "", column.column);
    name.scope = "row";
    const samples = el("td", "map-samples");
    if (!column.samples.length) samples.append(el("span", "", "(empty)"));
    column.samples.forEach((value) => samples.append(el("span", "", value)));
    const use = el("td");
    const select = el("select");
    select.dataset.column = column.column;
    select.setAttribute("aria-label", `Use ${column.column} as`);
    if (column.sensitive) {
      select.add(new Option("Not loaded (race, gender, ethnicity or sex)", "ignore"));
      select.disabled = true;
    } else {
      Object.entries(upload.roles).forEach(([value, label]) => select.add(new Option(label, value)));
      select.value = column.guess;
    }
    use.append(select, el("span", "why", column.why));
    row.append(name, samples, use);
    body.append(row);
  });
  document.getElementById("survey-map-status").textContent = "";
  surveyMap.hidden = false;
  document.getElementById("survey-name").focus();
}

document.getElementById("survey-cancel").addEventListener("click", () => {
  surveyMap.hidden = true;
  // The file is not kept once the mapping is cancelled.
  if (surveyUpload) {
    fetch("/api/survey", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action: "cancel", upload: surveyUpload.id }),
    }).catch(() => {});
  }
  surveyUpload = null;
  document.getElementById("survey-status").textContent = "";
});

surveyMap.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!surveyUpload) return;
  const status = document.getElementById("survey-map-status");
  const choices = {};
  surveyMap.querySelectorAll("select[data-column]").forEach((select) => {
    choices[select.dataset.column] = select.value;
  });
  const type = surveyMap.querySelector("input[name=survey-type]:checked");
  status.textContent = "Saving the survey…";
  const button = document.getElementById("survey-save");
  button.disabled = true;
  try {
    const response = await fetch("/api/survey", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        action: "create",
        upload: surveyUpload.id,
        name: document.getElementById("survey-name").value,
        survey_question: document.getElementById("survey-question").value,
        question_type: type ? type.value : "",
        choices,
      }),
    });
    const payload = await response.json();
    if (!response.ok) {
      status.textContent = payload.error || "That survey could not be saved.";
      return;
    }
    surveyMap.hidden = true;
    surveyUpload = null;
    applySurveyPayload(payload);
    document.getElementById("survey-status").textContent =
      `Now using ${payload.library.name} · ${payload.library.n.toLocaleString()} comments. Next, approve the themes to count.`;
    openThemeBuilder();
  } catch {
    status.textContent = "The server did not answer. Check that it is still running.";
  } finally {
    button.disabled = false;
  }
});

function applySurveyPayload(payload) {
  datasets = payload.datasets || datasets;
  datasetId = payload.current || datasetId;
  if (payload.library) {
    libraryName = payload.library.name;
    latestModel = payload.library.model;
    renderLibrary(payload.library);
    if (!document.getElementById("chat").hidden) newChat();
  }
  renderDatasetMenu();
  renderSurveyList();
}

function renderSurveyList() {
  const list = document.getElementById("survey-list");
  list.replaceChildren();
  const saved = datasets.filter((item) => item.survey);
  if (!saved.length) return;
  list.append(el("h3", "", "Saved surveys"));
  saved.forEach((item) => {
    const row = el("div", "survey-row");
    const on = item.id === datasetId;
    row.append(el("span", "", `${item.name} · ${item.comments.toLocaleString()} rows${on ? " · in use" : ""}`));
    const remove = el("button", "", "Delete");
    remove.type = "button";
    remove.addEventListener("click", async () => {
      if (!window.confirm(`Delete ${item.name} and its uploaded file from this machine?`)) return;
      const response = await fetch("/api/survey", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action: "delete", id: item.id }),
      });
      const payload = await response.json();
      if (!response.ok) {
        document.getElementById("survey-status").textContent = payload.error || "That survey could not be deleted.";
        return;
      }
      document.getElementById("theme-builder").hidden = true;
      applySurveyPayload(payload);
    });
    row.append(remove);
    list.append(row);
  });
}

// Theme builder (5e): code suggests, the person renames, edits keywords, merges or rejects.
// Only approved themes are counted.
const themeBuilder = document.getElementById("theme-builder");
let themeState = null;

async function openThemeBuilder(refresh = false) {
  if (!String(datasetId).startsWith("survey:")) {
    themeBuilder.hidden = true;
    return;
  }
  themeBuilder.hidden = false;
  themeBuilder.replaceChildren(el("p", "import-status", refresh ? "Looking for themes again…" : "Looking for themes in the comments…"));
  try {
    const response = refresh
      ? await fetch("/api/themes", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ action: "suggest" }) })
      : await fetch("/api/themes");
    const payload = await response.json();
    if (!response.ok) {
      themeBuilder.replaceChildren(el("p", "import-status", payload.error || "Themes could not be read."));
      return;
    }
    themeState = payload;
    renderThemeBuilder();
  } catch {
    themeBuilder.replaceChildren(el("p", "import-status", "The server did not answer. Check that it is still running."));
  }
}

function themeDecision(card) {
  return {
    id: card.dataset.id,
    label: card.querySelector(".theme-label").value.trim(),
    keywords: card.querySelector(".theme-keywords").value.split(",").map((word) => word.trim()).filter(Boolean),
    status: card.querySelector(".theme-status").value === "merge" ? "suggested" : card.querySelector(".theme-status").value,
    merge_into: card.querySelector(".theme-status").value === "merge" ? card.querySelector(".theme-merge").value : "",
  };
}

function renderThemeBuilder() {
  const state = themeState;
  themeBuilder.replaceChildren();
  themeBuilder.append(el("h3", "", "4. Approve the themes to count"));
  themeBuilder.append(el("p", "lede", "Code found these themes from the words people use most. Rename them, edit the keywords (comma-separated), merge two into one, or reject them. Only approved themes are counted; until you save at least one, answers cover the number of comments (and yes/no, for a yes/no question) only."));
  const naming = state.naming || {};
  themeBuilder.append(el("p", "theme-naming-note", naming.on
    ? `Name suggestions use ${naming.connection || "the active connection"} (${naming.model || "its model"}) and send it at most ${naming.max_quotes} quotations from that theme. A suggested name is used only if you keep it and approve the theme.`
    : "LLM name suggestions are off. To turn them on, set THEME_NAMING=llm in .env and use a connection with a key."));
  const cards = el("div", "theme-cards");
  const live = (state.candidates || []).filter((item) => item.status !== "merged");
  live.forEach((item) => cards.append(themeCard(item, live, naming)));
  if (!live.length) cards.append(el("p", "import-status", "No themes stood out. Use “Suggest again” after the file changes, or add keywords to a theme yourself."));
  themeBuilder.append(cards);
  const status = el("p", "import-status", state.approved && state.approved.length
    ? `Counted now: ${state.approved.join(", ")}.`
    : "No theme is approved yet.");
  status.id = "theme-status";
  status.setAttribute("role", "status");
  const actions = el("div", "survey-actions");
  const save = el("button", "solid", "Save themes");
  save.type = "button";
  save.id = "theme-save";
  save.addEventListener("click", saveThemes);
  const again = el("button", "", "Suggest again");
  again.type = "button";
  again.addEventListener("click", () => openThemeBuilder(true));
  actions.append(save, again);
  themeBuilder.append(status, actions);
}

function themeCard(item, all, naming) {
  const card = el("article", `theme-card${item.status === "approved" ? " is-approved" : ""}${item.status === "rejected" ? " is-rejected" : ""}`);
  card.dataset.id = item.id;
  const head = el("header");
  const label = el("input", "theme-label");
  label.type = "text";
  label.value = item.label;
  label.setAttribute("aria-label", `Name of theme ${item.label}`);
  const count = el("span", "count", `${item.count.toLocaleString()} comments`);
  const choice = el("select", "theme-status");
  choice.setAttribute("aria-label", `Decision for ${item.label}`);
  [["suggested", "Not decided"], ["approved", "Approve"], ["rejected", "Reject"], ["merge", "Merge into…"]].forEach(([value, text]) => choice.add(new Option(text, value)));
  choice.value = item.status === "approved" || item.status === "rejected" ? item.status : "suggested";
  const merge = el("select", "theme-merge");
  merge.setAttribute("aria-label", `Merge ${item.label} into`);
  all.filter((other) => other.id !== item.id).forEach((other) => merge.add(new Option(other.label, other.id)));
  merge.hidden = true;
  choice.addEventListener("change", () => {
    merge.hidden = choice.value !== "merge";
    card.classList.toggle("is-approved", choice.value === "approved");
    card.classList.toggle("is-rejected", choice.value === "rejected");
  });
  head.append(label, count, choice, merge);
  card.append(head);
  const words = el("label", "keywords", "Keywords");
  const keywords = el("input", "theme-keywords");
  keywords.type = "text";
  keywords.value = (item.keywords || []).join(", ");
  words.append(keywords);
  card.append(words);
  const quotes = el("div", "theme-quotes");
  const showQuotes = (list) => {
    quotes.replaceChildren(...(list || []).map((quote) => el("blockquote", "", quote.text)));
  };
  showQuotes(item.quotes);
  const row = el("div", "row-actions");
  const recount = el("button", "", "Update count");
  recount.type = "button";
  recount.addEventListener("click", async () => {
    const list = keywords.value.split(",").map((word) => word.trim()).filter(Boolean);
    const response = await fetch("/api/themes", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ action: "preview", keywords: list }) });
    const payload = await response.json();
    if (!response.ok) return;
    count.textContent = `${payload.count.toLocaleString()} comments`;
    showQuotes(payload.quotes);
  });
  row.append(recount);
  if (naming.on) {
    const ask = el("button", "", "Suggest a name");
    ask.type = "button";
    ask.title = `Sends at most ${naming.max_quotes} quotations to ${naming.connection}`;
    const suggestion = el("span", "count");
    ask.addEventListener("click", async () => {
      suggestion.textContent = `Asking ${naming.connection}…`;
      const list = keywords.value.split(",").map((word) => word.trim()).filter(Boolean);
      const response = await fetch("/api/themes", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ action: "name", keywords: list }) });
      const payload = await response.json();
      if (!response.ok) {
        suggestion.textContent = payload.error || "No name came back.";
        return;
      }
      suggestion.textContent = `${payload.connection} suggests “${payload.suggested_name}” (from ${payload.quotes_sent} quotations). `;
      const use = el("button", "", "Use this name");
      use.type = "button";
      use.addEventListener("click", () => {
        label.value = payload.suggested_name;
        suggestion.textContent = "Name filled in. Approve the theme and save to use it.";
      });
      suggestion.append(use);
    });
    row.append(ask, suggestion);
  }
  card.append(quotes, row);
  return card;
}

async function saveThemes() {
  const status = document.getElementById("theme-status");
  const decisions = [...themeBuilder.querySelectorAll(".theme-card")].map(themeDecision);
  status.textContent = "Saving…";
  const response = await fetch("/api/themes", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ action: "save", decisions }) });
  const payload = await response.json();
  if (!response.ok) {
    status.textContent = payload.error || "The themes could not be saved.";
    return;
  }
  themeState = payload;
  renderThemeBuilder();
  if (payload.library) renderLibrary(payload.library);
  document.getElementById("theme-status").textContent = payload.approved.length
    ? `Saved. Counted now: ${payload.approved.join(", ")}.`
    : "Saved. No theme is approved, so answers do not rank themes.";
}

let connections = { active: "", connections: [] };
let connAddMode = false;

async function loadConnections() {
  const data = await fetch("/api/connections").then((item) => item.json());
  connections = data && data.connections ? data : { active: "", connections: [] };
  connAddMode = false;
  renderConnections();
}

function activeConnection() {
  return (connections.connections || []).find((conn) => conn.id === connections.active) || null;
}

function renderConnections() {
  const select = document.getElementById("conn-select");
  if (!select) return;
  const list = connections.connections || [];
  select.replaceChildren();
  list.forEach((conn) => {
    const place = conn.location === "local" ? "on this laptop" : "outside service";
    select.add(new Option(`${conn.name} — ${place}`, conn.id));
  });
  select.value = connAddMode ? "" : connections.active;
  renderConnLocation();
  renderConnForm();
}

function renderConnLocation() {
  const line = document.getElementById("conn-location");
  if (!line) return;
  if (connAddMode) {
    line.textContent = "A localhost or 127.0.0.1 endpoint runs on this laptop. Any other endpoint sends quotes and counts to an outside service.";
    return;
  }
  const conn = activeConnection();
  if (!conn) {
    line.textContent = "";
    return;
  }
  line.textContent = conn.location === "local"
    ? "Runs on this laptop. Quotes and counts stay on this machine."
    : "Sends quotes and counts to an outside service.";
}

function renderConnForm() {
  const title = document.getElementById("conn-form-title");
  const nameInput = document.getElementById("conn-name");
  const baseInput = document.getElementById("base-url");
  const modelInput = document.getElementById("model-name");
  const keyInput = document.getElementById("api-key");
  const cancel = document.getElementById("conn-cancel");
  const del = document.getElementById("conn-delete");
  const save = document.getElementById("conn-save");
  if (!title || !nameInput) return;
  keyInput.value = "";
  if (connAddMode) {
    title.textContent = "New connection";
    nameInput.value = "";
    baseInput.value = "https://api.openai.com/v1";
    modelInput.value = "";
    keyInput.placeholder = "Paste the LLM key";
    cancel.hidden = false;
    del.disabled = true;
    save.textContent = "Add connection";
    return;
  }
  const conn = activeConnection();
  if (!conn) return;
  title.textContent = `Edit \u201c${conn.name}\u201d`;
  nameInput.value = conn.name;
  baseInput.value = conn.base_url;
  modelInput.value = conn.model;
  keyInput.placeholder = conn.has_key
    ? `Key saved \u2022\u2022\u2022\u2022${conn.hint} — paste a new one to replace it`
    : "Paste the LLM key";
  cancel.hidden = true;
  del.disabled = (connections.connections || []).length <= 1;
  save.textContent = "Save connection";
}

async function postConnection(action, extra) {
  const status = document.getElementById("settings-status");
  const response = await fetch("/api/connections", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ action, ...(extra || {}) }),
  });
  const payload = await response.json();
  if (!response.ok) {
    if (status) status.textContent = payload.error || "That connection change did not work.";
    return null;
  }
  connections = payload;
  connAddMode = false;
  renderConnections();
  return payload;
}

async function afterConnectionChange(message) {
  const library = await fetch("/api/library").then((item) => item.json());
  libraryName = library.name;
  latestModel = library.model;
  renderModel(library.model, true);
  modelSynced = true;
  modelsChecked = false;
  sideStatus();
  applyHint();
  await loadModels();
  renderConnForm();
  const status = document.getElementById("settings-status");
  if (status && message) status.textContent = message;
}

document.getElementById("conn-select").addEventListener("change", async (event) => {
  const id = event.target.value;
  if (!id || id === connections.active) return;
  const payload = await postConnection("activate", { id });
  if (!payload) {
    renderConnections();
    return;
  }
  const conn = activeConnection();
  await afterConnectionChange(conn ? `Now using \u201c${conn.name}\u201d.` : "Connection switched.");
});

document.getElementById("conn-add").addEventListener("click", () => {
  connAddMode = true;
  renderConnections();
  document.getElementById("settings-status").textContent = "";
  document.getElementById("conn-name").focus();
});

document.getElementById("conn-cancel").addEventListener("click", () => {
  connAddMode = false;
  renderConnections();
  document.getElementById("settings-status").textContent = "";
});

document.getElementById("conn-delete").addEventListener("click", async () => {
  if (connAddMode) return;
  const conn = activeConnection();
  if (!conn) return;
  const name = conn.name;
  const payload = await postConnection("delete", { id: conn.id });
  if (!payload) return;
  await afterConnectionChange(`Removed \u201c${name}\u201d.`);
});

document.getElementById("settings").addEventListener("submit", async (event) => {
  event.preventDefault();
  const fields = {
    name: document.getElementById("conn-name").value,
    base_url: document.getElementById("base-url").value,
    model: document.getElementById("model-name").value,
    api_key: document.getElementById("api-key").value,
  };
  let payload;
  if (connAddMode) {
    payload = await postConnection("add", fields);
  } else {
    const conn = activeConnection();
    if (!conn) return;
    payload = await postConnection("edit", { id: conn.id, ...fields });
  }
  if (!payload) return;
  await afterConnectionChange("Connection saved.");
});

document.getElementById("clear-key").addEventListener("click", async () => {
  if (connAddMode) {
    document.getElementById("api-key").value = "";
    return;
  }
  const conn = activeConnection();
  if (!conn) return;
  const payload = await postConnection("edit", { id: conn.id, clear_key: true });
  if (!payload) return;
  await afterConnectionChange("Key removed. Chat will use the filtered counts.");
});

async function saveSettings(body, options) {
  const silent = options && options.silent;
  const status = document.getElementById("settings-status");
  const response = await fetch("/api/settings", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const payload = await response.json();
  latestModel = { ...latestModel, ...payload };
  if (!silent) {
    status.textContent = payload.has_key ? "LLM key saved." : "LLM key removed. Chat will use the filtered counts.";
    document.getElementById("api-key").value = "";
    renderModel(payload, false);
  } else {
    document.getElementById("model-name").value = payload.model;
  }
  setChatModel(payload.model);
  const library = await fetch("/api/library").then((item) => item.json());
  libraryName = library.name;
  latestModel = library.model;
  if (!silent) modelsChecked = false;
  sideStatus();
  applyHint();
  if (!silent) loadModels();
}

const SIDEBAR_KEY = "uds-sidebar";

function applySidebar(collapsed) {
  document.querySelector(".app").classList.toggle("is-collapsed", collapsed);
  const toggle = document.getElementById("sidebar-toggle");
  toggle.setAttribute("aria-expanded", collapsed ? "false" : "true");
  toggle.setAttribute("aria-label", collapsed ? "Show menu" : "Hide menu");
  const label = toggle.querySelector(".sidebar-toggle-label");
  if (label) label.textContent = collapsed ? "Show menu" : "Hide menu";
}

document.getElementById("sidebar-toggle").addEventListener("click", () => {
  const collapsed = !document.querySelector(".app").classList.contains("is-collapsed");
  applySidebar(collapsed);
  try {
    localStorage.setItem(SIDEBAR_KEY, collapsed ? "collapsed" : "open");
  } catch (error) {
    /* storage may be unavailable; the choice just will not persist */
  }
});

(function restoreSidebar() {
  let stored = null;
  try {
    stored = localStorage.getItem(SIDEBAR_KEY);
  } catch (error) {
    stored = null;
  }
  if (stored === "collapsed") applySidebar(true);
})();

function setGreeting() {
  const hour = new Date().getHours();
  const part = hour < 12 ? "morning" : hour < 17 ? "afternoon" : "evening";
  const greeting = document.getElementById("greeting");
  if (greeting) greeting.textContent = `Good ${part}`;
}

setGreeting();

loadLibrary().then(loadDatasets).then(loadModels).then(loadHistory).catch(() => {
  hint.textContent = "The page could not finish loading. Check that the server is running.";
});
