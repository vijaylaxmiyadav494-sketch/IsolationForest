"use strict";

const $ = id => document.getElementById(id);
const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const JSON_HEADERS = { "Content-Type": "application/json" };
const DEBOUNCE_MS = 250;

const state = { source: null, datasetId: null, columns: [], data: {}, result: null };
let debounceTimer = null, inflight = null, requestSeq = 0;

/* ---------- helpers ---------- */

async function api(path, options) {
  const response = await fetch(path, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw Object.assign(new Error(body.error || `Request failed (${response.status})`), { status: response.status });
  return body;
}

function setStatus(message, isError = false) {
  const el = $("status");
  el.textContent = message;
  el.className = isError ? "error" : "";
}

const el = (tag, props = {}, text) => Object.assign(document.createElement(tag), props, text !== undefined ? { textContent: text } : {});
const safeLabel = name => name.replace(/[%<>{}]/g, "");  // keeps column names from breaking Plotly hover templates
const selectedFeatures = () => [...document.querySelectorAll("#features input:checked")].map(i => i.value);

/* ---------- data loading ---------- */

function uploadSource() {
  const { source } = state;
  if (source.type === "file") {
    const form = new FormData();
    form.append("file", source.file);
    return api("/api/upload", { method: "POST", body: form });
  }
  return api("/api/upload", { method: "POST", headers: JSON_HEADERS, body: JSON.stringify({ example: source.id }) });
}

async function loadSource(source) {
  state.source = source;
  setStatus("Loading data…");
  try {
    const dataset = await uploadSource();
    Object.assign(state, { datasetId: dataset.dataset_id, columns: dataset.columns, data: dataset.data, result: null });
    showDatasetControls(dataset);
    scheduleDetect(0);
  } catch (error) {
    setStatus(error.message, true);
  }
}

function showDatasetControls(dataset) {
  const skipped = dataset.skipped.length ? ` Ignored non-numeric: ${dataset.skipped.join(", ")}.` : "";
  $("dataset-info").textContent = `${dataset.name}: ${dataset.n_rows.toLocaleString()} rows, ${dataset.columns.length} numeric columns.${skipped}`;

  $("features").replaceChildren(...dataset.columns.map(column => {
    const box = el("input", { type: "checkbox", value: column, checked: true });
    box.addEventListener("change", () => scheduleDetect(DEBOUNCE_MS));
    const label = el("label", { className: "inline" });
    label.append(box, column);
    return label;
  }));
  for (const [id, index] of [["x", 0], ["y", 1]]) {
    $(id).replaceChildren(...dataset.columns.map(column => el("option", { value: column }, column)));
    $(id).value = dataset.columns[index];
  }
  $("feature-section").hidden = $("param-section").hidden = false;
}

/* ---------- detection ---------- */

function scheduleDetect(delay) {
  clearTimeout(debounceTimer);
  debounceTimer = setTimeout(() => detect(), delay);
}

async function detect(retry = true) {
  const features = selectedFeatures();
  if (!features.length) return setStatus("Select at least one column for the model.", true);

  inflight?.abort();
  inflight = new AbortController();
  const seq = ++requestSeq;
  setStatus("Running Isolation Forest…");
  try {
    const result = await api("/api/detect", {
      method: "POST", headers: JSON_HEADERS, signal: inflight.signal,
      body: JSON.stringify({
        dataset_id: state.datasetId, features,
        contamination: $("auto").checked ? "auto" : Number($("contamination").value),
        n_estimators: Number($("n-estimators").value),
      }),
    });
    if (seq !== requestSeq) return;  // a newer request superseded this one
    state.result = result;
    setStatus("");
    render();
  } catch (error) {
    if (error.name === "AbortError") return;
    if (error.status === 410 && retry) {  // server forgot the dataset: re-upload silently and retry once
      try { state.datasetId = (await uploadSource()).dataset_id; return detect(false); }
      catch (reuploadError) { error = reuploadError; }
    }
    setStatus(error.message, true);
  }
}

/* ---------- rendering ---------- */

function baseLayout(extra = {}) {
  return {
    margin: { l: 55, r: 15, t: 30, b: 45 }, paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
    font: { color: css("--fg"), size: 12 }, legend: { orientation: "h", y: 1.1 },
    xaxis: { gridcolor: css("--line"), zerolinecolor: css("--line") },
    yaxis: { gridcolor: css("--line"), zerolinecolor: css("--line") }, ...extra,
  };
}

function render() {
  if (typeof Plotly === "undefined") return setStatus("Plotly.js could not be loaded (check your internet connection).", true);
  renderCards();
  renderScatter();
  renderHistogram();
  renderTop();
}

function renderCards() {
  const r = state.result;
  const cards = [
    ["Rows analysed", r.n_rows.toLocaleString(), ""],
    ["Anomalies flagged", `${r.n_anomalies} (${(100 * r.n_anomalies / r.n_rows).toFixed(1)}%)`, "anomaly"],
    ["Score threshold", r.threshold.toFixed(3), ""],
    ["Rows with imputed values", String(r.n_imputed_rows), ""],
  ];
  $("cards").replaceChildren(...cards.map(([label, value, cls]) => {
    const card = el("div", { className: `card ${cls}` });
    card.append(el("b", {}, value), el("span", {}, label));
    return card;
  }));
}

function renderScatter() {
  const { labels, scores } = state.result;
  const [xName, yName] = [$("x").value, $("y").value];
  const xs = state.data[xName], ys = state.data[yName];
  const groups = [{ x: [], y: [], meta: [], s: [] }, { x: [], y: [], meta: [], s: [] }];  // normal, anomaly
  labels.forEach((flag, i) => {
    const g = groups[flag];
    g.x.push(xs[i]); g.y.push(ys[i]); g.meta.push([i, scores[i]]); g.s.push(scores[i]);
  });

  const hover = name => `Row %{customdata[0]}<br>Anomaly score %{customdata[1]:.3f}<br>${safeLabel(xName)}: %{x}<br>${safeLabel(yName)}: %{y}<extra>${name}</extra>`;
  const [normal, anomaly] = groups;
  const normalMarker = $("shade").checked
    ? { color: normal.s, colorscale: [[0, "#bfdbfe"], [1, "#1d4ed8"]], cmin: scores.reduce((a, b) => Math.min(a, b), Infinity), cmax: state.result.threshold, size: 6, opacity: 0.85 }
    : { color: css("--normal"), size: 6, opacity: 0.65 };

  Plotly.react("scatter", [
    { type: "scattergl", mode: "markers", name: "Normal", x: normal.x, y: normal.y, customdata: normal.meta, marker: normalMarker, hovertemplate: hover("Normal") },
    { type: "scattergl", mode: "markers", name: "Anomaly", x: anomaly.x, y: anomaly.y, customdata: anomaly.meta,
      marker: { color: css("--anomaly"), size: 10, symbol: "diamond", line: { color: "#fff", width: 1 } }, hovertemplate: hover("Anomaly") },
  ], baseLayout({
    title: { text: "Data points (anomalies in red)", font: { size: 14 } },
    xaxis: { title: xName, gridcolor: css("--line"), zerolinecolor: css("--line") },
    yaxis: { title: yName, gridcolor: css("--line"), zerolinecolor: css("--line") },
    uirevision: `${state.datasetId}|${xName}|${yName}`,  // keep zoom while sliders move
  }), { responsive: true, displaylogo: false });
}

function renderHistogram() {
  const { labels, scores, threshold } = state.result;
  const pick = flag => scores.filter((_, i) => labels[i] === flag);
  const trace = (flag, name, color) => ({ type: "histogram", name, x: pick(flag), marker: { color }, opacity: 0.8, nbinsx: 40 });
  Plotly.react("hist", [trace(0, "Normal", css("--normal")), trace(1, "Anomaly", css("--anomaly"))], baseLayout({
    title: { text: "Anomaly score distribution", font: { size: 14 } }, barmode: "overlay",
    xaxis: { title: "Anomaly score (higher = more anomalous)", gridcolor: css("--line") },
    yaxis: { title: "Rows", gridcolor: css("--line") },
    shapes: [{ type: "line", x0: threshold, x1: threshold, y0: 0, y1: 1, yref: "paper", line: { dash: "dash", color: css("--fg"), width: 1.5 } }],
    annotations: [{ x: threshold, y: 1, yref: "paper", text: "threshold", showarrow: false, xanchor: "left", font: { size: 11 } }],
  }), { responsive: true, displaylogo: false });
}

function renderTop() {
  const header = el("tr");
  header.append(...["Row", "Score", "Driver", "z", "Flagged"].map(h => el("th", {}, h)));
  const rows = state.result.top.map(t => {
    const tr = el("tr");
    tr.append(el("td", {}, String(t.row)), el("td", {}, t.score.toFixed(3)), el("td", {}, t.feature),
              el("td", {}, t.z.toFixed(1)), el("td", { className: t.flagged ? "flag" : "" }, t.flagged ? "yes" : "no"));
    return tr;
  });
  $("top").replaceChildren(header, ...rows);
  $("top-panel").hidden = false;
}

/* ---------- wiring ---------- */

async function init() {
  try {
    const examples = await api("/api/examples");
    $("examples").replaceChildren(...examples.map(example => {
      const button = el("button", { className: "chip", type: "button" }, example.title);
      button.append(el("small", {}, example.description));
      button.addEventListener("click", () => {
        document.querySelectorAll(".chip").forEach(c => c.classList.toggle("active", c === button));
        loadSource({ type: "example", id: example.id });
      });
      return button;
    }));
    $("examples").firstChild.click();  // show something immediately
  } catch (error) {
    setStatus(error.message, true);
  }
}

function handleFile(file) {
  if (!file) return;
  document.querySelectorAll(".chip").forEach(c => c.classList.remove("active"));
  loadSource({ type: "file", file });
}

$("file").addEventListener("change", event => handleFile(event.target.files[0]));
const drop = $("drop");
["dragenter", "dragover"].forEach(type => drop.addEventListener(type, e => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach(type => drop.addEventListener(type, e => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", event => handleFile(event.dataTransfer.files[0]));

$("contamination").addEventListener("input", () => {
  $("cont-out").textContent = `${(100 * $("contamination").value).toFixed(1)}%`;
  scheduleDetect(DEBOUNCE_MS);
});
$("n-estimators").addEventListener("input", () => {
  $("trees-out").textContent = $("n-estimators").value;
  scheduleDetect(DEBOUNCE_MS);
});
$("auto").addEventListener("change", () => {
  $("contamination").disabled = $("auto").checked;
  $("cont-out").textContent = $("auto").checked ? "auto" : `${(100 * $("contamination").value).toFixed(1)}%`;
  scheduleDetect(0);
});
["x", "y", "shade"].forEach(id => $(id).addEventListener("change", () => state.result && renderScatter()));
window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => state.result && render());

init();
