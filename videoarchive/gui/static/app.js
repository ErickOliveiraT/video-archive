"use strict";
// VideoArchive GUI — no dependencies. All untrusted text (file names, names
// stored inside videos) is inserted with textContent, never innerHTML.

const TOKEN = document.querySelector('meta[name="va-token"]').content;
const $ = (s) => document.querySelector(s);

// ---------------------------------------------------------------- helpers
function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k in el && typeof v !== "string") el[k] = v;
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const c of kids.flat()) if (c != null && c !== false) el.append(c instanceof Node ? c : String(c));
  return el;
}

async function api(method, path, body) {
  const r = await fetch("/api/" + path, {
    method, headers: { "X-VA-Token": TOKEN, ...(body ? { "Content-Type": "application/json" } : {}) },
    body: body ? JSON.stringify(body) : undefined,
  });
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.error || `HTTP ${r.status}`);
  return j;
}

function upload(jobId, file, name, onProgress) {
  return new Promise((resolve, reject) => {
    const x = new XMLHttpRequest();
    x.open("PUT", `/api/jobs/${jobId}/files?name=${encodeURIComponent(name)}`);
    x.setRequestHeader("X-VA-Token", TOKEN);
    x.setRequestHeader("Content-Type", "application/octet-stream");
    x.upload.onprogress = (e) => onProgress(e.loaded);
    x.onload = () => (x.status < 300 ? resolve() : reject(new Error(safeErr(x.responseText) || `HTTP ${x.status}`)));
    x.onerror = () => reject(new Error("falha de rede no envio"));
    x.onabort = () => reject(new Error("envio cancelado"));
    x.send(file);
    upload.current = x;
  });
}
function safeErr(t) { try { return JSON.parse(t).error; } catch { return ""; } }

const fmtBytes = (n) => {
  if (n == null) return "—";
  const u = ["B", "KB", "MB", "GB", "TB"]; let i = 0;
  while (n >= 1024 && i < u.length - 1) { n /= 1024; i++; }
  return (i ? n.toLocaleString("pt-BR", { minimumFractionDigits: n < 10 ? 2 : 1, maximumFractionDigits: n < 10 ? 2 : 1 }) : n) + " " + u[i];
};
const fmtDur = (s) => {
  if (s == null || !isFinite(s)) return "—";
  s = Math.round(s);
  const hh = Math.floor(s / 3600), mm = Math.floor((s % 3600) / 60), ss = s % 60;
  return hh ? `${hh}h${String(mm).padStart(2, "0")}m` : mm ? `${mm}m${String(ss).padStart(2, "0")}s` : `${ss}s`;
};
const fmtNum = (n) => (n == null ? "—" : n.toLocaleString("pt-BR"));
const fmtPct = (f) => (f * 100).toLocaleString("pt-BR", { maximumFractionDigits: 1 }) + "%";
const fmtDate = (t) => new Date(t * 1000).toLocaleString("pt-BR", { dateStyle: "short", timeStyle: "short" });
const sci = (x) => (x == null ? "—" : x === 0 ? "0" : x.toExponential(2));

let PROFILES = null;

// ---------------------------------------------------------------- tabs
document.querySelectorAll(".tabs button").forEach((b) =>
  b.addEventListener("click", () => showTab(b.dataset.tab)));
function showTab(name) {
  document.querySelectorAll(".tabs button").forEach((b) => b.setAttribute("aria-selected", b.dataset.tab === name));
  document.querySelectorAll(".tab").forEach((t) => (t.hidden = t.id !== "tab-" + name));
  if (name === "history") loadHistory();
  location.hash = name;
}

// ---------------------------------------------------------------- encode: file selection
const enc = { files: [], estimates: null, est_t: 0 };

function addFiles(list) {
  const seen = new Set(enc.files.map((f) => f.rel));
  for (const { file, rel } of list) {
    if (!seen.has(rel)) { enc.files.push({ file, rel }); seen.add(rel); }
  }
  renderFiles();
}

$("#enc-files").addEventListener("change", (e) => {
  addFiles([...e.target.files].map((f) => ({ file: f, rel: f.name }))); e.target.value = "";
});
$("#enc-folder").addEventListener("change", (e) => {
  addFiles([...e.target.files].map((f) => ({ file: f, rel: f.webkitRelativePath || f.name }))); e.target.value = "";
});
$("#enc-clear").addEventListener("click", () => { enc.files = []; renderFiles(); });

function setupDrop(zone, onFiles) {
  zone.addEventListener("dragover", (e) => { e.preventDefault(); zone.classList.add("over"); });
  zone.addEventListener("dragleave", () => zone.classList.remove("over"));
  zone.addEventListener("drop", async (e) => {
    e.preventDefault(); zone.classList.remove("over");
    const entries = [...e.dataTransfer.items].map((i) => i.webkitGetAsEntry && i.webkitGetAsEntry()).filter(Boolean);
    if (entries.length) {
      const out = [];
      for (const en of entries) await walkEntry(en, "", out);
      onFiles(out);
    } else {
      onFiles([...e.dataTransfer.files].map((f) => ({ file: f, rel: f.name })));
    }
  });
}
async function walkEntry(entry, prefix, out) {
  if (entry.isFile) {
    const file = await new Promise((res, rej) => entry.file(res, rej));
    out.push({ file, rel: prefix + entry.name });
  } else if (entry.isDirectory) {
    const reader = entry.createReader();
    let batch;
    do {
      batch = await new Promise((res, rej) => reader.readEntries(res, rej));
      for (const c of batch) await walkEntry(c, prefix + entry.name + "/", out);
    } while (batch.length);
  }
}
setupDrop($("#enc-drop"), addFiles);

function renderFiles() {
  const ul = $("#enc-list");
  ul.replaceChildren(...enc.files.map((f, i) => h("li", {},
    h("span", { class: "name", title: f.rel }, f.rel),
    h("span", { class: "size" }, fmtBytes(f.file.size)),
    h("button", { class: "x", title: "remover", onclick: () => { enc.files.splice(i, 1); renderFiles(); } }, "×"))));
  const total = enc.files.reduce((a, f) => a + f.file.size, 0);
  $("#enc-list-wrap").hidden = !enc.files.length;
  $("#enc-count").textContent = `${enc.files.length} arquivo(s), ${fmtBytes(total)}`;
  $("#enc-go").disabled = !enc.files.length;
  $("#enc-hint").textContent = enc.files.length ? "" : "Escolha pelo menos um arquivo.";
  if (enc.files.length === 1 && $("#enc-zipname").dataset.touched !== "1") {
    $("#enc-zipname").value = enc.files[0].rel.split("/")[0].replace(/\.[^.]*$/, "") + ".zip";
  }
  refreshEstimates(total);
}
$("#enc-zipname").addEventListener("input", (e) => (e.target.dataset.touched = "1"));

async function refreshEstimates(total) {
  const t = ++enc.est_t;
  enc.estimates = null;
  if (total > 0) {
    try {
      const est = await api("GET", `estimate?size=${total}`);
      if (t !== enc.est_t) return;
      enc.estimates = Object.fromEntries(est.map((e) => [e.profile, e]));
    } catch { /* estimates are optional */ }
  }
  renderProfiles();
}

function renderProfiles() {
  if (!PROFILES) return;
  const box = $("#enc-profiles");
  const checked = box.querySelector("input:checked")?.value || localStorage.getItem("va-profile") || PROFILES.default;
  box.replaceChildren(...PROFILES.profiles.map((p) => {
    const e = enc.estimates && enc.estimates[p.name];
    let estNode = h("span", { class: "est muted" }, "");
    if (e) {
      const warn = e.duration_s > PROFILES.youtube_max_s ? "acima do limite de 12 h do YouTube"
        : e.duration_s > PROFILES.youtube_unverified_s ? "> 15 min: exige conta do YouTube verificada" : "";
      estNode = h("span", { class: "est" }, h("b", {}, fmtDur(e.duration_s) + " de vídeo"),
        h("span", { class: "muted small" }, `${fmtBytes(e.payload_per_frame)}/quadro`),
        warn ? h("div", { class: "small", style: null }, h("span", { class: "tag bad" }, warn)) : null);
    }
    return h("label", { class: "profile" },
      h("input", { type: "radio", name: "profile", value: p.name, checked: p.name === checked,
        onchange: () => localStorage.setItem("va-profile", p.name) }),
      h("span", {}, h("span", { class: "title" }, p.label), " ", h("code", { class: "muted" }, p.name)),
      estNode,
      h("span", { class: "desc" }, p.description),
      h("span", { class: "tech" }, `${p.resolution} · ${p.fps} fps · célula ${p.cell} px · ${p.levels} níveis · cada quadro ${p.hold}× · RS ${p.inner_nsym} B de paridade · ${Math.round(p.outer_ratio * 100)}% de quadros de paridade`));
  }));
}

// ---------------------------------------------------------------- encode: run
$("#enc-go").addEventListener("click", async () => {
  const profile = $("#enc-profiles input:checked")?.value || PROFILES.default;
  const files = enc.files.slice();
  const total = files.reduce((a, f) => a + f.file.size, 0);
  $("#enc-go").disabled = true;
  let job;
  try {
    job = await api("POST", "jobs", { kind: "encode", profile, zip_name: $("#enc-zipname").value,
      compress: $("#enc-compress").checked });
  } catch (err) { alertPanel("#enc-progress", err.message); $("#enc-go").disabled = false; return; }
  showRunning("encode", job.id, { uploadTotal: total });
  let sent = 0;
  try {
    for (const f of files) {
      if (runs.encode?.cancelled) throw new Error("envio cancelado");
      await upload(job.id, f.file, f.rel, (loaded) => updateUpload("encode", sent + loaded, total));
      sent += f.file.size;
    }
    await api("POST", `jobs/${job.id}/start`);
  } catch (err) {
    if (!runs.encode?.cancelled) runs.encode.uploadError = err.message;
    api("POST", `jobs/${job.id}/cancel`).catch(() => {});
  }
  runs.encode && (runs.encode.uploading = false);
  poll("encode");
});

// ---------------------------------------------------------------- decode
const dec = { file: null };
$("#dec-file").addEventListener("change", (e) => { if (e.target.files[0]) pickVideo(e.target.files[0]); });
setupDrop($("#dec-drop"), (list) => list[0] && pickVideo(list[0].file));
function pickVideo(f) {
  dec.file = f; $("#dec-path").value = "";
  $("#dec-picked").hidden = false;
  $("#dec-picked").textContent = `${f.name} (${fmtBytes(f.size)})`;
  updDecBtn();
}
$("#dec-path").addEventListener("input", () => {
  if ($("#dec-path").value.trim()) { dec.file = null; $("#dec-picked").hidden = true; }
  updDecBtn();
});
function updDecBtn() {
  const ok = !!dec.file || !!$("#dec-path").value.trim();
  $("#dec-go").disabled = !ok;
  $("#dec-hint").textContent = ok ? "" : "Escolha um vídeo ou digite um caminho.";
}

$("#dec-go").addEventListener("click", async () => {
  const local = $("#dec-path").value.trim();
  $("#dec-go").disabled = true;
  let job;
  try {
    job = await api("POST", "jobs", { kind: "decode", local_path: local || null });
  } catch (err) { alertPanel("#dec-progress", err.message); updDecBtn(); return; }
  if (local) { showRunning("decode", job.id, { params: { uploaded: false } }); poll("decode"); return; }
  const f = dec.file;
  showRunning("decode", job.id, { uploadTotal: f.size });
  try {
    await upload(job.id, f, f.name, (loaded) => updateUpload("decode", loaded, f.size));
    await api("POST", `jobs/${job.id}/start`);
  } catch (err) {
    if (!runs.decode?.cancelled) runs.decode.uploadError = err.message;
    api("POST", `jobs/${job.id}/cancel`).catch(() => {});
  }
  runs.decode && (runs.decode.uploading = false);
  poll("decode");
});

// ---------------------------------------------------------------- progress view
const runs = {};  // kind -> {id, uploading, uploadDone, uploadTotal, timer, cancelled}
const STEPS = {
  encode: [["upload", "Envio"], ["zip", "Compactação"], ["plan", "Correção de erros"], ["render", "Geração do vídeo"], ["done", "Pronto"]],
  decode: [["upload", "Envio"], ["probe", "Análise"], ["read", "Leitura dos quadros"], ["fec", "Correção e verificação"], ["done", "Pronto"]],
};

function showRunning(kind, id, { uploadTotal, params }) {
  runs[kind] = { id, uploading: uploadTotal != null, uploadDone: 0, uploadTotal, cancelled: false };
  localStorage.setItem("va-run-" + kind, id);
  $(kind === "encode" ? "#enc-form" : "#dec-form").hidden = true;
  const panel = $(kind === "encode" ? "#enc-progress" : "#dec-progress");
  panel.hidden = false;
  renderProgress(kind, uploadTotal != null
    ? { state: "uploading", phase: "upload", fraction: 0, message: "enviando arquivos" }
    : { state: "queued", phase: "", fraction: 0, message: "iniciando", params });
}

function updateUpload(kind, done, total) {
  const r = runs[kind]; if (!r) return;
  r.uploadDone = done;
  renderProgress(kind, { state: "uploading", phase: "upload", fraction: total ? done / total : 0,
    message: `enviando: ${fmtBytes(done)} de ${fmtBytes(total)}` });
}

function renderProgress(kind, job) {
  const panel = $(kind === "encode" ? "#enc-progress" : "#dec-progress");
  const steps = STEPS[kind].filter(([k]) => k !== "upload" || job.params?.uploaded !== false);
  const cur = job.state === "done" ? "done" : job.phase || "upload";
  const curIdx = steps.findIndex(([k]) => k === cur);
  const indeterminate = ["zip", "plan", "probe", "fec"].includes(job.phase) && !(job.phase === "zip" && job.total);
  const bar = h("div", { class: "bar" + (indeterminate ? " indet" : "") }, h("span"));
  bar.firstChild.style.width = (Math.min(1, job.fraction || 0) * 100).toFixed(1) + "%";
  const detail = [];
  if (job.phase === "render" && job.total) detail.push(`quadro ${fmtNum(job.done)} de ${fmtNum(job.total)}`);
  if (job.phase === "read" && job.total) detail.push(`${fmtNum(job.done)} de ~${fmtNum(job.total)} quadros`);
  panel.replaceChildren(
    h("ul", { class: "steps" }, steps.map(([k, label], i) =>
      h("li", { class: i < curIdx ? "done" : i === curIdx ? "active" : "" }, label))),
    h("div", { class: "progress-msg" }, capital(job.message || "")),
    bar,
    h("div", { class: "progress-line" },
      h("span", {}, indeterminate ? "" : fmtPct(job.fraction || 0), detail.length ? " · " + detail.join(" · ") : ""),
      h("span", {}, job.elapsed ? `decorrido ${fmtDur(job.elapsed)}` : "", job.eta ? ` · faltam ~${fmtDur(job.eta)}` : "")),
    h("div", { class: "actions" },
      h("button", { class: "btn danger", onclick: () => cancelRun(kind) }, "Cancelar")));
}
const capital = (s) => s.charAt(0).toUpperCase() + s.slice(1);

async function cancelRun(kind) {
  const r = runs[kind]; if (!r) return;
  r.cancelled = true;
  if (r.uploading && upload.current) upload.current.abort();
  try { await api("POST", `jobs/${r.id}/cancel`); } catch { /* ignore */ }
}

async function poll(kind) {
  const r = runs[kind]; if (!r) return;
  clearTimeout(r.timer);
  let job;
  try { job = await api("GET", `jobs/${r.id}`); } catch (err) {
    r.timer = setTimeout(() => poll(kind), 2000); return;
  }
  if (r.uploadError && job.state !== "done") job = { ...job, state: "failed", error: r.uploadError };
  if (job.state === "uploading" && !r.uploading) {  // page reloaded mid-upload: the upload is gone
    api("POST", `jobs/${r.id}/cancel`).catch(() => {});
    job = { ...job, state: "failed", error: "o envio foi interrompido (a página foi recarregada)" };
  }
  if (["done", "failed", "cancelled"].includes(job.state)) {
    localStorage.removeItem("va-run-" + kind);
    renderResult(kind, job);
    return;
  }
  if (job.state !== "uploading") renderProgress(kind, job);
  r.timer = setTimeout(() => poll(kind), 700);
}

function alertPanel(sel, msg) {
  const p = $(sel); p.hidden = false;
  p.replaceChildren(h("div", { class: "banner bad" }, h("b", {}, "Erro"), msg));
}

function newRun(kind) {
  delete runs[kind];
  $(kind === "encode" ? "#enc-progress" : "#dec-progress").hidden = true;
  $(kind === "encode" ? "#enc-form" : "#dec-form").hidden = false;
  if (kind === "encode") { $("#enc-go").disabled = !enc.files.length; } else updDecBtn();
}

// ---------------------------------------------------------------- results
function renderResult(kind, job) {
  const panel = $(kind === "encode" ? "#enc-progress" : "#dec-progress");
  panel.hidden = false;
  $(kind === "encode" ? "#enc-form" : "#dec-form").hidden = true;
  const again = h("button", { class: "btn", onclick: () => newRun(kind) },
    kind === "encode" ? "Codificar outros arquivos" : "Decodificar outro vídeo");
  if (job.state === "cancelled") {
    panel.replaceChildren(h("div", { class: "banner warn" }, h("b", {}, "Cancelado")), h("div", { class: "actions" }, again));
    return;
  }
  if (job.state === "failed") {
    const parts = [h("div", { class: "banner bad" }, h("b", {}, "Falhou"), job.error || "erro desconhecido")];
    if (kind === "decode" && job.result?.stats) parts.push(...decodeDetails(job));
    panel.replaceChildren(...parts.filter(Boolean), h("div", { class: "actions" }, again));
    return;
  }
  panel.replaceChildren(...(kind === "encode" ? encodeResult(job) : decodeResult(job)).filter(Boolean),
    h("div", { class: "actions" }, again));
}

function dl(job, what, label, primary, small) {
  return h("a", { class: "btn" + (primary ? " primary" : "") + (small ? " small" : ""), href: `/api/jobs/${job.id}/download/${what}?token=${TOKEN}` }, label);
}
function revealBtn(job, small) {
  return h("button", { class: "btn" + (small ? " small" : ""), onclick: () => api("POST", `jobs/${job.id}/reveal`).catch(() => {}) }, "Abrir pasta");
}
function kv(rows) {
  return h("table", { class: "kv" }, h("tbody", {}, rows.filter(Boolean).map(([k, v]) =>
    h("tr", {}, h("td", {}, k), h("td", { class: "num" }, v)))));
}

function encodeResult(job) {
  const r = job.result, prof = PROFILES?.profiles.find((p) => p.name === job.params.profile);
  const warn = r.duration_s > PROFILES.youtube_unverified_s
    ? h("div", { class: "banner warn" }, h("b", {}, "Vídeo com mais de 15 minutos"),
      "O YouTube só aceita vídeos acima de 15 min de contas verificadas (youtube.com/verify).") : null;
  return [
    h("div", { class: "banner ok" }, h("b", {}, "Vídeo pronto"),
      `${r.n_files} arquivo(s) → ${r.zip_name} → ${r.video_name}`),
    warn,
    h("div", { class: "row" }, dl(job, "video", "Baixar vídeo", true), revealBtn(job), dl(job, "zip", "Baixar o .zip")),
    h("h3", {}, "Detalhes"),
    kv([
      ["Arquivo no disco", h("code", {}, r.video_path)],
      ["Perfil", `${prof ? prof.label : ""} (${job.params.profile})`],
      ["Arquivos originais", `${r.n_files} · ${fmtBytes(r.input_size)}`],
      ["Zip", `${fmtBytes(r.zip_size)}`],
      ["SHA-256 do zip", h("code", {}, r.zip_sha256)],
      ["Vídeo", `${r.resolution} · ${r.fps} fps · ${fmtDur(r.duration_s)} · ${fmtBytes(r.video_size)} (${r.expansion.toLocaleString("pt-BR", { maximumFractionDigits: 1 })}× o zip)`],
      ["Quadros", `${fmtNum(r.data_frames)} de dados + ${fmtNum(r.parity_frames)} de paridade · ${fmtNum(r.video_frames)} no vídeo`],
      ["Capacidade", `${fmtBytes(r.payload_per_frame)} por quadro · ${fmtBytes(r.throughput_Bps)}/s de vídeo`],
      ["Tempo de codificação", fmtDur(r.encode_seconds)],
      ["ID do fluxo", h("code", {}, r.stream_id)],
    ]),
    h("p", { class: "muted small" }, "Dica: ao enviar ao YouTube, deixe o vídeo como não listado. Depois baixe a versão de maior qualidade (ex.: yt-dlp) e decodifique aqui."),
  ];
}

function marginBanner(s) {
  if (!s || !s.codewords) return null;
  const frac = s.codewords_corrected / s.codewords;
  if (s.segments_unrecoverable > 0)
    return h("div", { class: "banner bad" }, h("b", {}, "Dados perdidos"),
      `${fmtNum(s.segments_unrecoverable)} segmento(s) não puderam ser reconstruídos.`);
  if (s.codewords_failed > 0)
    return h("div", { class: "banner warn" }, h("b", {}, "No limite"),
      `${fmtNum(s.codewords_failed)} bloco(s) falharam na correção interna e a paridade entre quadros precisou reconstruir ${fmtNum(s.segments_outer_recovered)} segmento(s). Prefira um perfil mais robusto.`);
  if (s.codewords_corrected === 0)
    return h("div", { class: "banner ok" }, h("b", {}, "Folga enorme"),
      "Nenhum erro chegou à correção: o canal entregou todos os bits intactos.");
  if (frac < 0.05)
    return h("div", { class: "banner ok" }, h("b", {}, "Folga boa"),
      `${fmtPct(frac)} dos blocos precisaram de correção, nenhum falhou.`);
  return h("div", { class: "banner warn" }, h("b", {}, "Margem moderada"),
    `${fmtPct(frac)} dos blocos precisaram de correção (nenhum falhou). Funciona, mas um canal pior pode falhar.`);
}

function decodeDetails(job) {
  const r = job.result, s = r.stats || {}, v = r.video || {}, c = r.container;
  const out = [];
  out.push(h("h3", {}, "Margem de erro"), marginBanner(s) || h("p", { class: "muted" }, "—"));
  out.push(kv([
    ["Quadros lidos / sincronizados", `${fmtNum(s.video_frames)} / ${fmtNum(s.synced_frames)}`],
    ["Quadros de dados vistos", `${fmtNum(s.payload_frames_seen)} de ${fmtNum(s.payload_frames_expected)} · ${fmtNum(s.data_frames_missing)} faltando`],
    ["Blocos Reed-Solomon", `${fmtNum(s.codewords)} · ${fmtNum(s.codewords_corrected)} corrigidos (${fmtNum(s.codewords_erasure)} com apagamentos) · ${fmtNum(s.codewords_failed)} falharam`],
    ["Bytes corrigidos", fmtNum(s.bytes_corrected)],
    ["Erros no canal (antes da correção)", `BER ${sci(s.raw_ber)} · taxa de bytes ${sci(s.raw_byte_er)}`],
    ["Paridade entre quadros", `${fmtNum(s.segments_outer_recovered)} segmentos reconstruídos · ${fmtNum(s.segments_unrecoverable)} irrecuperáveis`],
    ["Tempo de decodificação", fmtDur(s.decode_seconds)],
  ]));
  out.push(h("h3", {}, "Vídeo de entrada"), kv([
    ["Arquivo", v.name],
    ["Formato", `${v.width}×${v.height} · ${v.fps ? v.fps.toFixed(2) : "?"} fps · ${v.codec || "?"}${v.codec_profile ? " " + v.codec_profile : ""}`],
    ["Taxa de bits", v.bit_rate ? `${(v.bit_rate / 1e6).toLocaleString("pt-BR", { maximumFractionDigits: 2 })} Mbps` : "—"],
    ["Duração / tamanho", `${fmtDur(v.duration)} · ${fmtBytes(v.size)}`],
  ]));
  if (c) {
    out.push(h("h3", {}, "Gravado no vídeo"), kv([
      ["Arquivo", `${c.filename} · ${fmtBytes(c.file_size)}`],
      ["Perfil de codificação", c.profile || `personalizado (célula ${c.params?.cell} px)`],
      ["Codificado em", fmtDate(c.created)],
      ["SHA-256", h("code", {}, c.sha256)],
    ]));
  }
  return out;
}

function decodeResult(job) {
  const r = job.result;
  const out = [h("div", { class: "banner ok" }, h("b", {}, "Arquivo recuperado"),
    `${r.output_name} · ${fmtBytes(r.output_size)} · SHA-256 conferido`)];
  if (r.matches_encode_job)
    out.push(h("p", { class: "small muted" }, `Idêntico ao zip gerado pelo trabalho ${r.matches_encode_job} deste computador.`));
  out.push(h("div", { class: "row" }, dl(job, "output", "Baixar " + r.output_name, true), revealBtn(job)));
  if (r.zip_entries?.length) {
    out.push(h("h3", {}, `Conteúdo do zip (${r.zip_entries.length})`),
      h("ul", { class: "files" }, r.zip_entries.map((e) => h("li", {},
        h("a", { class: "name", href: `/api/jobs/${job.id}/entry/${e.index}?token=${TOKEN}`, target: "_blank", rel: "noopener", title: e.name }, e.name),
        h("span", { class: "size" }, fmtBytes(e.size)),
        h("a", { class: "btn small", href: `/api/jobs/${job.id}/entry/${e.index}?dl=1&token=${TOKEN}` }, "baixar")))));
  }
  out.push(...decodeDetails(job));
  out.push(h("p", { class: "muted small" }, h("code", {}, r.output_path)));
  return out;
}

// ---------------------------------------------------------------- history
async function loadHistory() {
  const box = $("#history");
  let jobs;
  try { jobs = await api("GET", "jobs"); } catch (err) { box.replaceChildren(h("div", { class: "banner bad" }, err.message)); return; }
  if (!jobs.length) { box.replaceChildren(h("div", { class: "empty" }, "Nenhum trabalho ainda.")); return; }
  box.replaceChildren(...jobs.map(jobCard));
}

function jobCard(job) {
  const r = job.result || {}, s = r.stats || {};
  const stateTag = { done: ["ok", "concluído"], failed: ["bad", "falhou"], cancelled: ["", "cancelado"],
    running: ["run", "em andamento"], queued: ["run", "na fila"], uploading: ["run", "enviando"] }[job.state] || ["", job.state];
  let title, meta = [], buttons = [];
  if (job.kind === "encode") {
    title = `Codificação: ${r.zip_name || job.params.zip_name}`;
    meta.push(`perfil ${job.params.profile}`);
    if (r.n_files) meta.push(`${r.n_files} arquivo(s), ${fmtBytes(r.zip_size)}`);
    if (r.duration_s) meta.push(`vídeo de ${fmtDur(r.duration_s)}, ${fmtBytes(r.video_size)}`);
    if (job.state === "done") buttons.push(dl(job, "video", "Baixar vídeo", false, true), dl(job, "zip", "Baixar zip", false, true));
  } else {
    title = `Decodificação: ${r.video?.name || job.params.video_name || "vídeo"}`;
    if (r.video?.width) meta.push(`${r.video.width}×${r.video.height} ${r.video.codec}${r.video.bit_rate ? ` ${(r.video.bit_rate / 1e6).toLocaleString("pt-BR", { maximumFractionDigits: 2 })} Mbps` : ""}`);
    if (r.container?.profile) meta.push(`perfil ${r.container.profile}`);
    if (s.codewords) meta.push(`${fmtNum(s.codewords_corrected)}/${fmtNum(s.codewords)} blocos corrigidos, ${fmtNum(s.codewords_failed)} falharam`);
    if (job.state === "done") buttons.push(dl(job, "output", "Baixar " + (r.output_name || "arquivo"), false, true));
  }
  if (job.state === "failed" && job.error) meta.push(job.error);
  const live = ["running", "queued", "uploading"].includes(job.state);
  if (!live) buttons.push(revealBtn(job, true), h("button", { class: "btn danger small", onclick: async (e) => {
    e.target.disabled = true;
    try { await api("DELETE", `jobs/${job.id}`); loadHistory(); } catch (err) { e.target.disabled = false; alert(err.message); }
  } }, "Apagar"));
  else buttons.push(h("button", { class: "btn small", onclick: () => { resume(job.kind, job.id); showTab(job.kind); } }, "Acompanhar"));
  return h("div", { class: "job" },
    h("div", { class: "job-head" }, h("strong", { class: "grow" }, title), h("span", { class: "tag " + stateTag[0] }, stateTag[1]),
      h("span", { class: "muted small" }, fmtDate(job.created))),
    h("div", { class: "meta" }, meta.join(" · ")),
    h("div", { class: "row" }, buttons));
}

function resume(kind, id) {
  if (runs[kind]?.id === id) return;
  runs[kind] = { id, uploading: false, cancelled: false };
  $(kind === "encode" ? "#enc-form" : "#dec-form").hidden = true;
  $(kind === "encode" ? "#enc-progress" : "#dec-progress").hidden = false;
  poll(kind);
}

// ---------------------------------------------------------------- boot
(async function boot() {
  try {
    PROFILES = await api("GET", "profiles");
    $("#workdir").textContent = PROFILES.workdir;
  } catch (err) {
    document.querySelector("main").prepend(h("div", { class: "banner bad" }, h("b", {}, "Sem conexão com o servidor"), err.message));
    return;
  }
  renderProfiles();
  for (const kind of ["encode", "decode"]) {
    const id = localStorage.getItem("va-run-" + kind);
    if (id) resume(kind, id);
  }
  const tab = location.hash.slice(1);
  if (["encode", "decode", "history"].includes(tab)) showTab(tab);
})();
