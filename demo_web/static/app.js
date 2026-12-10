"use strict";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (v, d = 2) => (v == null ? "—" : (v * 100).toFixed(d) + "%");
const fmtInt = (n) => (n == null ? "—" : Number(n).toLocaleString("vi-VN"));
const fmtM = (n) => (n == null ? "—" : (n / 1e6).toFixed(2) + " M");
const GROUP_NAME = { M1: "M1 · SE-ResNet", M2: "M2 · SignCCT-Coord", M3: "M3 · MultiScaleSignCNN" };

const state = {
  models: [],
  samples: [],
  sampleFilter: "test_goc",
  input: null,        // {kind:'file', file, url} | {kind:'sample', item, url}
  crop: null,         // [x0,y0,x1,y1] tỉ lệ 0..1
  picked: new Set(),
  benchLoaded: false,
};

async function api(path, opts) {
  const r = await fetch(path, opts);
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.detail || `Lỗi máy chủ (${r.status})`);
  return j;
}

/* ------------------------------------------------------------ status */
async function refreshStatus() {
  try {
    const s = await api("/api/status");
    const dev = s.device.toUpperCase();
    $("#status").innerHTML = `Thiết bị: <b>${esc(dev)}</b> · Có weights: <b>${s.n_available}/${s.n_models}</b> · ` +
      (s.warmup_done ? `<b>Sẵn sàng</b>` : `<span class="spinner"></span>Đang nạp mô hình…`);
    if (!s.warmup_done) setTimeout(refreshStatus, 1500);
    else loadModels();
  } catch {
    $("#status").textContent = "Mất kết nối máy chủ";
    setTimeout(refreshStatus, 3000);
  }
}

/* ------------------------------------------------------------ tabs */
$$(".tab").forEach((b) => b.addEventListener("click", () => {
  $$(".tab").forEach((x) => x.classList.toggle("active", x === b));
  const t = b.dataset.tab;
  $("#tab-single").hidden = t !== "single";
  $("#tab-compare").hidden = t !== "compare";
  $("#tab-bench").hidden = t !== "bench";
  document.querySelector("main").classList.toggle("bench-mode", t === "bench");
  if (t === "bench" && !state.benchLoaded) loadBench();
}));

/* ------------------------------------------------------------ models */
async function loadModels() {
  state.models = await api("/api/models");
  const sel = $("#model-select");
  const prev = sel.value;
  sel.innerHTML = ["M1", "M2", "M3"].map((g) =>
    `<optgroup label="${GROUP_NAME[g]}">` +
    state.models.filter((m) => m.group === g).map((m) =>
      `<option value="${m.key}">${esc(m.name)}${m.available ? "" : "  (thiếu weights)"}</option>`).join("") +
    `</optgroup>`).join("");
  const firstOk = state.models.find((m) => m.available);
  sel.value = prev || (firstOk ? firstOk.key : state.models[0].key);
  renderModelCard();
  if (state.picked.size === 0) state.models.filter((m) => m.available).forEach((m) => state.picked.add(m.key));
  renderPicks();
}
$("#model-select").addEventListener("change", renderModelCard);

function modelByKey(k) { return state.models.find((m) => m.key === k); }

function renderModelCard() {
  const m = modelByKey($("#model-select").value);
  if (!m) return;
  $("#model-card").innerHTML = `
    <div><div class="k">Nhóm</div><div class="v"><span class="tag ${m.group}">${m.group}</span></div></div>
    <div><div class="k">Họ kiến trúc</div><div class="v">${esc(m.family)}</div></div>
    <div><div class="k">Tham số</div><div class="v">${fmtInt(m.params)}</div></div>
    <div><div class="k">Đầu vào</div><div class="v">${m.img_size}×${m.img_size} · ${esc(m.preprocess)}</div></div>
    <div><div class="k">Ghi chú</div><div class="v">${esc(m.note)}${m.available ? "" : ` · <span class="warn">Chưa có weights</span>`}</div></div>`;
}

/* ------------------------------------------------------------ input image */
const fileInput = $("#file");
fileInput.addEventListener("change", () => fileInput.files[0] && setFile(fileInput.files[0]));
const drop = $("#drop");
["dragenter", "dragover"].forEach((e) => drop.addEventListener(e, (ev) => { ev.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((e) => drop.addEventListener(e, (ev) => { ev.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (ev) => { const f = ev.dataTransfer.files[0]; if (f) setFile(f); });
document.addEventListener("paste", (ev) => {
  const f = [...(ev.clipboardData?.files || [])].find((x) => x.type.startsWith("image/"));
  if (f) setFile(f);
});

function setFile(file) {
  if (state.input?.kind === "file") URL.revokeObjectURL(state.input.url);
  state.input = { kind: "file", file, url: URL.createObjectURL(file) };
  $$(".sample").forEach((s) => s.classList.remove("active"));
  showPreview(`Ảnh tải lên: ${file.name}`);
}

function setSample(item) {
  if (state.input?.kind === "file") URL.revokeObjectURL(state.input.url);
  state.input = { kind: "sample", item, url: `/samples/${encodeURIComponent(item.file)}` };
  $$(".sample").forEach((s) => s.classList.toggle("active", s.dataset.file === item.file));
  const label = item.code ? `Nhãn đúng: <b>${esc(item.code)}</b> — ${esc(item.name_vi)}` : "Ảnh thực tế (không có nhãn)";
  showPreview(label);
}

function showPreview(infoHtml) {
  state.crop = null;
  $("#crop-box").hidden = true;
  $("#crop-reset").hidden = true;
  const img = $("#preview");
  img.onload = () => {
    $("#preview-info").innerHTML = `${infoHtml} · ${img.naturalWidth}×${img.naturalHeight}px`;
    img.classList.toggle("px", Math.max(img.naturalWidth, img.naturalHeight) < 120);
    img.style.imageRendering = Math.max(img.naturalWidth, img.naturalHeight) < 120 ? "pixelated" : "auto";
  };
  img.src = state.input.url;
  $("#preview-wrap").hidden = false;
}

function truthOf() { return state.input?.kind === "sample" ? state.input.item : null; }

/* crop bằng kéo chuột */
(function setupCrop() {
  const stage = $("#preview-stage"), img = $("#preview"), box = $("#crop-box");
  let start = null;
  const rel = (ev) => {
    const r = img.getBoundingClientRect();
    return [Math.min(1, Math.max(0, (ev.clientX - r.left) / r.width)), Math.min(1, Math.max(0, (ev.clientY - r.top) / r.height))];
  };
  const draw = (a, b) => {
    const ir = img.getBoundingClientRect(), sr = stage.getBoundingClientRect();
    const x0 = Math.min(a[0], b[0]), y0 = Math.min(a[1], b[1]), x1 = Math.max(a[0], b[0]), y1 = Math.max(a[1], b[1]);
    Object.assign(box.style, {
      left: ir.left - sr.left + x0 * ir.width + "px", top: ir.top - sr.top + y0 * ir.height + "px",
      width: (x1 - x0) * ir.width + "px", height: (y1 - y0) * ir.height + "px",
    });
    box.hidden = false;
    return [x0, y0, x1, y1];
  };
  stage.addEventListener("pointerdown", (ev) => {
    if (!state.input) return;
    ev.preventDefault();
    start = rel(ev);
    stage.setPointerCapture(ev.pointerId);
  });
  stage.addEventListener("dragstart", (ev) => ev.preventDefault());
  stage.addEventListener("pointermove", (ev) => { if (start) draw(start, rel(ev)); });
  stage.addEventListener("pointerup", (ev) => {
    if (!start) return;
    const c = draw(start, rel(ev));
    start = null;
    if (c[2] - c[0] < 0.03 || c[3] - c[1] < 0.03) { state.crop = null; box.hidden = true; $("#crop-reset").hidden = true; return; }
    state.crop = c;
    $("#crop-reset").hidden = false;
  });
  $("#crop-reset").addEventListener("click", () => { state.crop = null; box.hidden = true; $("#crop-reset").hidden = true; });
  window.addEventListener("resize", () => { if (state.crop) draw(state.crop.slice(0, 2), state.crop.slice(2)); });
})();

/* ------------------------------------------------------------ samples */
async function loadSamples() {
  state.samples = await api("/api/samples");
  renderSamples();
}
$$("#sample-filter .chip").forEach((c) => c.addEventListener("click", () => {
  state.sampleFilter = c.dataset.f;
  $$("#sample-filter .chip").forEach((x) => x.classList.toggle("active", x === c));
  renderSamples();
}));
function renderSamples() {
  const items = state.samples.filter((s) => s.split === state.sampleFilter);
  $("#samples").innerHTML = items.map((s) => `
    <button class="sample${state.input?.item?.file === s.file ? " active" : ""}" data-file="${esc(s.file)}" title="${esc(s.code ? s.code + " — " + s.name_vi : "Ảnh thực tế")}">
      <img src="/samples/${encodeURIComponent(s.file)}" loading="lazy" alt="">
      <span>${esc(s.code || "—")}</span>
    </button>`).join("");
  $$("#samples .sample").forEach((b) => b.addEventListener("click", () => setSample(state.samples.find((s) => s.file === b.dataset.file))));
}

/* ------------------------------------------------------------ request helpers */
function buildForm(extra) {
  const fd = new FormData();
  if (state.input.kind === "file") fd.append("file", state.input.file);
  else fd.append("sample", state.input.item.file);
  if (state.crop) fd.append("crop", state.crop.map((v) => v.toFixed(4)).join(","));
  Object.entries(extra).forEach(([k, v]) => fd.append(k, v));
  return fd;
}
function needInput(area) {
  if (state.input) return false;
  area.innerHTML = `<div class="placeholder">Chưa có ảnh. Hãy tải ảnh lên hoặc chọn một ảnh mẫu ở cột bên trái.</div>`;
  return true;
}
function missingBox(m) {
  return `<div class="missing-box"><b>${esc(m.name)}</b> chưa có file weights.<br>
    Đặt file checkpoint vào: <code>${esc(m.checkpoint)}</code><br>
    Nguồn: ${esc(m.source_hint)}<br>Sau đó tải lại trang (không cần khởi động lại máy chủ).</div>`;
}

/* ------------------------------------------------------------ tab 1 */
$("#run-single").addEventListener("click", async () => {
  const area = $("#single-result");
  if (needInput(area)) return;
  const key = $("#model-select").value;
  const btn = $("#run-single");
  btn.disabled = true;
  area.innerHTML = `<div class="placeholder"><span class="spinner"></span>Đang dự đoán…</div>`;
  try {
    const r = await api("/api/predict", { method: "POST", body: buildForm({ model: key }) });
    area.innerHTML = r.ok ? renderSingle(r) : (r.model.available ? `<div class="missing-box">${esc(r.error)}</div>` : missingBox(r.model));
  } catch (e) {
    area.innerHTML = `<div class="missing-box">${esc(e.message)}</div>`;
  } finally {
    btn.disabled = false;
    loadModels();
  }
});

function renderSingle(r) {
  const truth = truthOf();
  const top1 = r.top[0];
  let badge = "";
  if (truth && truth.class_id != null) {
    badge = top1.class_id === truth.class_id
      ? `<span class="badge ok">ĐÚNG</span>`
      : `<span class="badge bad">SAI · nhãn đúng ${esc(truth.code)}</span>`;
  }
  const original = r.input.cropped || state.input.url;
  const bars = r.top.map((p, i) => `
    <div class="bar-row${truth && p.class_id === truth.class_id ? " truth" : ""}">
      <div class="rank">${i + 1}</div>
      <div class="code">${esc(p.code)}</div>
      <div class="bar-track"><div class="bar-fill" style="width:${(p.prob * 100).toFixed(2)}%"></div></div>
      <div class="pct">${pct(p.prob)}</div>
      <div></div><div></div><div class="bar-name">${esc(p.name_vi)}</div>
    </div>`).join("");
  return `
    <div class="single-grid">
      <div class="imgs">
        <div class="imgbox"><img src="${original}" alt="">${r.input.cropped ? "Vùng đã crop" : "Ảnh gốc"} · ${r.input.width}×${r.input.height}</div>
        <div class="imgbox"><img class="px" src="${r.preprocessed}" alt="">Sau tiền xử lý · ${r.pre_size}×${r.pre_size}</div>
      </div>
      <div>
        <div class="verdict">
          <span class="top1-code">${esc(top1.code)}</span>
          <span class="top1-name">${esc(top1.name_vi)}</span>
          ${badge}
        </div>
        <div class="metric-row">
          <div class="metric"><div class="k">Độ tin cậy top-1</div><div class="v">${pct(top1.prob)}</div></div>
          <div class="metric"><div class="k">Thời gian suy luận</div><div class="v">${r.infer_ms.toFixed(1)} ms</div></div>
          <div class="metric"><div class="k">Mô hình</div><div class="v" style="font-size:1rem"><span class="tag ${r.model.group}">${r.model.group}</span> ${esc(r.model.name)}</div></div>
        </div>
        <div class="bars">${bars}</div>
      </div>
    </div>`;
}

/* ------------------------------------------------------------ tab 2 */
function renderPicks() {
  $("#model-picks").innerHTML = ["M1", "M2", "M3"].map((g) => `
    <div class="pick-group"><h4><span class="tag ${g}">${g}</span>${GROUP_NAME[g].split("·")[1]}</h4>
      ${state.models.filter((m) => m.group === g).map((m) => `
        <label class="pick${m.available ? "" : " off"}">
          <input type="checkbox" value="${m.key}" ${state.picked.has(m.key) ? "checked" : ""}>
          <span>${esc(m.name)} ${m.available ? "" : `<span class="miss">THIẾU WEIGHTS</span>`}</span>
        </label>`).join("")}
    </div>`).join("");
  $$("#model-picks input").forEach((cb) => cb.addEventListener("change", () => {
    cb.checked ? state.picked.add(cb.value) : state.picked.delete(cb.value);
  }));
}
$("#pick-all").addEventListener("click", () => { state.models.forEach((m) => state.picked.add(m.key)); renderPicks(); });
$("#pick-none").addEventListener("click", () => { state.picked.clear(); renderPicks(); });
$$("[data-pick]").forEach((b) => b.addEventListener("click", () => {
  state.picked = new Set(state.models.filter((m) => m.group === b.dataset.pick).map((m) => m.key));
  renderPicks();
}));

$("#run-compare").addEventListener("click", async () => {
  const area = $("#compare-result");
  if (needInput(area)) return;
  const keys = state.models.map((m) => m.key).filter((k) => state.picked.has(k));
  if (!keys.length) { area.innerHTML = `<div class="placeholder">Hãy tick ít nhất một mô hình.</div>`; return; }
  const btn = $("#run-compare");
  btn.disabled = true;
  area.innerHTML = `<div class="placeholder"><span class="spinner"></span>Đang chạy ${keys.length} mô hình…</div>`;
  try {
    const r = await api("/api/compare", { method: "POST", body: buildForm({ models: keys.join(",") }) });
    area.innerHTML = renderCompare(r.results);
  } catch (e) {
    area.innerHTML = `<div class="missing-box">${esc(e.message)}</div>`;
  } finally {
    btn.disabled = false;
    loadModels();
  }
});

function renderCompare(results) {
  const truth = truthOf();
  const ok = results.filter((r) => r.ok);
  let summary = "";
  if (ok.length) {
    const votes = {};
    ok.forEach((r) => { const c = r.top[0].code; votes[c] = (votes[c] || 0) + 1; });
    const [bestCode, n] = Object.entries(votes).sort((a, b) => b[1] - a[1])[0];
    const name = ok.find((r) => r.top[0].code === bestCode).top[0].name_vi;
    summary = `<b>${n}/${ok.length}</b> mô hình chạy được cùng dự đoán <b>${esc(bestCode)}</b> (${esc(name)}).`;
    if (truth && truth.class_id != null) {
      const right = ok.filter((r) => r.top[0].class_id === truth.class_id).length;
      summary += ` Nhãn đúng: <b>${esc(truth.code)}</b>, số mô hình đoán đúng: <b>${right}/${ok.length}</b>.`;
    }
    const miss = results.length - ok.length;
    if (miss) summary += ` <span class="warn">${miss} mô hình chưa chạy được (thiếu weights).</span>`;
  }
  const maxConf = Math.max(...ok.map((r) => r.top[0].prob));
  const minMs = Math.min(...ok.map((r) => r.infer_ms));
  const rows = results.map((r) => {
    const m = r.model;
    const head = `<td><span class="tag ${m.group}">${m.group}</span></td>
      <td><b>${esc(m.name)}</b><div class="name-cell">${esc(m.family)}</div></td>
      <td class="num">${fmtM(m.params)}</td><td class="num">${m.img_size}px</td>`;
    if (!r.ok) return `<tr>${head}<td colspan="6" class="err">${m.available ? esc(r.error) : "Chưa có weights: " + esc(m.checkpoint)}</td></tr>`;
    const t = r.top[0], t2 = r.top[1];
    let verdict = "";
    if (truth && truth.class_id != null) verdict = t.class_id === truth.class_id ? `<span class="badge ok">ĐÚNG</span>` : `<span class="badge bad">SAI</span>`;
    return `<tr>${head}
      <td><img class="thumb" src="${r.preprocessed}" alt=""></td>
      <td><div class="code-cell">${esc(t.code)}</div><div class="name-cell">${esc(t.name_vi)}</div></td>
      <td class="${t.prob === maxConf ? "best" : ""}"><div class="mini-bar"><div class="bar-track"><div class="bar-fill" style="width:${(t.prob * 100).toFixed(1)}%"></div></div><span>${pct(t.prob, 1)}</span></div></td>
      <td><span class="code-cell" style="font-weight:600">${esc(t2.code)}</span> <span class="name-cell">${pct(t2.prob, 1)}</span></td>
      <td class="num ${r.infer_ms === minMs ? "best" : ""}">${r.infer_ms.toFixed(1)} ms</td>
      <td>${verdict}</td></tr>`;
  }).join("");
  return `<div class="summary-line">${summary || "Không có mô hình nào chạy được."}</div>
    <table class="grid">
      <thead><tr><th>Nhóm</th><th>Mô hình</th><th>Params</th><th>Ảnh vào</th><th>Input</th><th>Top-1</th><th>Độ tin cậy</th><th>Top-2</th><th>Thời gian</th><th>Kết quả</th></tr></thead>
      <tbody>${rows}</tbody>
    </table>
    <div class="hint" style="margin-top:6px">Ô xanh: độ tin cậy cao nhất và suy luận nhanh nhất. Thời gian: trung vị 3 lần chạy forward cho 1 ảnh (batch 1), không tính tiền xử lý, trên CPU/GPU của máy chủ.</div>`;
}

/* ------------------------------------------------------------ tab 3 */
async function loadBench() {
  const area = $("#bench-area");
  try {
    const [b, h] = await Promise.all([api("/api/benchmarks"), api("/api/history")]);
    if (!state.models.length) state.models = await api("/api/models");
    area.innerHTML = renderBenchTable(b) + renderDetection(b.detection) + renderCurves(h) + renderArch();
    state.benchLoaded = true;
  } catch (e) {
    area.innerHTML = `<div class="missing-box">${esc(e.message)}</div>`;
  }
}

function renderBenchTable(b) {
  const cols = [
    ["val_f1", "Val macro F1"], ["accuracy", "Test acc"], ["macro_f1", "Test macro F1"], ["weighted_f1", "Weighted F1"],
    ["top5", "Top-5 acc"], ["acc_legacy", "Acc test gốc"], ["acc_supp", "Acc test bổ sung"],
  ];
  const best = {};
  cols.forEach(([k]) => { best[k] = Math.max(...b.rows.map((r) => r[k] ?? -1)); });
  const minParams = Math.min(...b.rows.map((r) => r.params));
  const avail = Object.fromEntries(state.models.map((m) => [m.key, m.available]));
  const rows = b.rows.map((r) => `<tr>
    <td><span class="tag ${r.group}">${r.group}</span></td>
    <td><b>${esc(r.name)}</b>${avail[r.key] === false ? ` <span class="pick off"><span class="miss">THIẾU WEIGHTS</span></span>` : ""}</td>
    <td class="num ${r.params === minParams ? "best" : ""}">${fmtInt(r.params)}</td>
    <td class="num">${r.img_size}px</td>
    <td class="num">${r.epochs ?? "—"}${r.best_epoch ? ` (${r.best_epoch})` : ""}</td>
    ${cols.map(([k]) => `<td class="num ${r[k] != null && r[k] === best[k] ? "best" : ""}">${pct(r[k])}</td>`).join("")}
    <td class="src">${esc(r.source)}</td></tr>`).join("");
  return `<div class="bench-section">
    <h2>Bảng tổng hợp hiệu năng 9 mô hình</h2>
    <div class="sub">${esc(b.test_set)}. Ô xanh: tốt nhất từng cột. Cột "Epoch" ghi số epoch đã train (epoch tốt nhất).</div>
    <div style="overflow-x:auto"><table class="grid">
      <thead><tr><th>Nhóm</th><th>Mô hình</th><th>Params</th><th>Ảnh vào</th><th>Epoch</th>${cols.map(([, l]) => `<th>${l}</th>`).join("")}<th>Nguồn số liệu</th></tr></thead>
      <tbody>${rows}</tbody></table></div>
    <ul class="notes">${b.notes.map((n) => `<li>${esc(n)}</li>`).join("")}</ul>
  </div>`;
}

function renderDetection(d) {
  if (!d) return "";
  const item = (k, v) => `<div class="metric"><div class="k">${k}</div><div class="v">${v}</div></div>`;
  return `<div class="bench-section">
    <h2>Phát hiện 2 giai đoạn (mAP)</h2>
    <div class="sub">${[esc(d.model),
      d.boxes != null ? `${d.boxes} bounding box của tập test bổ sung` : d.scenes != null ? `${d.scenes} ảnh toàn cảnh của tập test bổ sung` : "",
      d.protocol ? `giao thức <code>${esc(d.protocol)}</code>` : "", `nguồn ${esc(d.source)}`].filter(Boolean).join(" · ")}</div>
    <div class="det-card">
      ${item("mAP@0.5", pct(d.map50))}${item("Recall@0.5", pct(d.recall50))}
      ${item("IoU trung bình", d.mean_iou != null ? d.mean_iou.toFixed(4) : "—")}${item("Proposal recall@0.5 (giai đoạn 1)", pct(d.proposal_recall))}
      ${d.bg_reject != null ? item("Tỉ lệ loại nền", pct(d.bg_reject)) : ""}
    </div>
    <div class="hint" style="margin-top:6px">Chỉ M2 có đánh giá detection; các mô hình còn lại là bộ phân loại ảnh đã crop nên không có mAP.</div>
  </div>`;
}

const CURVE_COLORS = ["#b45309", "#dc2626", "#0f766e", "#0369a1", "#7e22ce", "#4d7c0f", "#be185d", "#475569", "#0891b2"];
function renderCurves(h) {
  const entries = Object.entries(h.curves);
  if (!entries.length) return "";
  const W = 760, H = 300, P = { l: 48, r: 14, t: 12, b: 34 };
  const maxEp = Math.max(...entries.map(([, c]) => c.val_f1.length));
  const yMin = 0.5;
  const x = (i) => P.l + (i / (maxEp - 1)) * (W - P.l - P.r);
  const y = (v) => P.t + (1 - (Math.max(v, yMin) - yMin) / (1 - yMin)) * (H - P.t - P.b);
  let grid = "";
  for (let v = 0.5; v <= 1.0001; v += 0.1) grid += `<line x1="${P.l}" x2="${W - P.r}" y1="${y(v)}" y2="${y(v)}" stroke="#e2e8f0"/><text x="${P.l - 6}" y="${y(v) + 4}" text-anchor="end" font-size="11" fill="#64748b">${(v * 100).toFixed(0)}%</text>`;
  for (let e = 0; e <= maxEp; e += 10) if (e > 0) grid += `<text x="${x(e - 1)}" y="${H - 12}" text-anchor="middle" font-size="11" fill="#64748b">${e}</text>`;
  const lines = entries.map(([, c], i) => `<polyline fill="none" stroke="${CURVE_COLORS[i % CURVE_COLORS.length]}" stroke-width="2.2" points="${c.val_f1.map((v, j) => `${x(j).toFixed(1)},${y(v).toFixed(1)}`).join(" ")}"/>`).join("");
  const legend = entries.map(([, c], i) => `<div><i style="background:${CURVE_COLORS[i % CURVE_COLORS.length]}"></i><span class="tag ${c.group}">${c.group}</span> ${esc(c.name)} · max ${pct(Math.max(...c.val_f1))} · ${c.val_f1.length} epoch</div>`).join("");
  return `<div class="bench-section">
    <h2>Val macro F1 theo epoch</h2>
    <div class="sub">Đọc từ history.csv của từng mô hình (trục y cắt ở 50%). ${esc(h.missing_note)}</div>
    <div class="chart-wrap">
      <svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="Biểu đồ val macro F1">${grid}
        <text x="${(W + P.l) / 2}" y="${H - 1}" text-anchor="middle" font-size="11" fill="#64748b">epoch</text>${lines}</svg>
      <div class="legend">${legend}</div>
    </div></div>`;
}

function renderArch() {
  const cards = state.models.map((m) => `<div class="arch ${m.group}">
    <span class="tag ${m.group}">${m.group}</span>
    <div class="t">${esc(m.name)}</div>
    <div class="d">${esc(m.family)} · ${fmtInt(m.params)} tham số · ảnh ${m.img_size}×${m.img_size}</div>
    <div class="d">${esc(m.note)}</div>
    <div class="d">Tiền xử lý: ${esc(m.preprocess)}</div>
    <div class="s">${m.available ? `<span class="ok-txt">Có weights</span>` : `<span class="warn">Thiếu weights</span>`} · <code>${esc(m.checkpoint)}</code></div>
  </div>`).join("");
  return `<div class="bench-section"><h2>Kiến trúc 9 mô hình</h2><div class="arch-grid">${cards}</div></div>`;
}

/* ------------------------------------------------------------ init */
refreshStatus();
loadModels().catch(() => {});
loadSamples().then(() => {
  const first = state.samples.find((s) => s.split === "test_goc" && s.code === "P.102") || state.samples[0];
  if (first) setSample(first);
}).catch(() => {});
