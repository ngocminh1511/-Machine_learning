/* ==========================================================================
   Attention-Is-All-You-Need Interactive Transformer Diagram Engine (app.js)
   Renders Bottom-to-Top Transformer Paper Diagrams for all 6 models:
   - N× Encoder Enclosure with Multi-Head Attention + Residual Skip Loops + Add & Norm + FFN
   - 3-Prong Q, K, V Arrow Splitting into Multi-Head Attention
   - Click ANY block -> Slide-over 460px Inspector Drawer with real Repo code & impact analysis
   - Forward Pass Glowing Particle Animation along main trunk & residual shortcuts
   ========================================================================== */

(function () {
  "use strict";

  const state = {
    selectedId: null,
    nodeMap: new Map(),
    edgeRefs: [],
    simRunning: false,
    simTimer: null,
    simIdx: -1,
    particleRaf: null,
  };

  function qs(sel, root) {
    return (root || document).querySelector(sel);
  }

  function qsa(sel, root) {
    return Array.from((root || document).querySelectorAll(sel));
  }

  function esc(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function ensureDrawer() {
    if (qs("#inspector-drawer")) return;
    const bd = document.createElement("div");
    bd.id = "drawer-backdrop";
    bd.className = "drawer-backdrop";

    const dr = document.createElement("aside");
    dr.id = "inspector-drawer";
    dr.className = "inspector-drawer";
    dr.setAttribute("aria-hidden", "true");
    dr.innerHTML = `
      <div class="drawer-header">
        <div>
          <h2 id="drawer-title">Chi tiết khối</h2>
          <div class="drawer-meta" id="drawer-meta"></div>
        </div>
        <button type="button" class="drawer-close-btn" id="drawer-close-btn">✕ Đóng</button>
      </div>
      <div class="drawer-body" id="drawer-body"></div>
    `;
    document.body.appendChild(bd);
    document.body.appendChild(dr);

    bd.addEventListener("click", closeDrawer);
    qs("#drawer-close-btn").addEventListener("click", closeDrawer);
    document.addEventListener("keydown", function (e) {
      if (e.key === "Escape") closeDrawer();
    });
  }

  function fmtCode(code, startLine) {
    const lines = String(code || "# Khong co trich xuat ma").split("\n");
    const base = Number.isFinite(startLine) ? startLine : 1;
    return lines
      .map((l, i) => `<div class="code-line"><span class="code-ln">${base + i}</span><span class="code-txt">${esc(l)}</span></div>`)
      .join("");
  }

  function openDrawer(nodeId) {
    const n = state.nodeMap.get(nodeId);
    if (!n) return;
    ensureDrawer();
    state.selectedId = nodeId;
    qsa("[data-node-id]").forEach((el) => el.classList.toggle("selected", el.getAttribute("data-node-id") === nodeId));

    qs("#drawer-title").textContent = n.title;
    qs("#drawer-meta").textContent = `${n.file || ""}${n.lines ? " • Dòng " + n.lines : ""}`;

    const shapesHtml = (n.shapeTrace || []).map((s) => `<li><code>${esc(s)}</code></li>`).join("");
    const impactHtml = (n.impacts || []).map((p) => `<li>${esc(p)}</li>`).join("");

    qs("#drawer-body").innerHTML = `
      <div class="drawer-section">
        <div class="drawer-section-title">1. Định danh &amp; Vai trò trong kiến trúc</div>
        <p class="drawer-text">
          <strong>Khối / Class:</strong> <code>${esc(n.className || n.title)}</code><br/>
          <strong>File nguồn:</strong> <code>${esc(n.file || "N/A")}</code><br/>
          <strong>Tham số khối:</strong> <code>${esc(n.params || "Không có tham số học")}</code>
        </p>
      </div>
      <div class="drawer-section warm">
        <div class="drawer-section-title">2. Chức năng chi tiết &amp; Nguyên lý hoạt động</div>
        <p class="drawer-text">${esc(n.principle || n.sub || "")}</p>
      </div>
      <div class="drawer-section">
        <div class="drawer-section-title">3. Biến đổi kích thước Tensor (Shape Trace)</div>
        <ul class="shape-trace-list">${shapesHtml || "<li>Không biến đổi kích thước</li>"}</ul>
      </div>
      <div class="drawer-section">
        <div class="drawer-section-title">4. Ảnh hưởng tới kết quả (Thực nghiệm 6 mô hình L4)</div>
        <ul class="init-list">${impactHtml || "<li>Đóng góp ổn định vào luồng đặc trưng chung</li>"}</ul>
      </div>
      <div class="code-block-wrap">
        <div class="code-block-header">
          <span>5. Mã nguồn thực tế trong Repo</span>
          <span>${esc(n.file || "")}:${esc(n.lines || "")}</span>
        </div>
        <div class="code-pre">${fmtCode(n.code, n.startLine || 1)}</div>
      </div>
    `;

    qs("#drawer-backdrop").classList.add("open");
    qs("#inspector-drawer").classList.add("open");
    qs("#inspector-drawer").setAttribute("aria-hidden", "false");
  }

  function closeDrawer() {
    state.selectedId = null;
    qsa("[data-node-id]").forEach((el) => el.classList.remove("selected"));
    const bd = qs("#drawer-backdrop");
    const dr = qs("#inspector-drawer");
    if (bd) bd.classList.remove("open");
    if (dr) {
      dr.classList.remove("open");
      dr.setAttribute("aria-hidden", "true");
    }
  }

  function makeNodeEl(n) {
    const el = document.createElement("div");
    el.className = `paper-node ${n.css || "p-stem"}`;
    el.setAttribute("data-node-id", n.id);
    el.innerHTML = `<div class="paper-node-title">${esc(n.title)}</div><div class="paper-node-sub">${esc(n.sub || "")}</div>`;
    el.addEventListener("click", (e) => {
      e.stopPropagation();
      openDrawer(n.id);
    });
    return el;
  }

  function renderModelDiagram(data) {
    const stack = qs("#paper-stack");
    if (!stack) return;
    stack.innerHTML = "";
    state.nodeMap = new Map();
    (data.nodes || []).forEach((n) => state.nodeMap.set(n.id, n));

    (data.layers || []).forEach((layer) => {
      if (layer.type === "endpoint") {
        const ep = document.createElement("div");
        ep.className = "paper-endpoint";
        ep.setAttribute("data-node-id", layer.nodeId);
        const n = state.nodeMap.get(layer.nodeId);
        ep.textContent = layer.text || (n ? n.title : layer.nodeId);
        ep.addEventListener("click", (e) => {
          e.stopPropagation();
          openDrawer(layer.nodeId);
        });
        stack.appendChild(ep);
      } else if (layer.type === "pos") {
        const row = document.createElement("div");
        row.className = "pos-row";
        const plus = document.createElement("div");
        plus.className = "pos-plus";
        plus.setAttribute("data-node-id", layer.nodeId);
        plus.textContent = "⊕";
        plus.addEventListener("click", (e) => {
          e.stopPropagation();
          openDrawer(layer.nodeId);
        });
        const sine = document.createElement("div");
        sine.className = "pos-sine-pill";
        sine.setAttribute("data-node-id", layer.nodeId);
        sine.innerHTML = `<span>∿</span><span>${esc(layer.label || "Positional Encoding")}</span>`;
        sine.addEventListener("click", (e) => {
          e.stopPropagation();
          openDrawer(layer.nodeId);
        });
        row.appendChild(plus);
        row.appendChild(sine);
        stack.appendChild(row);
      } else if (layer.type === "nx_encoder") {
        const enc = document.createElement("div");
        enc.className = "nx-enclosure";
        enc.innerHTML = `<div class="nx-multiplier">${esc(layer.nxLabel || "4×")}</div><div class="encoder-tag">${esc(layer.encTag || "Transformer Encoder Stack")}</div>`;
        (layer.blockIds || []).forEach((nid) => {
          const n = state.nodeMap.get(nid);
          if (n) enc.appendChild(makeNodeEl(n));
        });
        stack.appendChild(enc);
      } else {
        const n = state.nodeMap.get(layer.nodeId);
        if (n) stack.appendChild(makeNodeEl(n));
      }
    });

    requestAnimationFrame(() => drawPaperEdges(data));
  }

  function boxOf(el, canvasRect) {
    const r = el.getBoundingClientRect();
    const left = r.left - canvasRect.left;
    const top = r.top - canvasRect.top;
    return {
      left,
      right: left + r.width,
      top,
      bottom: top + r.height,
      cx: left + r.width / 2,
      cy: top + r.height / 2,
      w: r.width,
      h: r.height,
    };
  }

  function drawPaperEdges(data) {
    const svg = qs("#paper-svg");
    const canvas = qs("#paper-canvas");
    if (!svg || !canvas) return;
    svg.innerHTML = "";
    state.edgeRefs = [];

    const ns = "http://www.w3.org/2000/svg";
    const defs = document.createElementNS(ns, "defs");
    defs.innerHTML = `
      <marker id="pa-dark" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#1E293B"/>
      </marker>
      <marker id="pa-orange" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#EA580C"/>
      </marker>
    `;
    svg.appendChild(defs);

    const cr = canvas.getBoundingClientRect();
    svg.setAttribute("width", Math.ceil(canvas.scrollWidth));
    svg.setAttribute("height", Math.ceil(canvas.scrollHeight));

    (data.edges || []).forEach((edge) => {
      const fromEl = qs(`[data-node-id="${edge.from}"]`, canvas);
      const toEl = qs(`[data-node-id="${edge.to}"]`, canvas);
      if (!fromEl || !toEl) return;

      const a = boxOf(fromEl, cr);
      const b = boxOf(toEl, cr);
      const st = edge.style || "bt";
      let pathsToMake = [];

      if (st === "qkv-fan") {
        // Attention Is All You Need 3-prong Q, K, V fan upward into Multi-Head Attention
        const x0 = a.cx, y0 = a.top;
        const ySplit = y0 - 10;
        const offsets = [-48, 0, 48];
        offsets.forEach((dx) => {
          const tx = b.cx + dx;
          const d = `M ${x0} ${y0} L ${x0} ${ySplit} L ${tx} ${ySplit} L ${tx} ${b.bottom}`;
          pathsToMake.push({ d, cls: "p-arrow qkv", marker: "url(#pa-dark)" });
        });
      } else if (st === "skip-left") {
        // Residual Skip around Attention / FeedForward on left side into Add & Norm
        const xStart = a.cx;
        const yStart = a.top - 6;
        const xOuter = b.left - (edge.offset || 36);
        const r = 8;
        const d = [
          `M ${xStart} ${yStart}`,
          `L ${xOuter + r} ${yStart}`,
          `Q ${xOuter} ${yStart}, ${xOuter} ${yStart - r}`,
          `L ${xOuter} ${b.cy + r}`,
          `Q ${xOuter} ${b.cy}, ${xOuter + r} ${b.cy}`,
          `L ${b.left} ${b.cy}`,
        ].join(" ");
        pathsToMake.push({ d, cls: "p-arrow residual", marker: "url(#pa-dark)" });
      } else if (st === "skip-right") {
        const xStart = a.cx;
        const yStart = a.top - 6;
        const xOuter = b.right + (edge.offset || 36);
        const r = 8;
        const d = [
          `M ${xStart} ${yStart}`,
          `L ${xOuter - r} ${yStart}`,
          `Q ${xOuter} ${yStart}, ${xOuter} ${yStart - r}`,
          `L ${xOuter} ${b.cy + r}`,
          `Q ${xOuter} ${b.cy}, ${xOuter - r} ${b.cy}`,
          `L ${b.right} ${b.cy}`,
        ].join(" ");
        pathsToMake.push({ d, cls: "p-arrow residual", marker: "url(#pa-dark)" });
      } else {
        const d = `M ${a.cx} ${a.top} L ${b.cx} ${b.bottom}`;
        pathsToMake.push({ d, cls: "p-arrow", marker: "url(#pa-dark)" });
      }

      pathsToMake.forEach(({ d, cls, marker }) => {
        const p = document.createElementNS(ns, "path");
        p.setAttribute("d", d);
        p.setAttribute("class", cls);
        p.setAttribute("marker-end", marker);
        svg.appendChild(p);
        state.edgeRefs.push({ edge, pathEl: p });
      });
    });
  }

  function stopSim() {
    state.simRunning = false;
    if (state.simTimer) clearInterval(state.simTimer);
    state.simTimer = null;
    if (state.particleRaf) cancelAnimationFrame(state.particleRaf);
    state.particleRaf = null;
    state.simIdx = -1;

    qsa(".flow-current").forEach((el) => el.classList.remove("flow-current"));
    qsa(".flow-particle").forEach((el) => el.remove());
    state.edgeRefs.forEach(({ pathEl }) => {
      pathEl.classList.remove("active-flow");
      pathEl.setAttribute("marker-end", "url(#pa-dark)");
    });
    const btn = qs("#btn-sim");
    if (btn) {
      btn.classList.remove("running");
      btn.textContent = "▶ Chạy Forward Pass (Đáy → Đỉnh)";
    }
    const banner = qs("#sim-banner");
    if (banner) banner.classList.remove("visible");
  }

  function animateDots(paths) {
    if (state.particleRaf) cancelAnimationFrame(state.particleRaf);
    const svg = qs("#paper-svg");
    if (!svg || !paths.length) return;
    qsa(".flow-particle", svg).forEach((el) => el.remove());
    const ns = "http://www.w3.org/2000/svg";
    const dots = paths.map((p) => {
      const c = document.createElementNS(ns, "circle");
      c.setAttribute("r", "4.8");
      c.setAttribute("fill", "#EA580C");
      c.setAttribute("stroke", "#FFFFFF");
      c.setAttribute("stroke-width", "1.8");
      c.setAttribute("class", "flow-particle");
      svg.appendChild(c);
      return { path: p, circle: c, len: p.getTotalLength() };
    });
    const t0 = performance.now();
    function tick(now) {
      if (!state.simRunning) return;
      const t = ((now - t0) % 850) / 850;
      dots.forEach(({ path, circle, len }) => {
        if (len <= 0) return;
        const pt = path.getPointAtLength(t * len);
        circle.setAttribute("cx", pt.x);
        circle.setAttribute("cy", pt.y);
      });
      state.particleRaf = requestAnimationFrame(tick);
    }
    state.particleRaf = requestAnimationFrame(tick);
  }

  function stepSim(data) {
    const seq = data.simSequence || [];
    if (!seq.length) return;
    state.simIdx = (state.simIdx + 1) % seq.length;
    const st = seq[state.simIdx];
    const set = new Set(st.nodeIds || []);

    qsa(".flow-current").forEach((el) => el.classList.remove("flow-current"));
    set.forEach((id) => qsa(`[data-node-id="${id}"]`).forEach((el) => el.classList.add("flow-current")));

    const activePaths = [];
    state.edgeRefs.forEach(({ edge, pathEl }) => {
      const hit = set.has(edge.from) || set.has(edge.to);
      pathEl.classList.toggle("active-flow", hit);
      pathEl.setAttribute("marker-end", hit ? "url(#pa-orange)" : "url(#pa-dark)");
      if (hit) activePaths.push(pathEl);
    });
    animateDots(activePaths);

    const banner = qs("#sim-banner");
    const txt = qs("#sim-banner-text");
    if (banner && txt) {
      txt.textContent = st.message || "";
      banner.classList.add("visible");
    }
  }

  function toggleSim() {
    const data = window.MODEL_DIAGRAM;
    if (!data) return;
    if (state.simRunning) {
      stopSim();
      return;
    }
    state.simRunning = true;
    const btn = qs("#btn-sim");
    if (btn) {
      btn.classList.add("running");
      btn.textContent = "⏸ Dừng mô phỏng";
    }
    stepSim(data);
    state.simTimer = setInterval(() => stepSim(data), 1800);
  }

  function init() {
    ensureDrawer();
    const data = window.MODEL_DIAGRAM;
    if (!data) return;
    renderModelDiagram(data);

    const simBtn = qs("#btn-sim");
    if (simBtn) simBtn.addEventListener("click", toggleSim);

    const canvas = qs("#paper-canvas");
    if (canvas) {
      canvas.addEventListener("click", (e) => {
        if (!e.target.closest("[data-node-id]") && state.selectedId) closeDrawer();
      });
      if (typeof ResizeObserver !== "undefined") {
        new ResizeObserver(() => drawPaperEdges(data)).observe(canvas);
      }
    }
    window.addEventListener("resize", () => drawPaperEdges(data));
  }

  document.addEventListener("DOMContentLoaded", init);
})();
