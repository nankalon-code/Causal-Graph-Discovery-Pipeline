/* ================================================================
   CausalLens — Application Logic
   ================================================================ */

const API = "http://localhost:5050/api";

const VAR_LABEL = {
  GDP_GROWTH:         "GDP Growth",
  INFLATION_CPI:      "Inflation (CPI)",
  UNEMPLOYMENT:       "Unemployment",
  TRADE_OPENNESS:     "Trade Openness",
  GOVT_EXPENDITURE:   "Gov. Expenditure",
  FDI_INFLOWS:        "FDI Inflows",
  CURRENT_ACCOUNT:    "Current Account",
  GROSS_SAVINGS:      "Gross Savings",
  INTEREST_RATE:      "Interest Rate",
  BROAD_MONEY_GROWTH: "Money Growth",
  MONEY_GROWTH:       "Money Growth",
  CPI:                "Inflation (CPI)",
  RATE:               "Interest Rate",
  OPENNESS:           "Trade Openness",
  SAVINGS:            "Gross Savings",
  INFLOWS:            "FDI Inflows",
};

const state = { algorithm: "pc", layout: "hierarchical", lastResult: null, columns: [] };

// ── Init ──────────────────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
  bindSliders();
  bindAlgoBtns();
  bindLayoutBtns();
  bindDatasetUpload();
  checkHealth();
  loadDatasetInfo();
});

async function checkHealth() {
  try {
    const r = await fetch(`${API}/health`);
    const d = await r.json();
    if (d.status === "ok") setStatus("Connected", true);
  } catch {
    setStatus("Offline", false);
    showToast("Backend not running. Start app.py first.", "error");
  }
}

async function loadDatasetInfo() {
  try {
    const r = await fetch(`${API}/dataset/info`);
    const d = await r.json();
    if (d.error) throw new Error(d.error);
    
    state.columns = d.columns;
    populateDropdowns(d.columns);
    
    const samplesCard = document.getElementById("m-samples");
    if (samplesCard && d.n_samples) {
      samplesCard.textContent = d.n_samples;
    }
  } catch (e) {
    console.error("Failed to load columns:", e);
  }
}

function bindDatasetUpload() {
  const fileInput = document.getElementById("csv-file-input");
  const statusText = document.getElementById("upload-status-text");
  
  if (!fileInput || !statusText) return;
  
  fileInput.addEventListener("change", async () => {
    if (!fileInput.files || fileInput.files.length === 0) return;
    const file = fileInput.files[0];
    statusText.textContent = `Uploading ${file.name}...`;
    
    const formData = new FormData();
    formData.append("file", file);
    
    try {
      const res = await fetch(`${API}/upload`, {
        method: "POST",
        body: formData
      });
      const data = await res.json();
      if (data.error) throw new Error(data.error);
      
      statusText.textContent = `Using: ${file.name}`;
      showToast(data.message || "Custom CSV uploaded successfully.", "success");
      
      if (data.warning) {
        showToast(data.warning, "warning");
      }
      
      await loadDatasetInfo();
      
    } catch (err) {
      statusText.textContent = "Using World Bank defaults";
      showToast(err.message, "error");
      console.error(err);
    }
  });
}

function populateDropdowns(cols) {
  const tSel = document.getElementById("effect-treatment");
  const oSel = document.getElementById("effect-outcome");
  const iSel = document.getElementById("icp-target");
  
  if (!tSel || !oSel || !iSel) return;
  
  tSel.innerHTML = "";
  oSel.innerHTML = "";
  iSel.innerHTML = "";
  
  cols.forEach(c => {
    const label = VAR_LABEL[c] || c;
    tSel.add(new Option(label, c));
    oSel.add(new Option(label, c));
    iSel.add(new Option(label, c));
  });

  // Default selection offsets
  if (tSel.options.length > 1) {
    tSel.selectedIndex = 8; // INTEREST_RATE
    oSel.selectedIndex = 5; // GDP_GROWTH
    iSel.selectedIndex = 5; // GDP_GROWTH
  }
}

// ── Sliders ───────────────────────────────────────────────────────
function bindSliders() {
  const pairs = [
    ["alpha-slider", "alpha-val"],
    ["threshold-slider", "threshold-val"],
    ["ens-alpha-slider", "ens-alpha-val"],
    ["stab-b-slider", "stab-b-val"],
    ["stab-th-slider", "stab-th-val"],
    ["lag-slider", "lag-val"]
  ];
  
  pairs.forEach(([sid, vid]) => {
    const s = document.getElementById(sid);
    if (!s) return;
    s.addEventListener("input", () => {
      document.getElementById(vid).textContent = parseFloat(s.value).toFixed(2);
    });
  });
}

// ── Algorithm selection ───────────────────────────────────────────
function bindAlgoBtns() {
  document.querySelectorAll(".algo-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".algo-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      state.algorithm = btn.dataset.algo;
      showParamsFor(state.algorithm);
    });
  });
}

function showParamsFor(algo) {
  ["pc-params", "ges-params", "ensemble-params", "stability-params", "lag-params"].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.style.display = "none";
  });
  
  if (algo === "pc" || algo === "fci") {
    document.getElementById("pc-params").style.display = "block";
  } else if (algo === "ges") {
    document.getElementById("ges-params").style.display = "block";
  } else if (algo === "ensemble") {
    document.getElementById("ensemble-params").style.display = "block";
  } else if (algo === "stability") {
    document.getElementById("stability-params").style.display = "block";
    document.getElementById("pc-params").style.display = "block"; // uses same CI / alpha parameters
  } else if (algo === "var_lingam" || algo === "pcmci") {
    document.getElementById("lag-params").style.display = "block";
    if (algo === "pcmci") {
      document.getElementById("pc-params").style.display = "block"; // uses alpha for CI tests
    }
  }
}

// ── Layout selection ──────────────────────────────────────────────
function bindLayoutBtns() {
  document.querySelectorAll(".layout-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".layout-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      state.layout = btn.dataset.layout;
      if (state.lastResult) {
        renderDAG(state.lastResult);
      }
    });
  });
}

// ── Tab switching ─────────────────────────────────────────────────
function switchTab(name) {
  document.querySelectorAll(".tab").forEach(t => t.classList.remove("active"));
  document.querySelectorAll(".tab-content").forEach(c => c.classList.remove("active"));
  document.querySelector(`[data-tab="${name}"]`).classList.add("active");
  document.getElementById(`tab-${name}`).classList.add("active");
}

// ── Run causal discovery ──────────────────────────────────────────
async function runDiscovery() {
  const btn   = document.getElementById("run-btn");
  const label = document.getElementById("run-label");
  const algo  = state.algorithm;
  const params = buildParams(algo);

  showLoading(algo);
  btn.disabled = true;
  label.textContent = "Running...";

  try {
    const res  = await fetch(`${API}/discover`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ algorithm: algo, params, layout: state.layout }),
    });
    const data = await res.json();
    if (data.error) throw new Error(data.error);

    const jobId = data.job_id;
    if (!jobId) throw new Error("No Job ID returned from backend.");

    // Start polling the job status
    const result = await pollJobStatus(jobId);

    state.lastResult = result;
    hideLoading();
    renderDAG(result);
    updateMetrics(result);
    renderEdgeTable(result.edge_list, result.columns);
    setStatus("Done", true);
    showToast(`${result.algorithm}: ${result.n_edges} edges in ${result.runtime_s}s`, "success");
    switchTab("dag");

  } catch (err) {
    hideLoading();
    showToast(err.message, "error");
    console.error(err);
  } finally {
    btn.disabled = false;
    label.textContent = "Run Discovery";
  }
}

async function pollJobStatus(jobId) {
  return new Promise((resolve, reject) => {
    const checkStatus = async () => {
      try {
        const res = await fetch(`${API}/job/${jobId}`);
        const job = await res.json();
        if (job.error) {
          reject(new Error(job.error));
          return;
        }
        
        if (job.status === "completed") {
          if (!job.result) {
            reject(new Error("Job completed but returned no result."));
          } else {
            resolve(job.result);
          }
        } else if (job.status === "failed") {
          reject(new Error(job.error || "Causal discovery job execution failed."));
        } else {
          // Status is pending or running. Wait and poll again.
          setTimeout(checkStatus, 1000);
        }
      } catch (err) {
        reject(err);
      }
    };
    setTimeout(checkStatus, 500); // initial check after 500ms
  });
}

function buildParams(algo) {
  const alpha = parseFloat(document.getElementById("alpha-slider")?.value ?? 0.05);
  const ci    = document.getElementById("ci-test")?.value ?? "fisherz";
  const score = document.getElementById("score-fn")?.value ?? "local_score_BIC";
  const thr   = parseFloat(document.getElementById("threshold-slider")?.value ?? 0.5);
  const ea    = parseFloat(document.getElementById("ens-alpha-slider")?.value ?? 0.05);
  
  const stabB = parseInt(document.getElementById("stab-b-slider")?.value ?? 50);
  const stabTh = parseFloat(document.getElementById("stab-th-slider")?.value ?? 0.60);
  const lags = parseInt(document.getElementById("lag-slider")?.value ?? 2);

  if (algo === "pc")       return { alpha, ci_test: ci };
  if (algo === "ges")      return { score_fn: score };
  if (algo === "fci")      return { alpha };
  if (algo === "ensemble") return { alpha: ea, threshold: thr, score_fn: score };
  if (algo === "stability") return { B: stabB, threshold: stabTh, alpha, ci_test: ci };
  if (algo === "var_lingam") return { lags };
  if (algo === "pcmci")      return { lags, alpha };
  return {};
}

// ── DAG rendering ─────────────────────────────────────────────────
function renderDAG(data) {
  const box = document.getElementById("dag-container");

  const isDAG = data.summary?.is_dag;
  const dagLabel = isDAG ? "Yes" : "No (cycle/PAG/Lagged)";
  const dagColor = isDAG ? "var(--green)" : "var(--gold)";

  box.innerHTML = `
    <div class="dag-info-bar">
      <span><strong>${data.algorithm}</strong></span>
      <span>${data.n_nodes} variables</span>
      <span>${data.n_edges} edges</span>
      <span>density ${data.summary?.density ?? "—"}</span>
      <span>DAG: <strong style="color:${dagColor}">${dagLabel}</strong></span>
      <span>${data.runtime_s}s</span>
    </div>
    <div id="plotly-dag" style="flex:1;min-height:580px;width:100%;"></div>`;

  setTimeout(() => drawDAG("plotly-dag", data.edge_list, data.columns, data.algorithm), 50);
}

function drawDAG(divId, edgeList, columns, algorithm) {
  const pos = springLayout(columns, edgeList);

  const COLORS = { PC:"#7c6cf5", GES:"#4da6ff", FCI:"#3ecf8e", ENSEMBLE:"#f5c542", STABILITY:"#ff6b6b", LINGAM:"#a29bfe", VAR_LINGAM:"#00cec9", PCMCI:"#fdcb6e" };
  const accentColor = COLORS[algorithm] || "#7c6cf5";

  // Degree counts
  const inDeg = {}, outDeg = {};
  columns.forEach(c => { inDeg[c]=0; outDeg[c]=0; });
  edgeList.forEach(([s,d]) => {
    if (s in outDeg) outDeg[s]++;
    if (d in inDeg)  inDeg[d]++;
  });

  // Edge traces + arrows
  const edgeX = [], edgeY = [], anns = [];
  edgeList.forEach(([src, dst, conf]) => {
    if (!pos[src] || !pos[dst]) return;
    const [x0,y0] = pos[src], [x1,y1] = pos[dst];
    edgeX.push(x0, x1, null); edgeY.push(y0, y1, null);
    const opacity = 0.25 + 0.65 * (conf ?? 1.0);
    anns.push({
      x: x1, y: y1, ax: x0, ay: y0,
      xref:"x", yref:"y", axref:"x", ayref:"y",
      arrowhead: 2, arrowsize: 1.2, arrowwidth: 1.8,
      arrowcolor: `rgba(125,109,245,${opacity})`,
      standoff: 20,
    });
  });

  // Node traces
  const nx=[], ny=[], nt=[], nh=[], nc=[], ns=[];
  columns.forEach(node => {
    if (!pos[node]) return;
    nx.push(pos[node][0]); ny.push(pos[node][1]);
    nt.push(VAR_LABEL[node] || node);
    const ratio = inDeg[node] / Math.max(1, inDeg[node]+outDeg[node]);
    const l = 35 + ratio * 20;
    nc.push(`hsl(235, 60%, ${l}%)`);
    ns.push(28 + (inDeg[node]+outDeg[node]) * 5);
    nh.push(`<b>${VAR_LABEL[node]||node}</b><br>out: ${outDeg[node]}   in: ${inDeg[node]}`);
  });

  const dark = "#0a0a0a";
  Plotly.newPlot(divId, [
    {
      x: edgeX, y: edgeY, mode: "lines", type: "scatter",
      line: { width: 1.2, color: "rgba(80,80,130,0.4)" },
      hoverinfo: "none", showlegend: false
    },
    {
      x: nx, y: ny, mode: "markers+text", type: "scatter",
      marker: {
        size: ns, color: nc,
        line: { width: 1.5, color: "rgba(200,200,200,0.15)" },
      },
      text: nt, textposition: "top center",
      textfont: { size: 10, color: "#888888", family: "Inter, sans-serif" },
      hovertext: nh, hovertemplate: "%{hovertext}<extra></extra>",
      showlegend: false
    }
  ], {
    paper_bgcolor: dark, plot_bgcolor: dark,
    xaxis: { showgrid:false, zeroline:false, showticklabels:false, showline:false },
    yaxis: { showgrid:false, zeroline:false, showticklabels:false, showline:false },
    annotations: anns, hovermode: "closest",
    margin: { l:24, r:24, t:24, b:24 },
    font: { color: "#666", family: "Inter, sans-serif" },
    hoverlabel: {
      bgcolor: "#111", bordercolor: "#222",
      font: { color: "#e8e8e8", size: 12, family: "JetBrains Mono" }
    },
  }, { responsive: true, displayModeBar: false });
}

function springLayout(nodes, edges) {
  const pos = {};
  nodes.forEach((n, i) => {
    const a = (2 * Math.PI * i) / nodes.length;
    pos[n] = [3 * Math.cos(a), 3 * Math.sin(a)];
  });
  for (let iter = 0; iter < 150; iter++) {
    const f = {};
    nodes.forEach(n => { f[n] = [0,0]; });
    for (let i = 0; i < nodes.length; i++) {
      for (let j = i+1; j < nodes.length; j++) {
        const a=nodes[i], b=nodes[j];
        const dx=pos[a][0]-pos[b][0], dy=pos[a][1]-pos[b][1];
        const d = Math.sqrt(dx*dx+dy*dy) + 0.01;
        const rep = 2.5 / (d*d);
        f[a][0]+=rep*dx/d; f[a][1]+=rep*dy/d;
        f[b][0]-=rep*dx/d; f[b][1]-=rep*dy/d;
      }
    }
    edges.forEach(([s,d]) => {
      if (!pos[s]||!pos[d]) return;
      const dx=pos[d][0]-pos[s][0], dy=pos[d][1]-pos[s][1];
      const dist = Math.sqrt(dx*dx+dy*dy)+0.01;
      const att = 0.06 * dist;
      f[s][0]+=att*dx/dist; f[s][1]+=att*dy/dist;
      f[d][0]-=att*dx/dist; f[d][1]-=att*dy/dist;
    });
    nodes.forEach(n => { pos[n][0]+=f[n][0]*0.1; pos[n][1]+=f[n][1]*0.1; });
  }
  return pos;
}

// ── Metrics ───────────────────────────────────────────────────────
function updateMetrics(data) {
  const set = (id, val) => { const e=document.getElementById(id); if(e) e.textContent = val ?? "—"; };
  set("m-nodes",   data.n_nodes);
  set("m-edges",   data.n_edges);
  set("m-density", data.summary?.density ?? "—");
  set("m-runtime", data.runtime_s ? `${data.runtime_s}s` : "—");
  const dagEl = document.getElementById("m-dag");
  if (dagEl) {
    dagEl.textContent  = data.summary?.is_dag ? "Yes" : "~PAG";
    dagEl.style.color  = data.summary?.is_dag ? "var(--green)" : "var(--gold)";
  }
}

// ── Edge table ────────────────────────────────────────────────────
function renderEdgeTable(edges, columns) {
  const el = document.getElementById("edge-table-container");
  if (!edges?.length) {
    el.innerHTML = `<div class="placeholder" style="min-height:300px;"><h3>No edges found</h3><p>Try lowering the significance level.</p></div>`;
    return;
  }
  const rows = edges.map(([src, dst, conf], i) => {
    const s = VAR_LABEL[src] || src;
    const d = VAR_LABEL[dst] || dst;
    const pct = Math.round((conf ?? 1) * 100);
    return `<tr>
      <td style="color:var(--muted);width:36px;">${i+1}</td>
      <td class="edge-src">${s}</td>
      <td class="edge-arr">→</td>
      <td class="edge-dst">${d}</td>
      <td class="edge-conf">
        <div>${conf.toFixed(3)}</div>
        <div class="conf-bar"><div class="conf-fill" style="width:${pct}%"></div></div>
      </td>
    </tr>`;
  }).join("");

  el.innerHTML = `<table class="edge-table">
    <thead><tr>
      <th>#</th><th>Source (Cause)</th><th></th><th>Target (Effect)</th><th>Confidence</th>
    </tr></thead>
    <tbody>${rows}</tbody>
  </table>`;
}

// ── Correlation heatmap (native Plotly) ───────────────────────────
async function loadCorrelation() {
  const box = document.getElementById("corr-container");
  box.innerHTML = `<div class="placeholder"><div class="spinner" style="margin:auto;"></div></div>`;
  try {
    const r = await fetch(`${API}/dataset/info`);
    const d = await r.json();
    if (d.error) throw new Error(d.error);

    const cols = d.columns;
    const corr = d.correlation;
    const labels = cols.map(c => VAR_LABEL[c] || c);
    const z = cols.map(row => cols.map(col => corr[row]?.[col] ?? 0));

    box.innerHTML = `<div id="plotly-corr" style="width:100%;height:100%;min-height:580px;"></div>`;
    setTimeout(() => {
      const dark = "#0a0a0a";
      Plotly.newPlot("plotly-corr", [{
        type: "heatmap", z, x: labels, y: labels,
        colorscale: [
          [0,   "#1a1040"], [0.25, "#2d2060"],
          [0.5, "#111111"], [0.75, "#1a3060"],
          [1,   "#104080"]
        ],
        zmid: 0, zmin: -1, zmax: 1,
        hovertemplate: "<b>%{y}</b> vs <b>%{x}</b><br>r = %{z:.3f}<extra></extra>",
        showscale: true,
        colorbar: {
          title: { text: "r", font: { color: "#666" } },
          tickfont: { color: "#666", family: "JetBrains Mono" },
          bgcolor: dark, bordercolor: "#222",
        },
      }], {
        paper_bgcolor: dark, plot_bgcolor: dark,
        font: { color: "#666", family: "Inter, sans-serif", size: 10 },
        margin: { l: 120, r: 20, t: 20, b: 120 },
        xaxis: { tickfont: { size: 10, color: "#555" } },
        yaxis: { tickfont: { size: 10, color: "#555" } },
        hoverlabel: { bgcolor: "#111", bordercolor: "#222",
          font: { color: "#e8e8e8", size: 12, family: "JetBrains Mono" } },
      }, { responsive: true, displayModeBar: false });
    }, 50);
  } catch (e) {
    showToast(e.message, "error");
    box.innerHTML = `<div class="placeholder"><h3>Failed to load</h3><p>${e.message}</p></div>`;
  }
}

// ── Degree chart (native Plotly) ──────────────────────────────────
async function loadDegrees() {
  const box = document.getElementById("degree-container");
  box.innerHTML = `<div class="placeholder"><div class="spinner" style="margin:auto;"></div></div>`;
  try {
    const r = await fetch(`${API}/visualize/degree_chart`);
    const d = await r.json();
    if (d.error) throw new Error(d.error);
    box.innerHTML = `<div style="width:100%;height:100%;min-height:480px;" id="degree-inject">${d.html}</div>`;
  } catch (e) {
    showToast(e.message, "error");
    box.innerHTML = `<div class="placeholder"><h3>No degree chart available</h3><p>Ensure you run some discovery first.</p></div>`;
  }
}

async function loadAgreement() {
  const box = document.getElementById("agreement-container");
  box.innerHTML = `<div class="placeholder"><div class="spinner" style="margin:auto;"></div></div>`;
  try {
    const r = await fetch(`${API}/visualize/edge_agreement`);
    const d = await r.json();
    if (d.error) throw new Error(d.error);
    box.innerHTML = `<div style="width:100%;height:100%;min-height:480px;">${d.html}</div>`;
  } catch (e) {
    showToast(e.message, "error");
    box.innerHTML = `<div class="placeholder"><h3>No edge agreement available</h3><p>Ensure you run Ensemble mode first.</p></div>`;
  }
}

// ── Causal Effect Estimation (ATE) ───────────────────────────────
async function calculateATE() {
  const tr = document.getElementById("effect-treatment").value;
  const ou = document.getElementById("effect-outcome").value;
  const resultsDiv = document.getElementById("effect-results");
  
  try {
    const r = await fetch(`${API}/effect`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ treatment: tr, outcome: ou, algo: state.algorithm })
    });
    const d = await r.json();
    if (d.error) throw new Error(d.error);
    
    document.getElementById("ate-point").textContent = d.ate.toFixed(4);
    document.getElementById("ate-se").textContent = d.std_error.toFixed(4);
    document.getElementById("ate-ci").textContent = `[${d.ci_lower.toFixed(4)}, ${d.ci_upper.toFixed(4)}]`;
    document.getElementById("ate-pval").textContent = d.p_value.toFixed(4);
    
    const covs = d.backdoor_vars.length > 0 
      ? d.backdoor_vars.map(c => VAR_LABEL[c] || c).join(", ") 
      : "None (Direct relationship without confounders)";
    document.getElementById("ate-covariates").textContent = covs;
    
    resultsDiv.style.display = "block";
    showToast("ATE Estimated successfully", "success");
  } catch (e) {
    showToast(e.message, "error");
  }
}

// ── Invariant Causal Prediction (ICP) ─────────────────────────────
async function runICP() {
  const target = document.getElementById("icp-target").value;
  const resultsDiv = document.getElementById("icp-results");
  
  try {
    const r = await fetch(`${API}/icp`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ target: target, alpha: 0.05 })
    });
    const d = await r.json();
    if (d.error) throw new Error(d.error);
    
    const parents = d.causal_parents.length > 0 
      ? d.causal_parents.map(c => VAR_LABEL[c] || c).join(", ") 
      : "No invariant causal parents detected at alpha=0.05";
      
    document.getElementById("icp-parents-list").textContent = parents;
    
    // Subsets list
    const subContainer = document.getElementById("icp-subsets");
    subContainer.innerHTML = "";
    Object.entries(d.p_values).forEach(([subset, pval]) => {
      const el = document.createElement("div");
      el.style.display = "flex";
      el.style.justifyContent = "space-between";
      el.style.padding = "4px 8px";
      el.style.borderBottom = "1px solid #1a1a1a";
      
      const cleanSet = subset.replace(/[()']/g, "").split(", ").map(c => VAR_LABEL[c] || c).join(", ");
      const nameSpan = document.createElement("span");
      nameSpan.textContent = cleanSet || "Empty set (Y ~ intercept)";
      
      const pvalSpan = document.createElement("span");
      pvalSpan.textContent = `p = ${pval.toFixed(4)}`;
      pvalSpan.style.color = pval >= 0.05 ? "var(--green)" : "var(--muted)";
      
      el.appendChild(nameSpan);
      el.appendChild(pvalSpan);
      subContainer.appendChild(el);
    });
    
    resultsDiv.style.display = "block";
    showToast("ICP Analysis completed", "success");
  } catch (e) {
    showToast(e.message, "error");
  }
}

// ── Export ────────────────────────────────────────────────────────
async function exportEdges() {
  const algo = state.algorithm;
  try {
    const r = await fetch(`${API}/export/edges?algo=${algo}`);
    const d = await r.json();
    if (d.error) { showToast(d.error, "error"); return; }
    const blob = new Blob([JSON.stringify(d, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url; a.download = `edges_${algo}.json`;
    a.click(); URL.revokeObjectURL(url);
    showToast("Edge list downloaded.", "success");
  } catch (e) { showToast(e.message, "error"); }
}

async function exportPNG() {
  const algo = state.algorithm;
  try {
    const r = await fetch(`${API}/export/dag?algo=${algo}`);
    const d = await r.json();
    if (d.error) { showToast(d.error, "error"); return; }
    showToast(`Saved to outputs/dag_${algo}.png`, "success");
  } catch (e) { showToast(e.message, "error"); }
}

// ── UI helpers ────────────────────────────────────────────────────
function setStatus(text, ok) {
  const el = document.getElementById("status-badge");
  el.textContent = text;
  el.className = ok ? "badge badge-green" : "badge";
  if (!ok) { el.style.color = "var(--red)"; el.style.borderColor = "rgba(248,113,113,0.2)"; }
}

function showLoading(algo) {
  const names = { 
    pc: "PC Algorithm", 
    ges: "GES Algorithm", 
    fci: "FCI Algorithm", 
    ensemble: "Ensemble Consensus", 
    stability: "Stability Selection",
    lingam: "DirectLiNGAM",
    var_lingam: "VAR-LiNGAM",
    pcmci: "PCMCI time-series"
  };
  document.getElementById("loading-title").textContent = names[algo] ?? algo;
  document.getElementById("loading-sub").textContent =
    algo === "ensemble" ? "Running PC + GES + FCI, then building consensus" :
    algo === "stability" ? "Bootstrapping PC selection probability matrix..." :
    "Performing causal discovery tests on macroeconomic dataset";
  const pf = document.getElementById("progress-fill");
  pf.style.animation = "none";
  requestAnimationFrame(() => { pf.style.animation = "progress-anim 45s linear forwards"; });
  document.getElementById("loading-overlay").style.display = "flex";
}
function hideLoading() { document.getElementById("loading-overlay").style.display = "none"; }

let _toastTimer;
function showToast(msg, type = "") {
  const t = document.getElementById("toast");
  t.textContent = msg; t.className = `toast ${type} show`;
  clearTimeout(_toastTimer);
  _toastTimer = setTimeout(() => t.classList.remove("show"), 4500);
}
