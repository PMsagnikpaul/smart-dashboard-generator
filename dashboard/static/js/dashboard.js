(() => {
  const $ = (id) => document.getElementById(id);
  let currentDatasetId = null;
  let chartInstances = [];
  let currentCharts = [];
  let answers = [];

  function csrfToken() {
    const input = document.querySelector("[name=csrfmiddlewaretoken]");
    if (input) return input.value;
    const match = document.cookie.match(/(?:^|; )csrftoken=([^;]+)/);
    return match ? decodeURIComponent(match[1]) : "";
  }
  function escapeHtml(value) {
    return String(value ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
  }
  function show(state) {
    $("emptyState").classList.toggle("d-none", state !== "empty");
    $("loadingState").classList.toggle("d-none", state !== "loading");
    $("dashboardState").classList.toggle("d-none", state !== "dashboard");
    $("newFileBtn").classList.toggle("d-none", state !== "dashboard");
  }
  function setError(message) {
    const el = $("uploadError");
    el.textContent = message;
    el.classList.remove("d-none");
  }
  async function uploadFile(file) {
    $("uploadError").classList.add("d-none");
    if (!file) return;
    if (!file.name.toLowerCase().endsWith(".csv")) { setError("Please select a CSV file."); return; }
    show("loading");
    const form = new FormData();
    form.append("file", file);
    try {
      const response = await fetch(APP_CONFIG.uploadUrl, {method:"POST", body:form, headers:{"X-CSRFToken":csrfToken()}});
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "Upload failed.");
      currentDatasetId = data.dataset_id;
      answers = [];
      renderDashboard(data);
      show("dashboard");
      window.scrollTo({top:0, behavior:"smooth"});
    } catch (error) {
      show("empty");
      setError(error.message || "Something went wrong while uploading.");
    }
  }
  function renderDashboard(data) {
    $("fileName").textContent = data.dataset.filename;
    $("fileMeta").textContent = `${data.dataset.rows.toLocaleString()} rows · ${data.dataset.columns} columns`;
    $("fileSize").textContent = `${(data.dataset.size / 1024).toFixed(1)} KB`;
    $("typeBadges").innerHTML = data.profiles.map(p => `<span class="badge-type type-${p.type}">${escapeHtml(p.name)} · ${p.type}</span>`).join("");
    $("dataQuality").innerHTML = [
      ["Rows", data.dataset.rows.toLocaleString()], ["Columns", data.dataset.columns],
      ["Missing values", data.dataset.missing.toLocaleString()], ["Duplicate rows", data.dataset.duplicates.toLocaleString()]
    ].map(([label,value]) => `<div class="col-6 col-md-3"><div class="small text-secondary">${label}</div><strong>${value}</strong></div>`).join("");
    renderSummary(data.insights);
    renderKpis(data.kpis);
    currentCharts = data.charts || [];
    renderCharts(currentCharts);
    renderPreview(data.preview);
    renderSuggestions(data.insights.suggested_questions || []);
    $("answerList").innerHTML = "";
    $("askError").classList.add("d-none");
  }
  function renderSummary(summary) {
    $("aiSource").textContent = summary.source || "AI generated";
    $("summaryContent").innerHTML = `
      <div class="small text-primary fw-semibold mb-1">${escapeHtml(summary.dataset_type || "Dataset analysis")}</div>
      <h3 class="h4 fw-bold">${escapeHtml(summary.headline || "Your dataset is ready to explore")}</h3>
      <p class="text-secondary">${escapeHtml(summary.overview || "")}</p>
      <div class="row g-4">
        <div class="col-lg-7"><h6 class="fw-bold">Key insights</h6><ul class="insight-list">${(summary.key_insights||[]).map(x=>`<li>${escapeHtml(x)}</li>`).join("")}</ul>
        <h6 class="fw-bold mt-3">Potential anomalies</h6>${(summary.anomalies||[]).length ? `<ul class="insight-list">${summary.anomalies.map(x=>`<li>${escapeHtml(x)}</li>`).join("")}</ul>` : `<p class="small text-secondary mb-0">No major data-quality anomalies were highlighted.</p>`}</div>
        <div class="col-lg-5"><h6 class="fw-bold">Recommendations</h6><ul class="insight-list">${(summary.recommendations||[]).map(x=>`<li>${escapeHtml(x)}</li>`).join("")}</ul></div>
      </div>`;
  }
  function renderKpis(kpis) {
    $("kpiGrid").innerHTML = (kpis || []).map(k => `<div class="col"><div class="surface-card kpi-card"><div class="d-flex justify-content-between align-items-start mb-3"><div class="kpi-label">${escapeHtml(k.label)}</div><span class="kpi-icon"><i class="bi ${escapeHtml(k.icon || "bi-activity")}"></i></span></div><div class="kpi-value">${escapeHtml(k.value)}</div><div class="small text-secondary mt-1">${escapeHtml(k.subtitle || "")}</div></div></div>`).join("");
  }
  function chartTheme() {
    const dark = document.documentElement.getAttribute("data-bs-theme") === "dark";
    return {text:dark ? "#CBD5E1" : "#64748B", grid:dark ? "#26334D" : "#E2E8F0"};
  }
  function renderCharts(charts) {
    chartInstances.forEach(c => c.destroy()); chartInstances = [];
    $("chartGrid").innerHTML = "";
    if (!charts.length) { $("chartGrid").innerHTML = `<div class="col-12"><div class="surface-card p-4 text-secondary">No chartable column combinations were found. Your dataset profile and KPIs are still available.</div></div>`; return; }
    charts.forEach((chart, index) => {
      const id = `chart-${Date.now()}-${index}`;
      const col = document.createElement("div"); col.className = "col-12 col-lg-6 fade-in";
      col.innerHTML = `<div class="surface-card chart-card"><h6 class="fw-bold mb-3">${escapeHtml(chart.title)}</h6><div class="chart-wrap"><canvas id="${id}" role="img" aria-label="${escapeHtml(chart.title)}"></canvas></div></div>`;
      $("chartGrid").appendChild(col);
      try { chartInstances.push(createChart($(id), chart)); } catch (e) { console.warn("Chart skipped", e); col.remove(); }
    });
  }
  function createChart(canvas, chart) {
    const theme = chartTheme();
    const isScatter = chart.type === "scatter";
    const type = isScatter ? "scatter" : (["line","bar","doughnut","pie"].includes(chart.type) ? chart.type : "bar");
    const dataset = isScatter
      ? [{label:chart.y_label || "Values",data:chart.points || [],backgroundColor:"#2563EB"}]
      : [{label:chart.y_label || "Value",data:chart.values || [],backgroundColor:(type==="line" ? "rgba(37,99,235,.15)" : (chart.colors || ["#2563EB"])),borderColor:"#2563EB",borderWidth:type==="line"?2:1,fill:type==="line",tension:.35}];
    return new Chart(canvas, {type, data:{labels:chart.labels || undefined,datasets:dataset},
      options:{responsive:true,maintainAspectRatio:false,plugins:{legend:{display:["pie","doughnut"].includes(type),labels:{color:theme.text}},tooltip:{enabled:true}},
        scales:["pie","doughnut"].includes(type)?{}:{x:{ticks:{color:theme.text},grid:{color:theme.grid},title:{display:!!chart.x_label,text:chart.x_label,color:theme.text}},y:{beginAtZero:true,ticks:{color:theme.text},grid:{color:theme.grid},title:{display:!!chart.y_label,text:chart.y_label,color:theme.text}}}}});
  }
  function renderPreview(preview) {
    const table = $("previewTable");
    table.innerHTML = `<thead><tr>${preview.columns.map(c=>`<th scope="col">${escapeHtml(c)}</th>`).join("")}</tr></thead><tbody>${preview.rows.map(row=>`<tr>${row.map(v=>`<td>${escapeHtml(v === null ? "—" : v)}</td>`).join("")}</tr>`).join("")}</tbody>`;
  }
  function renderSuggestions(questions) {
    $("suggestionChips").innerHTML = questions.slice(0,4).map(q=>`<button type="button" class="suggestion-chip">${escapeHtml(q)}</button>`).join("");
    $("suggestionChips").querySelectorAll("button").forEach(btn => btn.addEventListener("click", () => { $("questionInput").value = btn.textContent; submitQuestion(); }));
  }
  async function submitQuestion() {
    const question = $("questionInput").value.trim();
    if (!question || !currentDatasetId) return;
    $("askError").classList.add("d-none");
    $("askBtn").disabled = true;
    const loading = document.createElement("div"); loading.className = "answer-card text-secondary"; loading.innerHTML = `<span class="spinner-border spinner-border-sm text-primary me-2"></span>Thinking...`;
    $("answerList").prepend(loading);
    try {
      const response = await fetch(APP_CONFIG.askUrl, {method:"POST", headers:{"Content-Type":"application/json","X-CSRFToken":csrfToken()}, body:JSON.stringify({dataset_id:currentDatasetId,question})});
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "Could not answer that question.");
      loading.remove();
      renderAnswer(data.result);
      $("questionInput").value = "";
    } catch (error) {
      loading.remove();
      $("askError").textContent = error.message || "Please rephrase your question and try again.";
      $("askError").classList.remove("d-none");
    } finally { $("askBtn").disabled = false; }
  }
  function renderAnswer(result) {
    const card = document.createElement("article"); card.className = "answer-card";
    const table = result.table && result.table.length ? `<div class="table-responsive mt-3"><table class="table table-sm table-striped mb-0"><thead><tr>${Object.keys(result.table[0]).map(k=>`<th>${escapeHtml(k)}</th>`).join("")}</tr></thead><tbody>${result.table.map(row=>`<tr>${Object.values(row).map(v=>`<td>${escapeHtml(v)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>` : "";
    const chartId = `answer-chart-${Date.now()}`;
    const metric = result.metric?.column
      ? `${result.metric.aggregation || ""} ${result.metric.column}`.trim()
      : (result.metric?.aggregation ? `${result.metric.aggregation} of records` : "");
    card.innerHTML = `<div class="small text-secondary mb-2 d-flex flex-wrap justify-content-between gap-2"><span><i class="bi bi-chat-left-text me-1"></i>${escapeHtml(result.question)}</span><span class="badge text-bg-light border">${escapeHtml(result.engine || "Pandas analysis")}</span></div>
      <div class="fw-semibold">${escapeHtml(result.answer)}</div>
      ${result.applied?.length ? `<div class="mt-3"><span class="small text-secondary me-2">Applied</span>${result.applied.map(x=>`<span class="badge text-bg-light border text-secondary me-1 mb-1">${escapeHtml(x)}</span>`).join("")}</div>` : ""}
      ${(result.grouping || metric) ? `<div class="small text-secondary mt-2">${result.grouping ? `Grouping: ${escapeHtml(result.grouping)}` : ""}${result.grouping && metric ? " · " : ""}${metric ? `Metric: ${escapeHtml(metric)}` : ""}</div>` : ""}
      ${table}
      ${result.chart ? `<div class="answer-chart mt-3"><canvas id="${chartId}"></canvas></div>` : ""}
      <div class="small text-secondary mt-3">${escapeHtml(result.note || "")}</div>`;
    $("answerList").prepend(card);
    if (result.chart) {
      try {
        const instance = createChart($(chartId), result.chart);
        chartInstances.push(instance);
        answers.push({canvasId: chartId, chart: result.chart});
      } catch(e) { console.warn("Answer chart could not be rendered", e); }
    }
  }
  async function resetCurrent() {
    if (currentDatasetId) {
      try { await fetch(APP_CONFIG.resetUrl,{method:"POST",headers:{"Content-Type":"application/json","X-CSRFToken":csrfToken()},body:JSON.stringify({dataset_id:currentDatasetId})}); } catch(e) {}
    }
    currentDatasetId = null; answers = []; chartInstances.forEach(c=>c.destroy()); chartInstances=[];
    $("fileInput").value = ""; show("empty"); window.scrollTo({top:0,behavior:"smooth"});
  }

  $("browseBtn").addEventListener("click", e => { e.stopPropagation(); $("fileInput").click(); });
  $("dropZone").addEventListener("click", () => $("fileInput").click());
  $("dropZone").addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("fileInput").click(); }});
  $("fileInput").addEventListener("change", e => uploadFile(e.target.files[0]));
  ["dragenter","dragover"].forEach(ev => $("dropZone").addEventListener(ev,e=>{e.preventDefault();$("dropZone").classList.add("dragover");}));
  ["dragleave","drop"].forEach(ev => $("dropZone").addEventListener(ev,e=>{e.preventDefault();$("dropZone").classList.remove("dragover");}));
  $("dropZone").addEventListener("drop", e => uploadFile(e.dataTransfer.files[0]));
  $("newFileBtn").addEventListener("click", resetCurrent);
  $("askForm").addEventListener("submit", e=>{e.preventDefault();submitQuestion();});
  $("themeToggle").addEventListener("click", () => {
    const next = document.documentElement.getAttribute("data-bs-theme") === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-bs-theme", next); localStorage.setItem("sdg-theme", next);
    $("themeToggle").innerHTML = next === "dark" ? '<i class="bi bi-sun"></i>' : '<i class="bi bi-moon-stars"></i>';
    if (!$("dashboardState").classList.contains("d-none")) {
      renderCharts(currentCharts);
      answers.forEach(answer => {
        const canvas = $(answer.canvasId);
        if (canvas) {
          try { chartInstances.push(createChart(canvas, answer.chart)); }
          catch(e) { console.warn("Could not refresh answer chart", e); }
        }
      });
    }
  });
  $("themeToggle").innerHTML = document.documentElement.getAttribute("data-bs-theme") === "dark" ? '<i class="bi bi-sun"></i>' : '<i class="bi bi-moon-stars"></i>';

  const sampleSales = `Order_ID,Order_Date,Product,Category,Region,Revenue,Quantity
1001,2026-01-05,Laptop,Electronics,North,78000,2
1002,2026-01-12,Phone,Electronics,South,42000,3
1003,2026-02-02,Desk,Furniture,East,18000,2
1004,2026-02-18,Chair,Furniture,West,12000,4
1005,2026-03-07,Monitor,Electronics,North,25000,5
1006,2026-03-19,Phone,Electronics,East,56000,4
1007,2026-04-03,Desk,Furniture,South,22000,3
1008,2026-04-21,Laptop,Electronics,West,95000,2
1009,2026-05-11,Chair,Furniture,North,15000,5
1010,2026-05-26,Monitor,Electronics,South,30000,6
1011,2026-06-04,Phone,Electronics,West,63000,5
1012,2026-06-16,Desk,Furniture,East,26000,4`;
  const sampleHR = `Employee_ID,Name,Department,Salary,Joining_Date,Experience,Active
E001,Aarav,Engineering,72000,2021-04-12,5,True
E002,Diya,Sales,54000,2022-06-18,4,True
E003,Rohan,Engineering,88000,2019-02-10,8,True
E004,Anaya,HR,48000,2023-01-09,3,True
E005,Ishaan,Marketing,61000,2020-09-22,6,False
E006,Meera,Sales,58000,2021-11-03,5,True
E007,Kabir,Engineering,93000,2018-07-15,9,True
E008,Sara,HR,51000,2022-03-28,4,True
E009,Arjun,Marketing,67000,2019-12-05,7,True
E010,Tara,Sales,56000,2024-02-14,2,True`;
  function sampleFile(name, content) { return new File([content], name, {type:"text/csv"}); }
  $("salesSample").addEventListener("click",()=>uploadFile(sampleFile("sample_sales.csv",sampleSales)));
  $("hrSample").addEventListener("click",()=>uploadFile(sampleFile("sample_hr.csv",sampleHR)));
})();
