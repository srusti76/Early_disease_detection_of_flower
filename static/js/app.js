const TAB_META = {
  dashboard: ["Dashboard", "Overview of flower inspections, infection alerts, and field conditions"],
  inspect: ["Image Inspection", "Upload a tomato flower or any flower/bud image for ML analysis"],
  history: ["Inspection History", "Browse past inspections and open individual record details"],
  environment: ["Environmental Monitoring", "Track temperature and humidity context across your farm"],
  alerts: ["Alerts", "Review suspected or visible flower infection alerts and suggested actions"],
};

const chartInstances = {};

function escapeHtml(value) {
  if (value === null || value === undefined) return "";
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function formatDate(iso) {
  if (!iso) return "--";
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? escapeHtml(iso) : d.toLocaleString();
}

function predictionBadge(prediction) {
  const clsMap = {
    "Healthy": "badge-healthy",
    "Suspected infection": "badge-suspected",
    "Visible infection": "badge-visible",
    "Natural ageing": "badge-ageing",
    "Physical damage": "badge-damage",
    "Uncertain": "badge-uncertain",
  };
  return `<span class="badge ${clsMap[prediction] || "badge-uncertain"}">${escapeHtml(prediction)}</span>`;
}

async function apiJson(url, options) {
  const res = await fetch(url, options);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.error || `Request failed (${res.status})`);
  }
  return data;
}

function switchTab(tabName) {
  document.querySelectorAll(".nav-item").forEach((el) => {
    el.classList.toggle("active", el.dataset.tab === tabName);
  });
  document.querySelectorAll(".tab-panel").forEach((el) => {
    el.classList.toggle("active", el.id === `tab-${tabName}`);
  });
  const [title, sub] = TAB_META[tabName] || ["Dashboard", ""];
  document.getElementById("header-title").textContent = title;
  document.getElementById("header-subtitle").textContent = sub;

  if (tabName === "dashboard") loadDashboard();
  if (tabName === "history") loadHistory();
  if (tabName === "environment") loadEnvironment();
  if (tabName === "alerts") loadAlerts();
}

function renderBarFallback(containerId, labels, values, colors) {
  const el = document.getElementById(containerId);
  const max = Math.max(1, ...values);
  el.classList.remove("hidden");
  el.innerHTML = labels
    .map(
      (lbl, idx) => `
      <div style="margin-bottom:8px;">
        <div style="display:flex;justify-content:space-between;font-size:0.84rem;">
          <span>${escapeHtml(lbl)}</span><strong>${values[idx]}</strong>
        </div>
        <div style="height:10px;background:#eef5ef;border-radius:999px;overflow:hidden;">
          <div style="height:100%;width:${Math.round((values[idx] / max) * 100)}%;background:${colors[idx]};"></div>
        </div>
      </div>`
    )
    .join("");
}

function renderSvgLineFallback(containerId, labels, values, color, unit) {
  const el = document.getElementById(containerId);
  el.classList.remove("hidden");
  if (!values.length) {
    el.innerHTML = '<p class="empty-msg">No readings yet.</p>';
    return;
  }
  const w = 480;
  const h = 180;
  const pad = 34;
  let minV = Math.min(...values);
  let maxV = Math.max(...values);
  if (minV === maxV) {
    minV -= 2;
    maxV += 2;
  }
  const pts = values
    .map((v, i) => {
      const x = values.length === 1 ? w / 2 : pad + (i / (values.length - 1)) * (w - pad * 2);
      const y = h - pad - ((v - minV) / (maxV - minV)) * (h - pad * 2);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
  el.innerHTML = `
    <svg viewBox="0 0 ${w} ${h}" width="100%" height="${h}">
      <line x1="${pad}" y1="${pad}" x2="${pad}" y2="${h - pad}" stroke="#cbd5e1"/>
      <line x1="${pad}" y1="${h - pad}" x2="${w - pad}" y2="${h - pad}" stroke="#cbd5e1"/>
      <text x="4" y="${pad + 8}" font-size="11" fill="#64748b">${maxV.toFixed(1)}${unit}</text>
      <text x="4" y="${h - pad}" font-size="11" fill="#64748b">${minV.toFixed(1)}${unit}</text>
      <polyline fill="none" stroke="${color}" stroke-width="2.5" points="${pts}" />
    </svg>`;
}

function drawChart(canvasId, fallbackId, type, labels, values, label, colors, unit = "") {
  const canvas = document.getElementById(canvasId);
  const fallback = document.getElementById(fallbackId);

  if (typeof Chart === "undefined") {
    canvas.classList.add("hidden");
    if (type === "bar") {
      renderBarFallback(fallbackId, labels, values, colors);
    } else {
      renderSvgLineFallback(fallbackId, labels, values, colors[0], unit);
    }
    return;
  }

  canvas.classList.remove("hidden");
  fallback.classList.add("hidden");

  if (chartInstances[canvasId]) {
    chartInstances[canvasId].destroy();
  }

  chartInstances[canvasId] = new Chart(canvas.getContext("2d"), {
    type,
    data: {
      labels,
      datasets: [
        {
          label,
          data: values,
          backgroundColor: type === "bar" ? colors : `${colors[0]}22`,
          borderColor: type === "bar" ? colors : colors[0],
          borderWidth: 2,
          tension: 0.25,
          fill: type === "line",
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: type === "line" } },
      scales: { y: { beginAtZero: type === "bar" } },
    },
  });
}

async function loadDashboard() {
  const data = await apiJson("/api/dashboard");
  const s = data.summary || {};

  document.getElementById("kpi-total").textContent = s.total_inspected || 0;
  document.getElementById("kpi-healthy").textContent = s.healthy_count || 0;
  document.getElementById("kpi-suspected").textContent = s.suspected_count || 0;
  document.getElementById("kpi-visible").textContent = s.visible_count || 0;
  document.getElementById("kpi-uncertain").textContent = s.uncertain_count || 0;

  const badge = document.getElementById("nav-alert-count");
  const activeCount = s.active_alerts_count || 0;
  badge.textContent = activeCount;
  badge.classList.toggle("hidden", activeCount === 0);

  drawChart(
    "dashboard-chart",
    "dashboard-chart-fallback",
    "bar",
    ["Healthy", "Suspected", "Visible", "Natural ageing", "Physical damage", "Uncertain"],
    [
      s.healthy_count || 0,
      s.suspected_count || 0,
      s.visible_count || 0,
      s.natural_ageing_count || 0,
      s.physical_damage_count || 0,
      s.uncertain_count || 0,
    ],
    "Inspected Flowers",
    ["#16a34a", "#d97706", "#dc2626", "#7c3aed", "#ea580c", "#6b7280"]
  );

  const alertsEl = document.getElementById("dashboard-alerts");
  if (!data.latest_alerts.length) {
    alertsEl.innerHTML = '<p class="empty-msg">No infection alerts recorded yet.</p>';
  } else {
    alertsEl.innerHTML = data.latest_alerts
      .map(
        (a) => `
        <div class="alert-card ${a.alert_level === "High" ? "level-high" : ""} ${a.status === "Resolved" ? "status-resolved" : ""}">
          <div class="alert-left">
            <img class="thumb" src="${escapeHtml(a.image_url)}" alt="Alert flower" />
            <div>
              <div>${predictionBadge(a.prediction)} <strong>${(a.confidence * 100).toFixed(1)}%</strong> · <span class="muted">${escapeHtml(a.status)}</span></div>
              <div style="font-size:0.86rem;margin-top:4px;">${escapeHtml(a.message)}</div>
              <div class="muted" style="font-size:0.78rem;">${formatDate(a.created_at)}</div>
            </div>
          </div>
        </div>`
      )
      .join("");
  }

  const tbody = document.getElementById("dashboard-recent-body");
  if (!data.recent_activity.length) {
    tbody.innerHTML = '<tr><td colspan="6" class="empty-msg">No inspections yet. Upload an image in Image Inspection.</td></tr>';
  } else {
    tbody.innerHTML = data.recent_activity
      .map(
        (r) => `
        <tr>
          <td><img class="thumb" src="${escapeHtml(r.image_url)}" alt="Flower sample" /></td>
          <td>${predictionBadge(r.prediction)}</td>
          <td>${(r.confidence * 100).toFixed(1)}%</td>
          <td>${r.temperature ?? "--"}°C / ${r.humidity ?? "--"}%</td>
          <td>${formatDate(r.created_at)}</td>
          <td><button class="btn btn-outline" onclick="openDetail(${r.id})">View</button></td>
        </tr>`
      )
      .join("");
  }
}

async function loadHistory() {
  const params = new URLSearchParams();
  const dateVal = document.getElementById("history-date").value;
  const predVal = document.getElementById("history-prediction").value;
  if (dateVal) params.set("date", dateVal);
  if (predVal) params.set("prediction", predVal);

  const data = await apiJson(`/api/history?${params.toString()}`);
  const tbody = document.getElementById("history-body");
  if (!data.records.length) {
    tbody.innerHTML = '<tr><td colspan="7" class="empty-msg">No inspection records match the selected filters.</td></tr>';
    return;
  }

  tbody.innerHTML = data.records
    .map(
      (r) => `
      <tr>
        <td><img class="thumb" src="${escapeHtml(r.image_url)}" alt="Flower sample" /></td>
        <td>${predictionBadge(r.prediction)}</td>
        <td>${(r.confidence * 100).toFixed(1)}%</td>
        <td>${r.temperature != null ? r.temperature + " °C" : "--"}</td>
        <td>${r.humidity != null ? r.humidity + " %" : "--"}</td>
        <td>${formatDate(r.created_at)}</td>
        <td><button class="btn btn-outline" onclick="openDetail(${r.id})">View Details</button></td>
      </tr>`
    )
    .join("");
}

window.openDetail = async function openDetail(id) {
  const data = await apiJson(`/api/history/${id}`);
  const r = data.record;
  const alertHtml = data.alert
    ? `<div class="advisory-banner" style="background:#fef2f2;border-color:#fecaca;color:#991b1b;">
         <strong>Alert (${escapeHtml(data.alert.status)}):</strong> ${escapeHtml(data.alert.suggested_action)}
       </div>`
    : "";

  document.getElementById("modal-body").innerHTML = `
    <h3 style="margin-top:0;">Inspection Record #${r.id}</h3>
    <img src="${escapeHtml(r.image_url)}" alt="Flower inspection" style="width:100%;max-height:300px;object-fit:contain;border-radius:10px;background:#f8fcf9;margin-bottom:12px;" />
    <div style="display:flex;align-items:center;gap:10px;margin-bottom:8px;">
      ${predictionBadge(r.prediction)}
      <strong>Confidence: ${(r.confidence * 100).toFixed(1)}%</strong>
    </div>
    <p class="muted" style="margin-bottom:10px;">Inspected: ${formatDate(r.created_at)} · Temp: ${r.temperature ?? "--"}°C · Humidity: ${r.humidity ?? "--"}%</p>
    ${alertHtml}
    <p><strong>Explanation:</strong> ${escapeHtml(r.explanation)}</p>
    <p><strong>Recommendation:</strong> ${escapeHtml(r.recommendation)}</p>
    <p class="muted">${escapeHtml(r.environment_context)}</p>
  `;
  document.getElementById("detail-modal").classList.remove("hidden");
};

async function loadEnvironment() {
  const data = await apiJson("/api/environment?limit=30");
  const records = data.records || [];
  const latestBox = document.getElementById("env-latest-box");

  if (!data.latest) {
    latestBox.innerHTML = '<p class="empty-msg">No environmental readings recorded yet.</p>';
  } else {
    const l = data.latest;
    latestBox.innerHTML = `
      <div class="mini-stat"><span>Temperature</span><strong>${l.temperature} °C</strong></div>
      <div class="mini-stat"><span>Relative Humidity</span><strong>${l.humidity} %</strong></div>
      <div class="mini-stat"><span>Source</span><strong>${escapeHtml(l.source_label)}</strong></div>
      <div class="mini-stat"><span>Recorded</span><strong style="font-size:0.9rem;">${formatDate(l.created_at)}</strong></div>
    `;
  }

  const labels = records.map((r) => new Date(r.created_at).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }));
  drawChart(
    "temp-chart",
    "temp-chart-fallback",
    "line",
    labels,
    records.map((r) => r.temperature),
    "Temperature (°C)",
    ["#d97706"],
    "°C"
  );
  drawChart(
    "hum-chart",
    "hum-chart-fallback",
    "line",
    labels,
    records.map((r) => r.humidity),
    "Relative Humidity (%)",
    ["#0284c7"],
    "%"
  );

  const tbody = document.getElementById("env-table-body");
  const rev = [...records].reverse();
  tbody.innerHTML = rev.length
    ? rev
        .map(
          (r) => `
          <tr>
            <td>${r.temperature} °C</td>
            <td>${r.humidity} %</td>
            <td><span class="badge ${r.is_sample ? "badge-sample" : "badge-manual"}">${escapeHtml(r.source_label)}</span></td>
            <td>${formatDate(r.created_at)}</td>
          </tr>`
        )
        .join("")
    : '<tr><td colspan="4" class="empty-msg">No environmental records yet.</td></tr>';
}

async function loadAlerts() {
  const statusVal = document.getElementById("alerts-status-filter").value;
  const query = statusVal ? `?status=${encodeURIComponent(statusVal)}` : "";
  const data = await apiJson(`/api/alerts${query}`);
  const container = document.getElementById("alerts-container");

  if (!data.alerts.length) {
    container.innerHTML = '<p class="empty-msg">No alerts found.</p>';
    return;
  }

  container.innerHTML = data.alerts
    .map(
      (a) => `
      <div class="alert-card ${a.alert_level === "High" ? "level-high" : ""} ${a.status === "Resolved" ? "status-resolved" : ""}">
        <div class="alert-left">
          <img class="thumb" src="${escapeHtml(a.image_url)}" alt="Alert flower" onclick="openDetail(${a.inspection_id})" style="cursor:pointer;" />
          <div>
            <div>
              ${predictionBadge(a.prediction)}
              <strong>${(a.confidence * 100).toFixed(1)}%</strong>
              · <span class="badge ${a.alert_level === "High" ? "badge-visible" : "badge-suspected"}">${escapeHtml(a.alert_level)} Alert</span>
              · <span class="muted">Status: ${escapeHtml(a.status)}</span>
            </div>
            <p style="margin:6px 0 4px;"><strong>Suggested Action:</strong> ${escapeHtml(a.suggested_action)}</p>
            <span class="muted">${formatDate(a.created_at)}</span>
          </div>
        </div>
        <div class="button-group">
          ${a.status === "Active" ? `<button class="btn btn-outline" onclick="setAlertStatus(${a.id}, 'Reviewed')">Mark Reviewed</button>` : ""}
          ${a.status !== "Resolved" ? `<button class="btn btn-primary" onclick="setAlertStatus(${a.id}, 'Resolved')">Resolve</button>` : ""}
        </div>
      </div>`
    )
    .join("");
}

window.setAlertStatus = async function setAlertStatus(id, status) {
  await apiJson(`/api/alerts/${id}/status`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ status }),
  });
  await Promise.all([loadAlerts(), loadDashboard()]);
};

function setupInspectionUpload() {
  const fileInput = document.getElementById("flower-file-input");
  const dropzone = document.getElementById("dropzone");
  const preview = document.getElementById("image-preview");
  const placeholder = document.getElementById("preview-placeholder");
  const errBox = document.getElementById("inspect-error");

  const showPreview = (file) => {
    if (!file) return;
    const reader = new FileReader();
    reader.onload = (e) => {
      preview.src = e.target.result;
      preview.classList.remove("hidden");
      placeholder.classList.add("hidden");
    };
    reader.readAsDataURL(file);
  };

  fileInput.addEventListener("change", () => {
    errBox.classList.add("hidden");
    showPreview(fileInput.files[0]);
  });

  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer.files.length) {
      fileInput.files = e.dataTransfer.files;
      showPreview(fileInput.files[0]);
    }
  });

  document.getElementById("inspect-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    errBox.classList.add("hidden");
    const file = fileInput.files[0];
    if (!file) {
      errBox.textContent = "Please choose a flower or bud image first.";
      errBox.classList.remove("hidden");
      return;
    }

    const btn = document.getElementById("btn-submit-inspect");
    btn.disabled = true;
    btn.textContent = "Analysing...";

    try {
      const formData = new FormData();
      formData.append("image", file);
      const t = document.getElementById("inspect-temp").value;
      const h = document.getElementById("inspect-hum").value;
      if (t !== "") formData.append("temperature", t);
      if (h !== "") formData.append("humidity", h);

      const res = await apiJson("/api/inspect", { method: "POST", body: formData });
      const insp = res.inspection;
      const pct = (insp.confidence * 100).toFixed(1);

      const alertBanner = res.alert
        ? `<div class="error-box" style="margin:10px 0;"><strong>Alert Triggered (${escapeHtml(res.alert.alert_level)}):</strong> ${escapeHtml(res.alert.suggested_action)}</div>`
        : "";

      document.getElementById("inspect-result-box").innerHTML = `
        <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:8px;">
          ${predictionBadge(insp.prediction)}
          <strong>Confidence: ${pct}%</strong>
        </div>
        <div class="confidence-bar"><div class="confidence-fill" style="width:${pct}%"></div></div>
        ${alertBanner}
        <p><strong>Explanation:</strong> ${escapeHtml(insp.explanation)}</p>
        <p><strong>Suggested Recommendation:</strong> ${escapeHtml(insp.recommendation)}</p>
        <p class="muted">${escapeHtml(res.environment_context)}</p>
      `;
      await loadDashboard();
    } catch (err) {
      errBox.textContent = err.message;
      errBox.classList.remove("hidden");
    } finally {
      btn.disabled = false;
      btn.textContent = "Analyse Flower Image";
    }
  });
}

function setupEvents() {
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });
  document.querySelectorAll("[data-jump]").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.jump));
  });

  document.getElementById("btn-filter-history").addEventListener("click", loadHistory);
  document.getElementById("btn-reset-history").addEventListener("click", () => {
    document.getElementById("history-date").value = "";
    document.getElementById("history-prediction").value = "";
    loadHistory();
  });

  document.getElementById("env-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const msg = document.getElementById("env-form-msg");
    try {
      const res = await apiJson("/api/environment", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          temperature: Number(document.getElementById("env-temp-input").value),
          humidity: Number(document.getElementById("env-hum-input").value),
        }),
      });
      msg.textContent = res.context_note;
      await loadEnvironment();
    } catch (err) {
      msg.textContent = err.message;
    }
  });

  document.getElementById("btn-env-sample").addEventListener("click", async () => {
    const msg = document.getElementById("env-form-msg");
    const res = await apiJson("/api/environment/sample", { method: "POST" });
    msg.textContent = `Sample data generated (${res.record.temperature}°C, ${res.record.humidity}%). ${res.context_note}`;
    await loadEnvironment();
  });

  document.getElementById("alerts-status-filter").addEventListener("change", loadAlerts);
  document.getElementById("modal-close-btn").addEventListener("click", () => {
    document.getElementById("detail-modal").classList.add("hidden");
  });
  document.getElementById("detail-modal").addEventListener("click", (e) => {
    if (e.target.id === "detail-modal") {
      document.getElementById("detail-modal").classList.add("hidden");
    }
  });

  setupInspectionUpload();
}

document.addEventListener("DOMContentLoaded", () => {
  setupEvents();
  loadDashboard();
});
