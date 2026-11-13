/**
 * ATHENA_IDS — Intrusion Detection & Evaluation Dashboard
 * Vanilla JS, no frameworks, no imports.
 * All fetch calls handle network errors gracefully with UI error messages.
 */

/* --------------------------------------------------------------------------
   API Endpoints
   -------------------------------------------------------------------------- */
const API = {
  health:          '/health',
  sampleDatasets:  '/api/v1/sample-datasets',
  upload:          '/api/v1/benchmark/upload',
  execute:         '/api/v1/benchmark/execute',
  status:          (id) => `/api/v1/benchmark/status/${id}`,
  results:         (id) => `/api/v1/benchmark/results/${id}`,
};

/* --------------------------------------------------------------------------
   Application State
   -------------------------------------------------------------------------- */
const state = {
  fileId:      null,
  taskId:      null,
  pollTimer:   null,
  results:     null,
  alerts:      [],
  expandedRows: new Set(),
};

/* --------------------------------------------------------------------------
   DOM References (resolved once at init)
   -------------------------------------------------------------------------- */
const $ = (id) => document.getElementById(id);

/* --------------------------------------------------------------------------
   Entry Point
   -------------------------------------------------------------------------- */
document.addEventListener('DOMContentLoaded', () => {
  init();
});

async function init() {
  setupListeners();
  await checkHealth();
  preselectSample('mock-cicids-5k', 'CIC-IDS2017_sample_5k.csv');
}

/* --------------------------------------------------------------------------
   Health Check
   -------------------------------------------------------------------------- */
async function checkHealth() {
  try {
    const res = await fetch(API.health);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();

    if (data.status === 'healthy') {
      setStatus('idle');
    } else {
      setStatus('error');
    }

    const sys = data.system || {};
    if (sys.memory_rss_mb !== undefined) {
      $('footer-mem').textContent = `${Number(sys.memory_rss_mb).toFixed(1)} MB`;
    }
    if (sys.active_threads !== undefined) {
      $('footer-threads').textContent = sys.active_threads;
    }
  } catch (_) {
    setStatus('error');
    showError('Backend unreachable — is the FastAPI server running?');
  }
}

/* --------------------------------------------------------------------------
   Event Listeners
   -------------------------------------------------------------------------- */
function setupListeners() {
  // Preset buttons
  $('btn-preset-cicids').addEventListener('click', () => {
    preselectSample('mock-cicids-5k', 'CIC-IDS2017_sample_5k.csv');
    setActivePreset('btn-preset-cicids');
  });
  $('btn-preset-unsw').addEventListener('click', () => {
    preselectSample('unsw-nb15-5k', 'UNSW-NB15_sample_5k.csv');
    setActivePreset('btn-preset-unsw');
  });

  // Drop zone
  const dz = $('dropzone');
  const fi = $('file-input');

  dz.addEventListener('click', () => fi.click());
  dz.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fi.click(); }
  });
  dz.addEventListener('dragenter', (e) => { e.preventDefault(); dz.classList.add('dragover'); });
  dz.addEventListener('dragover',  (e) => { e.preventDefault(); dz.classList.add('dragover'); });
  dz.addEventListener('dragleave', (e) => { e.preventDefault(); dz.classList.remove('dragover'); });
  dz.addEventListener('drop', (e) => {
    e.preventDefault();
    dz.classList.remove('dragover');
    const file = e.dataTransfer.files[0];
    if (file) handleUpload(file);
  });
  fi.addEventListener('change', (e) => {
    if (e.target.files[0]) handleUpload(e.target.files[0]);
  });

  // Run button
  $('btn-run').addEventListener('click', runEvaluation);

  // Filters
  $('filter-search').addEventListener('input', filterAlerts);
  $('filter-severity').addEventListener('change', filterAlerts);
}

/* --------------------------------------------------------------------------
   Preset Sample Selection
   -------------------------------------------------------------------------- */
function preselectSample(key, name) {
  state.fileId = key;
  setActivePreset(key === 'mock-cicids-5k' ? 'btn-preset-cicids' : 'btn-preset-unsw');

  $('dz-filename').textContent = name;
  $('dz-rowcount').textContent = '5,000 flows (local sample)';
  $('dropzone-file-info').hidden = false;
  $('dropzone').classList.add('has-file');

  // Populate label select with known default
  const sel = $('select-label-col');
  sel.innerHTML = '<option value="Label" selected>Label (Auto-Detected)</option>';

  hideError();
}

function setActivePreset(btnId) {
  ['btn-preset-cicids', 'btn-preset-unsw'].forEach((id) => {
    $( id).classList.remove('active');
  });
  $(btnId).classList.add('active');
}

/* --------------------------------------------------------------------------
   File Upload
   -------------------------------------------------------------------------- */
async function handleUpload(file) {
  hideError();

  $('dz-filename').textContent = `Uploading ${file.name}…`;
  $('dz-rowcount').textContent = `${(file.size / 1024).toFixed(1)} KB`;
  $('dropzone-file-info').hidden = false;

  // Clear preset active state since user is uploading a custom file
  ['btn-preset-cicids', 'btn-preset-unsw'].forEach((id) => $(id).classList.remove('active'));

  const form = new FormData();
  form.append('file', file);

  try {
    const res = await fetch(API.upload, { method: 'POST', body: form });
    if (!res.ok) {
      const msg = await safeText(res);
      throw new Error(`Upload failed (${res.status}): ${msg}`);
    }
    const data = await res.json();

    state.fileId = data.file_id;

    $('dz-filename').textContent = data.filename;
    $('dz-rowcount').textContent = `${Number(data.row_count).toLocaleString()} rows — ${(data.size_bytes / 1024).toFixed(1)} KB`;
    $('dropzone').classList.add('has-file');

    // Populate label column select
    const sel = $('select-label-col');
    sel.innerHTML = '<option value="">Auto-Detect</option>';
    (data.columns || []).forEach((col) => {
      const opt = document.createElement('option');
      opt.value = col;
      opt.textContent = col;
      if (col === data.detected_label_column) opt.selected = true;
      sel.appendChild(opt);
    });
  } catch (err) {
    showError(err.message);
    state.fileId = null;
  }
}

/* --------------------------------------------------------------------------
   Run Evaluation
   -------------------------------------------------------------------------- */
async function runEvaluation() {
  hideError();

  if (!state.fileId) {
    showError('Select a dataset or upload a CSV file before running.');
    return;
  }

  const payload = {
    file_id:               state.fileId,
    label_column:          $('select-label-col').value || null,
    tau_signature:         parseFloat($('input-tau-sig').value),
    tau_anomaly:           parseFloat($('input-tau-anom').value),
    window_seconds:        parseInt($('input-window').value, 10),
    enable_llm_explanations: $('check-llm').checked,
    max_rows:              parseInt($('input-max-rows').value, 10),
  };

  $('btn-run').disabled = true;
  $('btn-run').textContent = 'Running…';
  setStatus('processing');
  showProgress();
  resetProgressStages();

  try {
    const res = await fetch(API.execute, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const msg = await safeText(res);
      throw new Error(`Execution failed (${res.status}): ${msg}`);
    }
    const data = await res.json();
    state.taskId = data.task_id;

    if (state.pollTimer) clearInterval(state.pollTimer);
    state.pollTimer = setInterval(poll, 800);
  } catch (err) {
    showError(err.message);
    resetRunButton();
    setStatus('error');
  }
}

/* --------------------------------------------------------------------------
   Status Polling
   -------------------------------------------------------------------------- */
async function poll() {
  if (!state.taskId) return;

  try {
    const res = await fetch(API.status(state.taskId));
    if (!res.ok) throw new Error(`Status poll ${res.status}`);
    const task = await res.json();

    // Update progress bar
    const pct = Math.max(0, Math.min(100, task.progress || 0));
    $('progress-fill').style.width = `${pct}%`;
    $('progress-message').textContent = task.message || '';

    // Update stage labels
    updateProgressStages(task.current_agent || '');

    if (task.status === 'completed') {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
      $('progress-fill').style.width = '100%';
      markAllStagesDone();
      await fetchResults(state.taskId);
    } else if (task.status === 'failed') {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
      resetRunButton();
      setStatus('error');
      showError(`Pipeline failed: ${task.error || 'Unknown error'}`);
    }
  } catch (err) {
    console.warn('Status poll error:', err.message);
  }
}

/* --------------------------------------------------------------------------
   Fetch & Render Results
   -------------------------------------------------------------------------- */
async function fetchResults(taskId) {
  try {
    const res = await fetch(API.results(taskId));
    if (!res.ok) throw new Error(`Results fetch ${res.status}`);
    const data = await res.json();

    state.results = data;
    state.alerts  = data.forensic_reports || [];
    state.expandedRows.clear();

    renderAll(data);
    showResults();
    setStatus('complete');
    resetRunButton();
    checkHealth(); // refresh footer stats
  } catch (err) {
    showError(`Could not load results: ${err.message}`);
    setStatus('error');
    resetRunButton();
  }
}

/* --------------------------------------------------------------------------
   Master Render
   -------------------------------------------------------------------------- */
function renderAll(data) {
  renderKPIs(data.global_metrics, data.alert_reduction);
  renderPerClassTable(data.per_class_metrics || []);
  renderConfusionMatrix(data.confusion_matrix);
  renderAlertPreviews(data.forensic_reports || []);
  renderAlertsTable(data.forensic_reports || []);
}

/* --------------------------------------------------------------------------
   KPI Cards
   -------------------------------------------------------------------------- */
function renderKPIs(gm, ar) {
  // Accuracy — higher is better → green
  const accuracy = (gm.accuracy * 100).toFixed(2) + '%';
  setKPI('accuracy', accuracy, gm.accuracy >= 0.9 ? 'good' : gm.accuracy >= 0.7 ? 'warn' : 'bad');

  // Recall — higher is better → green
  const recall = (gm.macro_recall * 100).toFixed(2) + '%';
  setKPI('recall', recall, gm.macro_recall >= 0.8 ? 'good' : gm.macro_recall >= 0.6 ? 'warn' : 'bad');

  // False Alarm Rate — lower is better
  const far = gm.false_alarm_rate.toFixed(2) + '%';
  setKPI('far', far, gm.false_alarm_rate <= 3 ? 'good' : gm.false_alarm_rate <= 8 ? 'warn' : 'bad');

  // Compression — higher is better → blue/neutral emphasis
  const comp = ar.compression_ratio_pct.toFixed(1) + '%';
  setKPI('compression', comp, ar.compression_ratio_pct >= 80 ? 'neutral' : 'warn');
}

function setKPI(key, value, colorClass) {
  const el = $(`kpi-val-${key}`);
  if (!el) return;
  el.textContent = value;
  el.className = `kpi-value ${colorClass}`;
}

/* --------------------------------------------------------------------------
   Per-Class Table
   -------------------------------------------------------------------------- */
function renderPerClassTable(perClass) {
  const tbody = $('per-class-tbody');
  tbody.innerHTML = '';

  if (!perClass.length) {
    tbody.innerHTML = `<tr><td colspan="5" style="text-align:center;padding:16px;color:var(--text-secondary)">No per-class data available</td></tr>`;
    return;
  }

  perClass.forEach((row) => {
    const tr = document.createElement('tr');

    const isBenign = row.class.toUpperCase() === 'BENIGN';
    if (isBenign) {
      tr.className = 'row-benign';
    } else if (row.f1 < 0.4) {
      tr.className = 'row-bad';
    } else if (row.f1 < 0.7) {
      tr.className = 'row-warn';
    }

    tr.innerHTML = `
      <td style="font-weight:500">${escHtml(row.class)}</td>
      <td style="font-family:var(--font-mono);color:var(--blue)">${pct(row.precision)}</td>
      <td style="font-family:var(--font-mono);color:var(--green)">${pct(row.recall)}</td>
      <td style="font-family:var(--font-mono)">${row.f1.toFixed(4)}</td>
      <td style="font-family:var(--font-mono);color:var(--text-secondary)">${Number(row.support).toLocaleString()}</td>
    `;
    tbody.appendChild(tr);
  });
}

/* --------------------------------------------------------------------------
   Confusion Matrix — pure HTML/CSS grid
   -------------------------------------------------------------------------- */
function renderConfusionMatrix(cm) {
  const wrap = $('cm-grid-wrap');
  wrap.innerHTML = '';

  if (!cm || !cm.labels || !cm.matrix) {
    wrap.innerHTML = `<p style="color:var(--text-secondary);font-size:11px;padding:12px">No confusion matrix data</p>`;
    return;
  }

  const labels = cm.labels;
  const matrix = cm.matrix;
  const n      = labels.length;

  $('cm-dim-badge').textContent = `${n} × ${n}`;

  // Row sums for normalisation
  const rowSums = matrix.map((row) => row.reduce((a, b) => a + b, 0));

  // Build CSS Grid: first column = row labels, rest = data cols
  // Grid rows: header row + n data rows
  const cols = n + 1; // row-label col + n class cols

  const grid = document.createElement('div');
  grid.className = 'cm-grid';
  grid.style.gridTemplateColumns = `80px repeat(${n}, 68px)`;

  // Top-left empty corner
  const corner = document.createElement('div');
  corner.className = 'cm-header-cell';
  corner.style.textAlign = 'right';
  corner.style.paddingRight = '6px';
  corner.title = 'Ground Truth → / Predicted ↓';
  corner.textContent = 'GT \\ Pred';
  grid.appendChild(corner);

  // Column headers (Predicted)
  labels.forEach((lbl) => {
    const cell = document.createElement('div');
    cell.className = 'cm-header-cell';
    cell.textContent = truncLabel(lbl);
    cell.title = lbl;
    grid.appendChild(cell);
  });

  // Data rows
  matrix.forEach((row, ri) => {
    // Row label (Ground Truth)
    const rowLabel = document.createElement('div');
    rowLabel.className = 'cm-row-label';
    rowLabel.textContent = truncLabel(labels[ri]);
    rowLabel.title = labels[ri];
    grid.appendChild(rowLabel);

    const rowSum = rowSums[ri] || 1;

    row.forEach((val, ci) => {
      const norm = val / rowSum; // 0..1 within row
      const isDiag = (ri === ci);

      const cell = document.createElement('div');
      cell.className = 'cm-cell';

      // Colour: diagonal = blue tint, off-diagonal = red tint
      let bgColor;
      if (isDiag) {
        // Blue: rgba(59,130,246, opacity proportional to norm)
        const opacity = 0.12 + norm * 0.72; // range 0.12 → 0.84
        bgColor = `rgba(59,130,246,${opacity.toFixed(3)})`;
      } else {
        // Red: only coloured if there is actually a value
        const opacity = norm > 0 ? 0.08 + norm * 0.6 : 0;
        bgColor = `rgba(239,68,68,${opacity.toFixed(3)})`;
      }
      cell.style.backgroundColor = bgColor;

      const countEl = document.createElement('span');
      countEl.className = 'cm-cell-count';
      countEl.textContent = Number(val).toLocaleString();

      const pctEl = document.createElement('span');
      pctEl.className = 'cm-cell-pct';
      pctEl.textContent = `${(norm * 100).toFixed(0)}%`;

      cell.appendChild(countEl);
      cell.appendChild(pctEl);
      cell.title = `GT: ${labels[ri]} | Pred: ${labels[ci]} | Count: ${val} | Row%: ${(norm*100).toFixed(1)}%`;
      grid.appendChild(cell);
    });
  });

  wrap.appendChild(grid);
}

/* --------------------------------------------------------------------------
   Alert Preview Cards (top 2)
   -------------------------------------------------------------------------- */
function renderAlertPreviews(reports) {
  const container = $('alert-previews');
  container.innerHTML = '';

  const top = reports.slice(0, 2);

  if (!top.length) {
    container.innerHTML = `<p style="color:var(--text-secondary);font-size:11px">No forensic alerts generated.</p>`;
    return;
  }

  const list = document.createElement('div');
  list.className = 'alert-previews-list';

  top.forEach((alert) => {
    const card = document.createElement('div');
    card.className = 'alert-preview-card';

    const firstSentence = (alert.explanation || '').split(/[.!?]/)[0].trim();
    const mitreId   = alert.mitre_attack?.technique_id || '—';
    const mitreName = alert.mitre_attack?.technique_name || '—';
    const srcDest   = `${alert.source?.ip || '?'}:${alert.source?.port || '?'} → ${alert.destination?.ip || '?'}:${alert.destination?.port || '?'}`;

    card.innerHTML = `
      <div class="apc-header">
        <span class="badge badge-${escHtml(alert.severity)}">${escHtml(alert.severity)}</span>
        <span class="apc-attack">${escHtml(alert.attack_type || '—')}</span>
        <span class="apc-confidence">${pct(alert.confidence_score)}</span>
      </div>
      <div class="apc-flow">${escHtml(srcDest)}</div>
      <div class="apc-mitre">MITRE: <strong>${escHtml(mitreId)}</strong> — ${escHtml(mitreName)}</div>
      ${firstSentence ? `<div class="apc-explanation">${escHtml(firstSentence)}.</div>` : ''}
    `;
    list.appendChild(card);
  });

  container.appendChild(list);
}

/* --------------------------------------------------------------------------
   Alerts Table with Accordion
   -------------------------------------------------------------------------- */
function renderAlertsTable(reports) {
  state.alerts = reports;
  filterAlerts();
}

function filterAlerts() {
  const query    = ($('filter-search').value || '').toLowerCase().trim();
  const severity = $('filter-severity').value;

  const filtered = state.alerts.filter((a) => {
    const sevMatch = severity === 'ALL' || a.severity === severity;
    if (!sevMatch) return false;
    if (!query) return true;
    const haystack = [
      a.alert_id, a.attack_type, a.severity,
      a.source?.ip, a.destination?.ip,
      a.mitre_attack?.technique_id, a.mitre_attack?.technique_name,
    ].filter(Boolean).join(' ').toLowerCase();
    return haystack.includes(query);
  });

  buildAlertsRows(filtered);
}

function buildAlertsRows(alerts) {
  const tbody = $('alerts-tbody');
  tbody.innerHTML = '';

  if (!alerts.length) {
    tbody.innerHTML = `<tr><td colspan="7" style="text-align:center;padding:20px;color:var(--text-secondary);font-family:var(--font-mono);font-size:11px">No alerts match the current filter</td></tr>`;
    return;
  }

  alerts.forEach((alert) => {
    const alertId  = alert.alert_id;
    const isOpen   = state.expandedRows.has(alertId);

    // Main row
    const tr = document.createElement('tr');
    tr.className = 'clickable';
    tr.dataset.alertId = alertId;

    const srcDest = `${alert.source?.ip || '?'}:${alert.source?.port || '?'} → ${alert.destination?.ip || '?'}:${alert.destination?.port || '?'}`;
    const mitreId = alert.mitre_attack?.technique_id || '—';
    const rec     = (alert.recommended_response || '').split(/[.!?]/)[0].trim();

    tr.innerHTML = `
      <td style="font-family:var(--font-mono);font-size:11px;color:var(--blue)">${escHtml(alertId)}</td>
      <td><span class="badge badge-${escHtml(alert.severity)}">${escHtml(alert.severity)}</span></td>
      <td style="font-weight:500">${escHtml(alert.attack_type || '—')}</td>
      <td style="font-family:var(--font-mono)">${pct(alert.confidence_score)}</td>
      <td style="font-family:var(--font-mono);font-size:11px;color:var(--text-secondary)">${escHtml(srcDest)}</td>
      <td><span style="font-family:var(--font-mono);font-size:10px;background:var(--bg);border:1px solid var(--border);border-radius:var(--radius);padding:1px 5px">${escHtml(mitreId)}</span></td>
      <td style="font-size:11px;color:var(--text-secondary);max-width:180px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis">${escHtml(rec)}${rec ? '.' : '—'}
        <i class="expand-chevron${isOpen ? ' open' : ''}">▾</i>
      </td>
    `;

    tr.addEventListener('click', () => toggleAlertRow(alertId));

    tbody.appendChild(tr);

    // Detail row
    const detailTr = document.createElement('tr');
    detailTr.className = `detail-row${isOpen ? ' expanded' : ''}`;
    detailTr.dataset.detailFor = alertId;

    const td = document.createElement('td');
    td.colSpan = 7;
    td.className = 'detail-cell';
    td.innerHTML = buildDetailHTML(alert);
    detailTr.appendChild(td);

    tbody.appendChild(detailTr);
  });
}

function toggleAlertRow(alertId) {
  if (state.expandedRows.has(alertId)) {
    state.expandedRows.delete(alertId);
  } else {
    state.expandedRows.add(alertId);
  }

  // Re-render to reflect new state (preserves filter)
  filterAlerts();
}

function buildDetailHTML(alert) {
  const rc  = alert.root_cause_forensic_evidence || {};
  const af  = rc.agent_findings || {};
  const features = rc.top_divergent_features || [];
  const chain    = alert.reasoning_chain || [];
  const mitre    = alert.mitre_attack || {};

  const a1 = af.agent1_signature || {};
  const a2 = af.agent2_anomaly   || {};
  const a3 = af.agent3_behavioral || {};

  const featuresHTML = features.length
    ? features.map((f) =>
        `<li><span style="color:var(--text-primary);font-weight:600">${escHtml(f.feature)}</span>: 
         <span style="color:var(--blue)">${escHtml(String(f.raw_value))}</span> 
         <span style="color:var(--text-secondary)">(${escHtml(f.direction || 'elevated')}, z=${Number(f.z_score || 0).toFixed(2)})</span></li>`
      ).join('')
    : '<li style="color:var(--text-secondary)">No divergent features recorded</li>';

  const chainHTML = chain.length
    ? chain.map((step, i) =>
        `<li style="counter-increment:step">${i+1}. ${escHtml(step)}</li>`
      ).join('')
    : '<li style="color:var(--text-secondary)">1. Multi-agent consensus verified</li>';

  return `
    <div class="detail-inner">
      <div>
        <div class="detail-section-title">Agent Findings</div>
        <div class="agent-findings-grid">
          <div class="agent-finding-item">
            <strong>A1 Signature</strong>
            ${escHtml(a1.label || '—')} / ${pct(a1.confidence || 0)} conf
          </div>
          <div class="agent-finding-item">
            <strong>A2 Anomaly</strong>
            Score ${Number(a2.score || 0).toFixed(3)} [${escHtml(a2.verdict || 'N/A')}]
          </div>
          <div class="agent-finding-item">
            <strong>A3 Behavioral</strong>
            Drift ${Number(a3.drift_score || 0).toFixed(3)} — Temporal: ${a3.temporal_anomaly_flag ? 'FLAG' : 'Normal'}
          </div>
          <div class="agent-finding-item">
            <strong>Consensus</strong>
            ${pct(af.consensus_score || 0)}
          </div>
        </div>

        <div class="detail-section-title" style="margin-top:12px">Top Divergent Features</div>
        <ul class="detail-list">${featuresHTML}</ul>
      </div>

      <div>
        <div class="detail-section-title">MITRE ATT&amp;CK</div>
        <div class="detail-text" style="margin-bottom:8px">
          <span style="font-family:var(--font-mono);color:var(--blue)">${escHtml(mitre.technique_id || '—')}</span>
          — ${escHtml(mitre.technique_name || '—')}<br>
          <span style="color:var(--text-secondary)">Tactic: ${escHtml(mitre.tactic || '—')} &bull; Confidence: ${pct(mitre.technique_confidence || 0)}</span>
        </div>

        <div class="detail-section-title">Full Explanation</div>
        <div class="detail-text" style="margin-bottom:8px">${escHtml(alert.explanation || '—')}</div>

        <div class="detail-section-title">Reasoning Chain</div>
        <ul class="detail-list">${chainHTML}</ul>

        <div class="detail-section-title" style="margin-top:10px">Recommended Response</div>
        <div class="detail-text">${escHtml(alert.recommended_response || '—')}</div>
      </div>
    </div>
  `;
}

/* --------------------------------------------------------------------------
   Progress UI helpers
   -------------------------------------------------------------------------- */
const STAGES_MAP = {
  'pre':        'pre-processing',
  'preprocessing': 'pre-processing',
  'pre-processing': 'pre-processing',
  'agent_1':    'agent_1',
  'a1':         'agent_1',
  'agent_2':    'agent_2',
  'a2':         'agent_2',
  'agent_3':    'agent_3',
  'a3':         'agent_3',
  'agent_4':    'agent_4',
  'a4':         'agent_4',
  'agent_5':    'agent_5',
  'a5':         'agent_5',
  'complete':   'complete',
  'completed':  'complete',
};

const STAGE_ORDER = ['pre-processing', 'agent_1', 'agent_2', 'agent_3', 'agent_4', 'agent_5', 'complete'];

function resolveStage(agentStr) {
  if (!agentStr) return null;
  const lower = agentStr.toLowerCase();
  for (const [key, val] of Object.entries(STAGES_MAP)) {
    if (lower.includes(key)) return val;
  }
  return null;
}

function resetProgressStages() {
  document.querySelectorAll('.stage-label').forEach((el) => {
    el.classList.remove('active', 'done');
  });
}

function updateProgressStages(agentStr) {
  const current = resolveStage(agentStr);
  if (!current) return;

  const currentIdx = STAGE_ORDER.indexOf(current);

  document.querySelectorAll('.stage-label').forEach((el) => {
    const stage = el.dataset.stage;
    const idx   = STAGE_ORDER.indexOf(stage);
    el.classList.remove('active', 'done');
    if (idx < currentIdx) {
      el.classList.add('done');
    } else if (idx === currentIdx) {
      el.classList.add('active');
    }
  });
}

function markAllStagesDone() {
  document.querySelectorAll('.stage-label').forEach((el) => {
    el.classList.remove('active');
    el.classList.add('done');
  });
}

function showProgress() {
  $('progress-area').hidden = false;
  $('progress-fill').style.width = '0%';
  $('progress-message').textContent = 'Initializing pipeline…';
}

/* --------------------------------------------------------------------------
   Status dot
   -------------------------------------------------------------------------- */
function setStatus(s) {
  const dot  = $('status-dot');
  const text = $('status-text');
  if (dot) dot.className = `status-dot ${s}`;
  if (text) {
    const labels = {
      idle:       'IDLE',
      processing: 'PROCESSING',
      complete:   'COMPLETE',
      error:      'ERROR',
    };
    text.textContent = labels[s] || s.toUpperCase();
  }
}

/* --------------------------------------------------------------------------
   Show results area
   -------------------------------------------------------------------------- */
function showResults() {
  $('results-area').hidden = false;
}

/* --------------------------------------------------------------------------
   Error UI
   -------------------------------------------------------------------------- */
function showError(msg) {
  const el = $('error-msg');
  el.textContent = msg;
  el.hidden = false;
}

function hideError() {
  const el = $('error-msg');
  el.hidden = true;
  el.textContent = '';
}

/* --------------------------------------------------------------------------
   Run button reset
   -------------------------------------------------------------------------- */
function resetRunButton() {
  const btn = $('btn-run');
  btn.disabled = false;
  btn.textContent = 'Run Evaluation';
}

/* --------------------------------------------------------------------------
   Utilities
   -------------------------------------------------------------------------- */
function pct(val) {
  return `${(Number(val) * 100).toFixed(2)}%`;
}

function escHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function truncLabel(lbl, max = 9) {
  return lbl.length > max ? lbl.slice(0, max - 1) + '…' : lbl;
}

async function safeText(res) {
  try { return await res.text(); } catch (_) { return res.statusText; }
}
