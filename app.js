const $ = (id) => document.getElementById(id);
const API_BASE = window.FADZAR_API_BASE || "";
let statusLoaded = false;

function showError(message) { $("error-box").textContent = message; $("error-box").classList.remove("hidden"); }
function clearError() { $("error-box").textContent = ""; $("error-box").classList.add("hidden"); }
async function api(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || data.details || `Request failed (${response.status})`);
  return data;
}
function pct(value) { const n = Number(value); return `${Number.isFinite(n) ? n.toFixed(1) : "0.0"}%`; }
function esc(value) { return String(value ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c])); }
function asNum(id) {
  const element = $(id);

  // Optional inputs may not exist in every version of the form.
  if (!element) return 0;

  const value = Number(element.value);
  return Number.isFinite(value) ? value : 0;
}

//function asNum(id) { const value = Number($(id).value); return Number.isFinite(value) ? value : 0; }
function fixturePayload() {
  const payload = {
    home: $("home").value.trim(), away: $("away").value.trim(),
    league: $("league").value || undefined
  };
  ["home_attack_absences","away_attack_absences","home_defence_absences","away_defence_absences",
   "home_key_players_resting","away_key_players_resting","home_attack_suspensions","away_attack_suspensions",
   "home_defence_suspensions","away_defence_suspensions","home_rest_days","away_rest_days","home_matches_7d","away_matches_7d",
   "home_red_cards","away_red_cards","home_players_on_yellow","away_players_on_yellow","match_minute"
  ].forEach(k => payload[k] = asNum(k));

  ["home_rotation_expected", "away_rotation_expected"].forEach(k => {
  const element = $(k);
  payload[k] = element ? element.checked : false;
});
  //["home_rotation_expected","away_rotation_expected"].forEach(k => payload[k] = $(k).checked);
  return payload;
}
function outcomeLabel(key) { return ({ "1":"Home win", "X":"Draw", "2":"Away win" })[key] || key || "Unknown"; }

async function loadHealth() {
  const dot = $("api-dot"), label = $("api-status");
  try {
    const health = await api("/api/health");
    dot.className = "status-dot ok";
    label.textContent = `Engine online · ${health.sklearn_available ? "ML enabled" : "statistical mode"}`;
    document.title = "Fadzar Analyzer | Football Intelligence";
  } catch (error) {
    dot.className = "status-dot bad";
    label.textContent = "Engine unavailable";
  }
}
async function loadLeagues() {
  const data = await api("/api/leagues");
  const select = $("league");
  const current = select.value;
  select.innerHTML = '<option value="">All supported leagues</option>' + (data.leagues || []).map(l => `<option value="${esc(l)}">${esc(l)}</option>`).join("");
  if (current) select.value = current;
}
function contextRows(ctx) {
  const entries = [
    ["Home rest days", ctx.home_rest_days],["Away rest days",ctx.away_rest_days],
    ["Home matches in 7 days",ctx.home_matches_7d],["Away matches in 7 days",ctx.away_matches_7d],
    ["Home rotation expected",ctx.home_rotation_expected ? "Yes" : "No"],
    ["Away rotation expected",ctx.away_rotation_expected ? "Yes" : "No"],
    ["Home attack factor",ctx.home_attack_factor],["Away attack factor",ctx.away_attack_factor]
  ];
  return entries.map(([label,val]) => `<div class="context-row"><span>${esc(label)}</span><strong>${esc(val)}</strong></div>`).join("");
}
function renderResult(result) {
  $("results").classList.remove("hidden");
  $("result-outcome").textContent = outcomeLabel(result.most_likely);
  $("result-match").textContent = `${result.matched_home || result.home} vs ${result.matched_away || result.away} · ${result.league || "Historical dataset"}`;
  const eg = result.expected_goals || {};
  $("expected-score").innerHTML = `${Number(eg.home || 0).toFixed(2)} <i>–</i> ${Number(eg.away || 0).toFixed(2)}`;
  $("report-subtitle").textContent = `${result.team_samples?.home_matches || 0} home-team and ${result.team_samples?.away_matches || 0} away-team historical matches used in form calculations.`;
  const p = result.probabilities || {};
  $("probabilities").innerHTML = [
    ["home","Home win",p["1"]],["draw","Draw",p.X],["away","Away win",p["2"]]
  ].map(([cls,label,value]) => `<div class="prob-card ${cls}"><div class="label">${label}</div><div class="value">${pct(value)}</div><div class="prob-track"><span style="width:${Math.max(0,Math.min(100,Number(value)||0))}%"></span></div></div>`).join("");
  const models = result.model_predictions || {};
  $("model-list").innerHTML = Object.entries(models).map(([name,probs]) => {
    const v = probs?.[result.most_likely] ?? 0;
    return `<div class="model-row"><span class="model-name">${esc(name)}</span><div class="model-track"><span style="width:${Math.max(0,Math.min(100,Number(v)||0))}%"></span></div><span class="model-value">${pct(v)}</span></div>`;
  }).join("") || '<p class="muted">No model breakdown returned.</p>';
  const scores = result.top_scores || [];
  $("score-list").innerHTML = scores.map(s => {
    const score = s.score || `${s.home_goals ?? "?"}–${s.away_goals ?? "?"}`;
    const prob = s.probability ?? s.prob ?? s.pct ?? "";
    const displayProb = typeof prob === "number" && prob <= 1 ? pct(prob * 100) : (typeof prob === "number" ? pct(prob) : esc(prob));
    return `<div class="score-row"><span class="score-code">${esc(score)}</span><span class="score-meta">Exact score probability</span><span class="score-pct">${displayProb || "—"}</span></div>`;
  }).join("") || '<p class="muted">No scoreline data returned.</p>';
  const mc = result.monte_carlo || {};
  const mcProbs = mc.probabilities || {};
  $("monte-carlo-summary").textContent = mc.simulations
    ? `${Number(mc.simulations).toLocaleString()} simulations · ${mc.method || "Poisson score simulation"}`
    : "Monte Carlo results unavailable.";
  const mcOutcomeRows = [
    ["Home win", mcProbs["1"]], ["Draw", mcProbs.X], ["Away win", mcProbs["2"]]
  ].map(([label, value]) => `<div class="score-row"><span class="score-code">${label}</span><span class="score-meta">Simulated outcome frequency</span><span class="score-pct">${value == null ? "—" : pct(Number(value) * 100)}</span></div>`);
  const mcScoreRows = (mc.top_scores || []).map(s => `<div class="score-row"><span class="score-code">${esc(s.score || `${s.home_goals}–${s.away_goals}`)}</span><span class="score-meta">${Number(s.simulations || 0).toLocaleString()} simulated scores</span><span class="score-pct">${pct(Number(s.probability || 0) * 100)}</span></div>`);
  $("monte-carlo-list").innerHTML = mcOutcomeRows.concat(mcScoreRows).join("");
  const forms = result.team_form || {};
  $("form-list").innerHTML = [["Home",forms.home],["Away",forms.away]].map(([side,f]) => `<div class="form-row"><span class="form-team">${side}</span><span class="form-stat">${esc(f?.matches ?? 0)} matches</span><span class="form-stat">${esc(Number(f?.points_per_game || 0).toFixed(2))} pts/game</span><span class="form-stat">${esc(Number(f?.goals_for || 0).toFixed(2))} GF avg</span></div>`).join("");
  $("context-summary").innerHTML = contextRows(result.match_context || {});
}
function renderLineupTeam(team) {
  const players = team?.players || [];
  const sidelined = team?.sidelined || [];
  const playerRows = players.length
    ? players.map((p, i) => `<li><span class="lineup-shirt">${p.shirt_number == null ? "" : esc(p.shirt_number)}</span><span><strong>${esc(p.name)}</strong><small>${esc(p.position)}</small></span></li>`).join("")
    : '<li class="lineup-empty">No player line-up published yet.</li>';
  const sidelinedRows = sidelined.length
    ? `<div class="sidelined-heading">Reported unavailable (${sidelined.length})</div><ul class="sidelined-list">${sidelined.map(p => `<li><strong>${esc(p.name)}</strong><small>${esc(p.position)} · ${esc(p.reason)}</small></li>`).join("")}</ul>`
    : '<p class="lineup-muted">No sidelined-player list returned by the provider.</p>';
  return `<section class="lineup-team"><h4>${esc(team?.name || "Team")}</h4><div class="lineup-count">${players.length} players returned</div><ul class="lineup-player-list">${playerRows}</ul>${sidelinedRows}</section>`;
}
async function loadLineups() {
  clearError();
  const home = $("home").value.trim(), away = $("away").value.trim();
  if (!home || !away) {
    $("lineup-status").textContent = "Enter both home and away team names first.";
    return;
  }
  const button = $("load-lineups");
  button.disabled = true;
  button.textContent = "Loading…";
  $("lineup-status").textContent = "Checking the provider for expected or confirmed line-ups…";
  $("lineup-results").innerHTML = "";
  try {
    const query = new URLSearchParams({home, away});
    const data = await api(`/api/lineups?${query.toString()}`);
    const status = data.status === "confirmed" ? "CONFIRMED LINE-UP" : data.status === "predicted" ? "PREDICTED LINE-UP" : "NOT PUBLISHED";
    $("lineup-status").innerHTML = `<strong>${esc(status)}</strong> · ${esc(data.fixture || `${home} vs ${away}`)} ${data.date ? `· ${esc(data.date)}` : ""}<p>${esc(data.message || "")}</p><small>Source: ${esc(data.source || "provider")}. Predicted XIs are not official team sheets.</small>`;
    $("lineup-results").innerHTML = `<div class="lineup-team-grid">${renderLineupTeam(data.home)}${renderLineupTeam(data.away)}</div>`;
    // Populate availability counts only from explicitly reported sidelined players.
    ["home", "away"].forEach(side => {
      const team = data[side] || {};
      const unavailable = team.sidelined || [];
      if (!unavailable.length) return;
      const classify = p => `${p.position || ""} ${p.name || ""}`.toLowerCase();
      const attack = unavailable.filter(p => /forward|attacker|striker|winger/.test(classify(p))).length;
      const defence = unavailable.filter(p => /defender|goalkeeper|centre-back|center-back|full-back|fullback/.test(classify(p))).length;
      const attackInput = $(`${side}_attack_absences`), defenceInput = $(`${side}_defence_absences`);
      if (attackInput && attack > 0 && Number(attackInput.value) === 0) attackInput.value = String(Math.min(5, attack));
      if (defenceInput && defence > 0 && Number(defenceInput.value) === 0) defenceInput.value = String(Math.min(5, defence));
    });
  } catch (error) {
    $("lineup-status").textContent = error.message || "Line-up lookup failed.";
  } finally {
    button.disabled = false;
    button.textContent = "Load line-ups";
  }
}

async function analyse(event) {
  event.preventDefault(); clearError(); $("results").classList.add("hidden"); $("loading").classList.remove("hidden"); $("analyse-btn").disabled = true;
  try {
    const data = await api("/api/analyse", { method:"POST", body:JSON.stringify(fixturePayload()) });
    const result = data.results?.[0];
    if (!result) throw new Error("The engine returned no prediction.");
    if (result.error) throw new Error(result.error);
    renderResult(result);
    $("results").scrollIntoView({behavior:"smooth",block:"start"});
  } catch (error) { showError(`${error.message}. Confirm the backend is running and the team names match the historical dataset.`); }
  finally { $("loading").classList.add("hidden"); $("analyse-btn").disabled = false; }
}
function switchView(name) {
  document.querySelectorAll(".nav-item").forEach(b => b.classList.toggle("active",b.dataset.view===name));
  document.querySelectorAll(".view").forEach(v => v.classList.toggle("active",v.id===`view-${name}`));
  const titles = {predict:"Match prediction",jackpot:"Jackpot analysis",data:"Data & model status",backtest:"Model backtesting"};
  $("page-title").textContent = titles[name] || "Fadzar Analyzer";
}
async function loadDataStatus() {
  $("data-cards").innerHTML = '<p class="muted">Loading historical data status… first request may take a while.</p>';
  try {
    const d = await api("/api/data-status");
    $("data-cards").innerHTML = [
      ["Historical matches",Number(d.matches_loaded||0).toLocaleString(),"Loaded from source/cache"],
      ["Competitions",Number(d.league_count||0),"Competitions with data"],
      ["True xG records",Number(d.true_xg_matches||0).toLocaleString(),"Only genuine xG fields"]
    ].map(([label,val,note]) => `<div class="status-card"><span>${label}</span><strong>${val}</strong><small>${note}</small></div>`).join("");
    $("league-list").innerHTML = (d.leagues_loaded||[]).map(l=>`<span class="league-chip">${esc(l)}</span>`).join("") || '<p class="muted">No leagues loaded.</p>';
    statusLoaded = true;
  } catch (error) { $("data-cards").innerHTML = `<div class="error-box">${esc(error.message)}</div>`; }
}
async function runBacktest() {
  $("backtest-content").innerHTML = '<div class="loading"><div class="spinner"></div><div><strong>Running chronological backtest…</strong><span>Historical data loading and evaluation may take a few minutes.</span></div></div>';
  $("run-backtest").disabled = true;
  try {
    const report = await api("/api/backtest?test_fraction=0.20&limit=5000");
    const baseline = report.training_base_rate_baseline || {};
    const models = report.models || {};
    const fmt = (value, digits=3) => value == null || value === "" || !Number.isFinite(Number(value)) ? "—" : Number(value).toFixed(digits);
    const rows = Object.entries(models).map(([name,m]) => {
      const err = m.error ? `<span title="${esc(m.error)}">Unavailable</span>` : "";
      const correct = Number.isFinite(Number(m.correct)) && Number.isFinite(Number(m.samples))
        ? `${Number(m.correct).toLocaleString()} / ${Number(m.samples).toLocaleString()}` : "—";
      return `<tr><td>${esc(name)}${err}</td><td>${fmt(m.accuracy)}</td><td>${fmt(m.macro_f1)}</td><td>${fmt(m.mcc)}</td><td>${fmt(m.log_loss,4)}</td><td>${fmt(m.brier_score,4)}</td><td>${correct}</td></tr>`;
    }).join("");
    const period = report.train_end_date && report.test_start_date
      ? `Training through ${esc(report.train_end_date)} · test period ${esc(report.test_start_date)} to ${esc(report.test_end_date || "latest available")}`
      : "Chronological holdout period";
    $("backtest-content").innerHTML = `<div class="metrics-grid"><div class="metric"><span>Training examples</span><strong>${Number(report.train_examples||0).toLocaleString()}</strong></div><div class="metric"><span>Test examples</span><strong>${Number(report.test_examples||0).toLocaleString()}</strong></div><div class="metric"><span>Test fraction</span><strong>${Math.round((report.test_fraction||.2)*100)}%</strong></div></div><div class="panel-heading"><div><h3>Historical holdout results</h3><p>${period}. These are historical outcomes, not guarantees for future fixtures.</p></div></div><div style="overflow-x:auto"><table class="backtest-table"><thead><tr><th>Model</th><th>Accuracy</th><th>Macro F1</th><th>MCC</th><th>Log loss ↓</th><th>Brier ↓</th><th>Correct / tested</th></tr></thead><tbody>${rows || `<tr><td colspan="7">No model metrics returned.</td></tr>`}</tbody></table></div><p class="muted"> ${esc(report.note || "Use this report as a holdout evaluation, not a guarantee of future performance.")}</p>`;
  } catch (error) { $("backtest-content").innerHTML = `<div class="error-box">${esc(error.message)}</div><p class="muted">Check the backend connection and try again.</p>`; }
  finally { $("run-backtest").disabled = false; }
}

function parseJackpotFixtures() {
  const raw = $("jackpot-fixtures").value || "";
  const lines = raw.split(/\r?\n/).map(line => line.trim()).filter(Boolean);
  const fixtures = [];
  const errors = [];
  lines.forEach((line, index) => {
    let parts = [];
    if (line.includes(",")) {
      parts = line.split(",");
    } else {
      const match = line.match(/^(.+?)\s+(?:vs\.?|v\.?)\s+(.+)$/i);
      if (match) parts = [match[1], match[2]];
    }
    if (parts.length !== 2 || !parts[0].trim() || !parts[1].trim()) {
      errors.push(`Line ${index + 1}: use "Home Team, Away Team" or "Home Team vs Away Team".`);
      return;
    }
    const home = parts[0].trim(), away = parts[1].trim();
    if (home.toLowerCase() === away.toLowerCase()) {
      errors.push(`Line ${index + 1}: home and away teams cannot be the same.`);
      return;
    }
    fixtures.push({home, away});
  });
  return {fixtures, errors};
}
function riskForDraw(draw) {
  if (!Number.isFinite(draw)) return {label:"Unavailable", cls:"unknown"};
  if (draw >= 30) return {label:"Elevated", cls:"high"};
  if (draw >= 20) return {label:"Moderate", cls:"moderate"};
  return {label:"Lower", cls:"low"};
}
function readOutcomeProbabilities(result) {
  const probs = result?.probabilities || {};
  const read = value => {
    const n = Number(value);
    return Number.isFinite(n) && n >= 0 && n <= 100 ? n : null;
  };
  return {home:read(probs["1"]), draw:read(probs.X ?? result?.draw_probability), away:read(probs["2"])};
}
function renderJackpotReport(results, requestedCount) {
  const valid = results.filter(r => !r.error && r && (r.probabilities || r.draw_probability != null));
  const failed = results.length - valid.length;
  const rows = valid.map((r, index) => {
    const p = readOutcomeProbabilities(r);
    const values = [p.home, p.draw, p.away];
    const labels = ["1", "X", "2"];
    let topIndex = values.reduce((best, value, i) => value != null && (values[best] == null || value > values[best]) ? i : best, 0);
    const pick = labels[topIndex];
    const pickLabel = ({ "1":"Home", "X":"Draw", "2":"Away" })[pick];
    const drawRisk = riskForDraw(p.draw);
    const eg = r.expected_goals || {};
    const homeName = r.matched_home || r.home || "Home";
    const awayName = r.matched_away || r.away || "Away";
    const fmt = v => v == null ? "—" : pct(v);
    const row = `<tr><td><strong>${index + 1}. ${esc(homeName)} vs ${esc(awayName)}</strong><small>${esc(r.league || "Historical dataset")}</small></td><td>${fmt(p.home)}</td><td><strong>${fmt(p.draw)}</strong></td><td>${fmt(p.away)}</td><td><span class="jackpot-pick ${pick === "X" ? "draw" : pick === "1" ? "home" : "away"}">${pickLabel} (${fmt(values[topIndex])})</span></td><td><span class="jackpot-risk ${drawRisk.cls}">${drawRisk.label}</span></td><td>${Number.isFinite(Number(eg.home)) && Number.isFinite(Number(eg.away)) ? `${Number(eg.home).toFixed(2)} – ${Number(eg.away).toFixed(2)}` : "—"}</td></tr>`;
    return {row, p, pick, result:r, drawRisk, maxProb:Math.max(...values.filter(v => v != null), 0), name:`${homeName} vs ${awayName}`};
  });
  const draws = rows.filter(r => r.p.draw != null && r.p.draw >= 30);
  const moderateDraws = rows.filter(r => r.p.draw != null && r.p.draw >= 20 && r.p.draw < 30);
  const uncertain = rows.filter(r => r.maxProb < 45);
  const strongPicks = rows.filter(r => r.maxProb >= 55);
  const meanDraw = rows.length ? rows.reduce((sum, r) => sum + (r.p.draw ?? 0), 0) / rows.filter(r => r.p.draw != null).length : 0;
  const drawAvailable = rows.some(r => r.p.draw != null);
  const pickCounts = rows.reduce((acc, r) => (acc[r.pick] = (acc[r.pick] || 0) + 1, acc), {});
  const pctDraw = drawAvailable ? pct(meanDraw) : "—";
  $("jackpot-subtitle").textContent = `${valid.length} of ${requestedCount} requested fixtures analysed${failed ? ` · ${failed} fixture(s) need attention` : ""}. Results are individual forecasts and descriptive slate patterns.`;
  $("jackpot-summary").innerHTML = [
    ["Fixtures analysed", `${valid.length}/${requestedCount}`, `${failed} with errors or missing probabilities`],
    ["Elevated draw signals", draws.length, "Draw probability ≥ 30%"],
    ["Uncertain fixtures", uncertain.length, "Top outcome below 45%"],
    ["Average draw probability", pctDraw, "Across fixtures with valid draw values"]
  ].map(([label, value, note]) => `<div class="jackpot-stat"><span>${label}</span><strong>${value}</strong><small>${note}</small></div>`).join("");
  const drawNames = draws.slice(0, 5).map(r => `${esc(r.name)} (${pct(r.p.draw)})`).join("<br>") || "No fixture reached the 30% display threshold.";
  const uncertainNames = uncertain.slice(0, 5).map(r => `${esc(r.name)} (top outcome ${pct(r.maxProb)})`).join("<br>") || "No fixture fell below the 45% top-outcome threshold.";
  $("jackpot-signals").innerHTML = `
    <div class="jackpot-signal"><h3>Draw cluster</h3><p>${draws.length} elevated and ${moderateDraws.length} moderate draw signal(s).</p><p>${drawNames}</p><div class="jackpot-muted">These are candidates for review, not confirmed draw predictions.</div></div>
    <div class="jackpot-signal"><h3>Uncertainty cluster</h3><p>${uncertain.length} fixture(s) have no single outcome above 45%.</p><p>${uncertainNames}</p><div class="jackpot-muted">These fixtures have a relatively diffuse 1X2 probability distribution.</div></div>
    <div class="jackpot-signal"><h3>Top-outcome mix</h3><p>Home picks: ${pickCounts["1"] || 0} · Draw picks: ${pickCounts.X || 0} · Away picks: ${pickCounts["2"] || 0}.</p><p>${strongPicks.length} fixture(s) have a top outcome at 55% or above.</p><div class="jackpot-muted">“Top pick” means the largest of the three model probabilities, not a certainty.</div></div>
    <div class="jackpot-signal"><h3>Connected-match research</h3><p>Compare whether the slate contains clusters of high draw probabilities, close-strength matches or similar team/competition contexts.</p><p>Current evidence: ${valid.length} separate fixture forecasts. No direct cross-match correlation coefficient is calculated by this version.</p><div class="jackpot-muted">To test connected outcomes, save dated jackpot slates with final results and evaluate the patterns on later unseen slates.</div></div>`;
  $("jackpot-table-body").innerHTML = rows.map(r => r.row).join("") +
    results.filter(r => r.error || (!r.probabilities && r.draw_probability == null)).map(r => `<tr><td colspan="7"><strong>${esc(`${r.home || "Unknown"} vs ${r.away || "Unknown"}`)}</strong><span class="jackpot-risk unknown">Analysis unavailable</span><small>${esc(r.error || "No valid probabilities returned.")}</small></td></tr>`).join("");
  $("jackpot-report").classList.remove("hidden");
}
async function analyseJackpot() {
  const errorBox = $("jackpot-error");
  errorBox.classList.add("hidden"); errorBox.textContent = "";
  const parsed = parseJackpotFixtures();
  if (parsed.errors.length) {
    errorBox.textContent = parsed.errors.slice(0, 5).join(" ");
    errorBox.classList.remove("hidden");
    return;
  }
  if (!parsed.fixtures.length) {
    errorBox.textContent = "Enter at least one fixture before analysing.";
    errorBox.classList.remove("hidden");
    return;
  }
  if (parsed.fixtures.length > 30) {
    errorBox.textContent = "Maximum 30 fixtures per request. For a jackpot, enter 15 or 17 fixtures.";
    errorBox.classList.remove("hidden");
    return;
  }
  const button = $("analyse-jackpot");
  button.disabled = true; button.textContent = "Analysing…";
  $("jackpot-report").classList.add("hidden"); $("jackpot-loading").classList.remove("hidden");
  try {
    const body = {league:$("jackpot-league").value || undefined, fixtures:parsed.fixtures};
    const data = await api("/api/analyse", {method:"POST", body:JSON.stringify(body)});
    if (!Array.isArray(data.results)) throw new Error("The engine did not return a fixture-results list.");
    renderJackpotReport(data.results, parsed.fixtures.length);
    $("jackpot-report").scrollIntoView({behavior:"smooth", block:"start"});
  } catch (error) {
    errorBox.textContent = `${error.message}. Confirm the backend is running and team names match the historical dataset.`;
    errorBox.classList.remove("hidden");
  } finally {
    $("jackpot-loading").classList.add("hidden");
    button.disabled = false; button.textContent = "Analyse all fixtures →";
  }
}
async function loadJackpotLeagues() {
  try {
    const data = await api("/api/leagues");
    const select = $("jackpot-league");
    select.innerHTML = '<option value="">All supported leagues</option>' + (data.leagues || []).map(l => `<option value="${esc(l)}">${esc(l)}</option>`).join("");
  } catch {}
}
function updateJackpotCount() {
  const count = ($("jackpot-fixtures").value || "").split(/\r?\n/).map(s => s.trim()).filter(Boolean).length;
  $("jackpot-count").textContent = `${count} fixture${count === 1 ? "" : "s"} entered${count === 15 || count === 17 ? " · jackpot-sized slate" : ""}`;
}

$("prediction-form").addEventListener("submit",analyse);
document.querySelectorAll(".nav-item").forEach(b=>b.addEventListener("click",()=>switchView(b.dataset.view)));
$("refresh-status").addEventListener("click",async()=>{await loadHealth();try{await loadLeagues()}catch{}});
$("load-data").addEventListener("click",loadDataStatus);
$("run-backtest").addEventListener("click",runBacktest);
$("toggle-context").addEventListener("click",()=>{
  const hidden = $("context-panel").classList.toggle("hidden");
  $("toggle-context").textContent = hidden ? "Show context +" : "Hide context −";
});
(async()=>{await loadHealth();try{await loadLeagues()}catch(error){showError(`Could not load competitions: ${error.message}`)}})();

$("load-lineups").addEventListener("click", loadLineups);
$("analyse-jackpot").addEventListener("click", analyseJackpot);
$("clear-jackpot").addEventListener("click", () => {
  $("jackpot-fixtures").value = "";
  $("jackpot-report").classList.add("hidden");
  $("jackpot-error").classList.add("hidden");
  updateJackpotCount();
});
$("jackpot-fixtures").addEventListener("input", updateJackpotCount);
loadJackpotLeagues();
updateJackpotCount();

