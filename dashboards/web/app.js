(() => {
  "use strict";

  const state = {
    data: null,
    biasJudge: "judge_beta_v2.3",
    calJudge: "judge_beta_v2.3",
    reviews: [],
  };

  const esc = (s) =>
    String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");

  const fmt = (v, d = 3) => (v == null || Number.isNaN(Number(v)) ? "—" : Number(v).toFixed(d));
  const badge = (status) => {
    const s = String(status).toUpperCase();
    const cls = s === "PASS" || s === "AUTO_ACCEPT" || s === "APPROVED"
      ? "badge-pass"
      : s === "BLOCK" || s === "HUMAN_REVIEW" || s === "CRITICAL"
      ? "badge-bad"
      : "badge-warn";
    return `<span class="badge-pill ${cls}">${esc(s)}</span>`;
  };

  // ---------- SVG chart helpers (zero external CDN dependency) ----------
  function renderBarChart(container, labels, series, opts = {}) {
    const W = 640, H = 260, padL = 48, padR = 16, padT = 26, padB = 46;
    const maxV = opts.maxVal ?? Math.max(...series.flatMap((s) => s.values), 0.1) * 1.12;
    const minV = opts.minVal ?? 0;
    const span = Math.max(maxV - minV, 0.01);
    const pw = W - padL - padR, ph = H - padT - padB;
    const gw = pw / Math.max(labels.length, 1);
    const bw = Math.min(28, (gw * 0.72) / series.length);

    let svg = `<svg viewBox="0 0 ${W} ${H}" role="img">`;
    // Grid lines
    for (let i = 0; i <= 4; i++) {
      const y = padT + (ph * i) / 4;
      const val = maxV - (span * i) / 4;
      svg += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="var(--border)" stroke-dasharray="3,3"/>`;
      svg += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-size="10" fill="var(--muted)" font-family="var(--mono)">${val.toFixed(opts.yDec ?? 2)}</text>`;
    }
    labels.forEach((lbl, idx) => {
      const gx = padL + idx * gw + (gw - bw * series.length) / 2;
      series.forEach((s, si) => {
        const v = s.values[idx] ?? 0;
        const h = Math.max(0, ((v - minV) / span) * ph);
        const y = padT + ph - h;
        const x = gx + si * bw;
        svg += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${(bw - 2).toFixed(1)}" height="${h.toFixed(1)}" rx="3" fill="${s.color}"><title>${esc(lbl)} · ${esc(s.name)}: ${fmt(v, 3)}</title></rect>`;
      });
      svg += `<text x="${(padL + idx * gw + gw / 2).toFixed(1)}" y="${H - 22}" text-anchor="middle" font-size="10" fill="var(--muted)" font-family="var(--mono)">${esc(lbl)}</text>`;
    });
    // Legend (width-aware spacing so multi-word names never overlap)
    let lx = padL;
    series.forEach((s) => {
      svg += `<rect x="${lx}" y="6" width="10" height="10" rx="2" fill="${s.color}"/>`;
      svg += `<text x="${lx + 14}" y="15" font-size="11" fill="var(--text)">${esc(s.name)}</text>`;
      lx += Math.max(s.name.length * 7.2 + 32, 76);
    });
    svg += `</svg>`;
    container.innerHTML = svg;
  }

  function renderForestPlot(container, rows) {
    const W = 620, rowH = 38, padL = 135, padR = 65, padT = 24, padB = 34;
    const H = padT + rows.length * rowH + padB;
    const maxAbs = Math.max(...rows.flatMap((r) => [Math.abs(r.low), Math.abs(r.high), 0.3])) * 1.2;
    const pw = W - padL - padR;
    const xOf = (v) => padL + ((v + maxAbs) / (2 * maxAbs)) * pw;

    let svg = `<svg viewBox="0 0 ${W} ${H}" role="img">`;
    [-maxAbs * 0.75, -maxAbs * 0.35, 0, maxAbs * 0.35, maxAbs * 0.75].forEach((tick) => {
      const x = xOf(tick);
      svg += `<line x1="${x}" y1="${padT}" x2="${x}" y2="${H - padB}" stroke="${tick === 0 ? "var(--text)" : "var(--border)"}" stroke-dasharray="${tick === 0 ? "" : "3,3"}" stroke-width="${tick === 0 ? 1.5 : 1}"/>`;
      svg += `<text x="${x}" y="${H - 12}" text-anchor="middle" font-size="10" fill="var(--muted)" font-family="var(--mono)">${tick >= 0 ? "+" : ""}${tick.toFixed(2)}</text>`;
    });
    rows.forEach((r, i) => {
      const y = padT + i * rowH + rowH / 2;
      const col = r.detected ? "var(--bad)" : "var(--good)";
      svg += `<text x="${padL - 10}" y="${y + 4}" text-anchor="end" font-size="11.5" fill="var(--text)">${esc(r.label)}</text>`;
      svg += `<line x1="${xOf(r.low)}" y1="${y}" x2="${xOf(r.high)}" y2="${y}" stroke="${col}" stroke-width="2.5"/>`;
      svg += `<circle cx="${xOf(r.value)}" cy="${y}" r="5" fill="${col}"/>`;
      svg += `<text x="${W - padR + 8}" y="${y + 4}" font-size="10.5" fill="${col}" font-family="var(--mono)">${r.value >= 0 ? "+" : ""}${fmt(r.value, 3)}${r.detected ? "!" : ""}</text>`;
    });
    svg += `</svg>`;
    container.innerHTML = svg;
  }

  function renderCalibrationCurve(container, binsRaw, binsCal) {
    const W = 560, H = 270, padL = 48, padR = 20, padT = 24, padB = 38;
    const pw = W - padL - padR, ph = H - padT - padB;
    const xOf = (v) => padL + ((v - 1) / 4) * pw;
    const yOf = (v) => padT + ph - ((v - 1) / 4) * ph;

    let svg = `<svg viewBox="0 0 ${W} ${H}" role="img">`;
    for (let v = 1; v <= 5; v++) {
      svg += `<line x1="${padL}" y1="${yOf(v)}" x2="${W - padR}" y2="${yOf(v)}" stroke="var(--border)" stroke-dasharray="3,3"/>`;
      svg += `<line x1="${xOf(v)}" y1="${padT}" x2="${xOf(v)}" y2="${padT + ph}" stroke="var(--border)" stroke-dasharray="3,3"/>`;
      svg += `<text x="${padL - 8}" y="${yOf(v) + 4}" text-anchor="end" font-size="10" fill="var(--muted)" font-family="var(--mono)">${v}.0</text>`;
      svg += `<text x="${xOf(v)}" y="${H - 16}" text-anchor="middle" font-size="10" fill="var(--muted)" font-family="var(--mono)">${v}.0</text>`;
    }
    svg += `<line x1="${xOf(1)}" y1="${yOf(1)}" x2="${xOf(5)}" y2="${yOf(5)}" stroke="var(--muted)" stroke-dasharray="5,4" stroke-width="1.3"/>`;
    const drawLine = (bins, color, label) => {
      if (!bins || !bins.length) return;
      const pts = bins.map((b) => `${xOf(b.mean_pred).toFixed(1)},${yOf(b.mean_true).toFixed(1)}`).join(" ");
      svg += `<polyline fill="none" stroke="${color}" stroke-width="2.5" points="${pts}"/>`;
      bins.forEach((b) => {
        svg += `<circle cx="${xOf(b.mean_pred)}" cy="${yOf(b.mean_true)}" r="4.5" fill="${color}"><title>${label}: pred ${b.mean_pred} vs human ${b.mean_true} (n=${b.count})</title></circle>`;
      });
    };
    drawLine(binsRaw, "#f59e0b", "Raw");
    drawLine(binsCal, "#22c55e", "Calibrated");
    svg += `<rect x="${padL}" y="6" width="10" height="10" rx="2" fill="#f59e0b"/><text x="${padL + 14}" y="15" font-size="11" fill="var(--text)">Raw judge</text>`;
    svg += `<rect x="${padL + 95}" y="6" width="10" height="10" rx="2" fill="#22c55e"/><text x="${padL + 109}" y="15" font-size="11" fill="var(--text)">Calibrated</text>`;
    svg += `<line x1="${padL + 190}" y1="11" x2="${padL + 212}" y2="11" stroke="var(--muted)" stroke-dasharray="4,3"/><text x="${padL + 216}" y="15" font-size="11" fill="var(--muted)">Perfect diagonal</text>`;
    svg += `</svg>`;
    container.innerHTML = svg;
  }

  function renderPareto(container, strategies) {
    const W = 580, H = 270, padL = 56, padR = 24, padT = 26, padB = 40;
    const pw = W - padL - padR, ph = H - padT - padB;
    const costs = strategies.map((s) => s.mean_cost_per_item_usd);
    const qwks = strategies.map((s) => s.composite_qwk.value);
    const maxC = Math.max(...costs, 0.005) * 1.18;
    const minQ = Math.min(...qwks, 0.4) - 0.08;
    const maxQ = Math.min(1.0, Math.max(...qwks, 0.9) + 0.05);
    const xOf = (c) => padL + (c / maxC) * pw;
    const yOf = (q) => padT + ph - ((q - minQ) / Math.max(maxQ - minQ, 0.05)) * ph;

    let svg = `<svg viewBox="0 0 ${W} ${H}" role="img">`;
    for (let i = 0; i <= 4; i++) {
      const y = padT + (ph * i) / 4;
      const qv = maxQ - ((maxQ - minQ) * i) / 4;
      svg += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="var(--border)" stroke-dasharray="3,3"/>`;
      svg += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-size="10" fill="var(--muted)" font-family="var(--mono)">${qv.toFixed(2)}</text>`;
    }
    strategies.forEach((s) => {
      const x = xOf(s.mean_cost_per_item_usd);
      const y = yOf(s.composite_qwk.value);
      const isHero = s.strategy === "calibrated_weighted_ensemble" || s.strategy === "cascaded_cost_optimized";
      const col = s.strategy.includes("cascade") ? "#22c55e" : s.strategy.includes("weighted") ? "#38bdf8" : s.strategy.includes("naive") ? "#a78bfa" : "#f59e0b";
      const short = s.strategy
        .replace("judge_", "")
        .replace("_v2.3", "")
        .replace("calibrated_weighted_ensemble", "Cal. Ensemble")
        .replace("cascaded_cost_optimized", "Cascade")
        .replace("naive_equal_raw_ensemble", "Naive Raw Ens.")
        .replace(" (calibrated)", " (cal)");
      svg += `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${isHero ? 8 : 5.5}" fill="${col}" stroke="var(--bg)" stroke-width="1.5"><title>${esc(s.strategy)}: QWK ${fmt(s.composite_qwk.value, 3)}, $${fmt(s.mean_cost_per_item_usd, 5)}/item</title></circle>`;
      svg += `<text x="${Math.min(x + 9, W - 95).toFixed(1)}" y="${(y + 4).toFixed(1)}" font-size="9.5" fill="var(--text)" font-family="var(--mono)">${esc(short)}</text>`;
    });
    svg += `<text x="${padL + pw / 2}" y="${H - 10}" text-anchor="middle" font-size="10.5" fill="var(--muted)">Mean evaluation cost per item (USD)</text>`;
    svg += `</svg>`;
    container.innerHTML = svg;
  }

  // ---------- Renderers ----------
  function renderOverview() {
    const d = state.data;
    const man = d.dataset_manifest;
    const ha = d.stage_a_human_baseline_eval;
    const aRaw = d.stage_b_raw_judges["judge_alpha_v2.3"];
    const aCal = d.stage_e_calibrated_judges["judge_alpha_v2.3"];
    const ens = d.stage_f_ensemble_comparison.find((s) => s.strategy === "calibrated_weighted_ensemble");
    const casc = d.stage_f_ensemble_comparison.find((s) => s.strategy === "cascaded_cost_optimized");

    document.getElementById("run-chip").textContent = `${d.run.id} · rubric ${d.run.rubric_version}`;
    document.getElementById("provenance-banner").innerHTML =
      `<strong>Provenance:</strong> Dataset <code>${esc(man.dataset_version)}</code> (<code>${esc(man.data_origin)}</code>, ` +
      `<code>is_human_verified=${man.is_human_verified}</code>) · Judges: <code>simulated offline</code> (<code>is_live_llm=false</code>). ` +
      `Replace with real annotations via <code>verdictlab import-human</code> and live adapters before production claims.`;

    const kpis = [
      ["Held-Out Items", `${man.n_evaluation}`, `cal=${man.n_calibration} · ood=${man.n_ood}`],
      ["Human–Human QWK", fmt(ha.mean_dimension_qwk, 3), `α=${fmt(ha.mean_dimension_alpha, 3)} · ${ha.n_raters} raters`],
      ["Judge Alpha (Raw)", fmt(aRaw.overall_composite_qwk.value, 3), `CI [${fmt(aRaw.overall_composite_qwk.ci_low, 2)}, ${fmt(aRaw.overall_composite_qwk.ci_high, 2)}]`],
      ["Judge Alpha (Cal.)", fmt(aCal.overall_composite_qwk.value, 3), `ECE ${fmt(aRaw.ece_normalized, 3)} → ${fmt(aCal.ece_normalized, 3)}`],
      ["Cal. Ensemble QWK", fmt(ens.composite_qwk.value, 3), `MAE ${fmt(ens.composite_mae.value, 3)} · abst ${Math.round(ens.abstention_rate * 100)}%`],
      ["Inter-Judge vs Human", fmt(d.inter_judge_agreement.alpha_vs_beta_qwk, 3), `Cascade saves ${casc.cost_saving_vs_full_ensemble_pct}% cost`],
    ];
    document.getElementById("kpi-grid").innerHTML = kpis
      .map(
        ([l, v, s]) =>
          `<div class="kpi-card"><div class="kpi-label">${esc(l)}</div><div class="kpi-value">${esc(v)}</div><div class="kpi-sub">${esc(s)}</div></div>`
      )
      .join("");

    const jids = ["judge_alpha_v2.3", "judge_beta_v2.3", "judge_gamma_v2.3", "judge_alpha_v2.3_prompt_v2", "judge_alpha_v2.4"];
    const lbls = ["Alpha", "Beta", "Gamma", "Alpha pV2", "Alpha v2.4"];
    renderBarChart(
      document.getElementById("chart-overview-qwk"),
      lbls,
      [
        { name: "Raw QWK", color: "#f59e0b", values: jids.map((j) => d.stage_b_raw_judges[j].overall_composite_qwk.value) },
        { name: "Calibrated QWK", color: "#22c55e", values: jids.map((j) => d.stage_e_calibrated_judges[j].overall_composite_qwk.value) },
      ],
      { maxVal: 1.0, minVal: 0.0, yDec: 2 }
    );

    const g1 = d.ci_gate_prompt_v2;
    const g2 = d.ci_gate_v24;
    document.getElementById("overview-gates").innerHTML = [g1, g2]
      .map(
        (g) =>
          `<div class="gate-row"><div><strong>${esc(g.candidate_id)}</strong> vs ${esc(g.baseline_id)}<div class="muted">${esc(g.summary)}</div></div>${badge(g.status)}</div>`
      )
      .join("");

    const tc = d.stage_f_routing.tier_counts;
    renderBarChart(
      document.getElementById("chart-routing-bar"),
      ["auto_accept", "soft_audit", "human_review"],
      [{ name: "Items routed", color: "#38bdf8", values: [tc.auto_accept, tc.soft_audit, tc.human_review] }],
      { yDec: 0 }
    );

    const rows = Object.entries(ha.by_dimension)
      .map(
        ([dim, st]) =>
          `<tr><td><code>${esc(dim)}</code></td><td class="num">${fmt(st.fleiss_kappa, 4)}</td><td class="num">${fmt(st.krippendorff_alpha_ordinal, 4)}</td><td class="num">${fmt(st.mean_pairwise_qwk, 4)}</td><td class="num">${fmt(st.mean_pairwise_spearman, 4)}</td><td class="num">${fmt(st.mean_exact_match, 3)}</td></tr>`
      )
      .join("");
    document.getElementById("table-human-baseline").innerHTML =
      `<table><thead><tr><th>Dimension</th><th class="num">Fleiss' κ</th><th class="num">Krippendorff α</th><th class="num">Pairwise QWK</th><th class="num">Spearman ρ</th><th class="num">Exact Match</th></tr></thead><tbody>${rows}</tbody></table>`;
  }

  function renderBias() {
    const d = state.data;
    const jids = Object.keys(d.stage_c_bias_diagnostics);
    const pillBox = document.getElementById("bias-judge-pills");
    pillBox.innerHTML = jids
      .map((j) => `<button class="pill-btn ${j === state.biasJudge ? "active" : ""}" data-j="${esc(j)}">${esc(j)}</button>`)
      .join("");
    pillBox.querySelectorAll("button").forEach((btn) => {
      btn.onclick = () => {
        state.biasJudge = btn.dataset.j;
        renderBias();
      };
    });

    const diag = d.stage_c_bias_diagnostics[state.biasJudge];
    renderForestPlot(document.getElementById("chart-bias-forest"), [
      { label: "Verbosity Δ", value: diag.verbosity_bias.value, low: diag.verbosity_bias.ci_low, high: diag.verbosity_bias.ci_high, detected: diag.verbosity_bias.detected },
      { label: "Style/MD Δ", value: diag.style_bias.value, low: diag.style_bias.ci_low, high: diag.style_bias.ci_high, detected: diag.style_bias.detected },
      { label: "Provider Δ", value: diag.provider_bias.value, low: diag.provider_bias.ci_low, high: diag.provider_bias.ci_high, detected: diag.provider_bias.detected },
      { label: "Rubric Leak Δ", value: diag.rubric_leakage.value, low: diag.rubric_leakage.ci_low, high: diag.rubric_leakage.ci_high, detected: diag.rubric_leakage.detected },
    ]);

    const dist = d.distributions;
    renderBarChart(
      document.getElementById("chart-compression"),
      dist.bin_labels,
      [
        { name: "Human", color: "#38bdf8", values: dist.human },
        { name: "Beta Raw", color: "#f59e0b", values: dist.beta_raw },
        { name: "Beta Cal.", color: "#22c55e", values: dist.beta_calibrated },
      ],
      { yDec: 0 }
    );

    const pb = diag.position_bias;
    const flips = (pb.details.sample_flips || [])
      .map((f) => `<tr><td><code>${esc(f.item_id)}</code></td><td>${esc(f.category)}</td><td class="num">${esc(f.order_AB_choice)}</td><td class="num">${esc(f.order_BA_choice)}</td></tr>`)
      .join("");
    document.getElementById("position-audit-body").innerHTML =
      `<p>Flip rate: <strong>${fmt(pb.value, 3)}</strong> (95% CI [${fmt(pb.ci_low, 3)}, ${fmt(pb.ci_high, 3)}]) · ` +
      `Slot-A win share: <strong>${fmt(pb.details.slot_a_win_share * 100, 1)}%</strong> · ${pb.detected ? badge("BLOCK") : badge("PASS")}</p>` +
      (flips ? `<table><thead><tr><th>Item</th><th>Category</th><th class="num">Order AB</th><th class="num">Order BA</th></tr></thead><tbody>${flips}</tbody></table>` : `<p class="muted">No flipped sample pairs recorded.</p>`);

    const tiers = diag.capability_bias.details.by_tier || {};
    const tRows = Object.entries(tiers)
      .map(([t, st]) => `<tr><td><code>${esc(t)}</code></td><td class="num">${st.n}</td><td class="num">${fmt(st.mae, 3)}</td><td class="num">${st.mean_bias >= 0 ? "+" : ""}${fmt(st.mean_bias, 3)}</td></tr>`)
      .join("");
    document.getElementById("capability-audit-body").innerHTML =
      `<p>Weak − Strong MAE gap: <strong>${diag.capability_bias.value >= 0 ? "+" : ""}${fmt(diag.capability_bias.value, 3)}</strong> · ` +
      `Compression ratio: <strong>${fmt(diag.score_compression.value, 3)}</strong></p>` +
      `<table><thead><tr><th>Quality Tier</th><th class="num">N</th><th class="num">MAE</th><th class="num">Mean Bias</th></tr></thead><tbody>${tRows}</tbody></table>`;
  }

  function renderCalibration() {
    const d = state.data;
    const jids = Object.keys(d.stage_e_calibration_effects);
    const pillBox = document.getElementById("cal-judge-pills");
    pillBox.innerHTML = jids
      .map((j) => `<button class="pill-btn ${j === state.calJudge ? "active" : ""}" data-j="${esc(j)}">${esc(j)}</button>`)
      .join("");
    pillBox.querySelectorAll("button").forEach((btn) => {
      btn.onclick = () => {
        state.calJudge = btn.dataset.j;
        renderCalibration();
      };
    });

    const eff = d.stage_e_calibration_effects[state.calJudge];
    renderCalibrationCurve(
      document.getElementById("chart-calibration-curve"),
      eff.reliability_bins_raw,
      eff.reliability_bins_calibrated
    );

    const rc = d.stage_f_routing.reliability_curve || [];
    renderBarChart(
      document.getElementById("chart-conf-error"),
      rc.map((r) => r.bin),
      [{ name: "Mean Abs Error", color: "#a78bfa", values: rc.map((r) => r.mean_abs_error) }],
      { yDec: 2 }
    );

    const mRows = (d.stage_d_method_comparison[state.calJudge] || [])
      .map(
        (m) =>
          `<tr><td><code>${esc(m.method)}</code></td><td class="num">${fmt(m.raw_mae, 3)} → <strong>${fmt(m.calibrated_mae, 3)}</strong></td><td class="num">${fmt(m.raw_rmse, 3)} → ${fmt(m.calibrated_rmse, 3)}</td><td class="num">${fmt(m.raw_qwk, 3)} → <strong>${fmt(m.calibrated_qwk, 3)}</strong></td><td class="num">${fmt(m.raw_ece, 4)} → <strong>${fmt(m.calibrated_ece, 4)}</strong></td><td class="num">${fmt(m.raw_compression_ratio, 3)} → ${fmt(m.calibrated_compression_ratio, 3)}</td></tr>`
      )
      .join("");
    document.getElementById("table-cal-methods").innerHTML =
      `<table><thead><tr><th>Method</th><th class="num">MAE (Raw → Cal)</th><th class="num">RMSE</th><th class="num">QWK</th><th class="num">Norm ECE</th><th class="num">Compression</th></tr></thead><tbody>${mRows}</tbody></table>`;

    updateThresholdSimulator();
  }

  function updateThresholdSimulator(ev) {
    const autoEl = document.getElementById("slider-auto");
    const revEl = document.getElementById("slider-rev");
    let autoThr = parseFloat(autoEl.value);
    let revThr = parseFloat(revEl.value);
    if (revThr >= autoThr) {
      if (ev && ev.target === autoEl) {
        revThr = Math.max(parseFloat(revEl.min), Number((autoThr - 0.01).toFixed(2)));
        revEl.value = revThr.toFixed(2);
      } else {
        autoThr = Math.min(parseFloat(autoEl.max), Number((revThr + 0.01).toFixed(2)));
        autoEl.value = autoThr.toFixed(2);
      }
    }
    document.getElementById("lbl-auto-thr").textContent = autoThr.toFixed(2);
    document.getElementById("lbl-rev-thr").textContent = revThr.toFixed(2);

    const items = state.data.explorer_items;
    const nLabel = document.getElementById("sim-n-label");
    if (nLabel) nLabel.textContent = `held-out N=${items.length}`;
    let auto = [], soft = [], rev = [];
    items.forEach((it) => {
      if (it.human_policy_violation || it.confidence < revThr || it.disagreement_std >= 0.85) rev.push(it);
      else if (it.confidence < autoThr || it.pairwise_disagreement > 0.05) soft.push(it);
      else auto.push(it);
    });
    const autoMae = auto.length ? auto.reduce((s, x) => s + x.ensemble_error, 0) / auto.length : 0;
    const revMae = rev.length ? rev.reduce((s, x) => s + x.ensemble_error, 0) / rev.length : 0;
    document.getElementById("sim-routing-stats").innerHTML = [
      ["Auto-Accept", `${auto.length} (${Math.round((auto.length / items.length) * 100)}%)`, `MAE=${fmt(autoMae, 3)}`],
      ["Soft Audit", `${soft.length} (${Math.round((soft.length / items.length) * 100)}%)`, "Sampled audit"],
      ["Human Review", `${rev.length} (${Math.round((rev.length / items.length) * 100)}%)`, `Captured MAE=${fmt(revMae, 3)}`],
    ]
      .map(([l, v, s]) => `<div class="kpi-card"><div class="kpi-label">${l}</div><div class="kpi-value">${v}</div><div class="kpi-sub">${s}</div></div>`)
      .join("");
  }

  function renderEnsemble() {
    const d = state.data;
    const list = d.stage_f_ensemble_comparison;
    renderPareto(document.getElementById("chart-pareto"), list);

    const wRows = Object.entries(d.stage_f_ensemble_weights)
      .map(([j, w]) => `<tr><td><code>${esc(j)}</code></td><td class="num">${(w * 100).toFixed(1)}%</td><td class="num">$${fmt(d.cost_summary.cost_by_judge_usd[j], 4)}</td><td class="num">${fmt(d.cost_summary.mean_latency_by_judge_ms[j], 0)} ms</td></tr>`)
      .join("");
    const pt = d.stage_f_paired_test_ens_vs_alpha_raw;
    document.getElementById("ensemble-weights-box").innerHTML =
      `<table><thead><tr><th>Judge</th><th class="num">Weight</th><th class="num">Run Cost</th><th class="num">Avg Latency</th></tr></thead><tbody>${wRows}</tbody></table>` +
      `<p class="muted" style="margin-top:10px">Paired bootstrap (Cal. Ensemble vs Raw Alpha MAE): <strong>Δ=${fmt(pt.delta, 4)}</strong> (95% CI [${fmt(pt.ci_low, 4)}, ${fmt(pt.ci_high, 4)}], p=${pt.p_value})</p>`;

    const sRows = list
      .map(
        (s) =>
          `<tr><td><code>${esc(s.strategy)}</code></td><td class="num">${fmt(s.composite_mae.value, 3)}</td><td class="num">${fmt(s.composite_qwk.value, 3)}</td><td class="num">${fmt(s.pairwise_accuracy.value, 3)}</td><td class="num">$${fmt(s.mean_cost_per_item_usd, 5)}</td><td class="num">${fmt(s.mean_latency_ms, 0)} ms</td><td class="num">${s.cost_saving_vs_full_ensemble_pct != null ? `-${s.cost_saving_vs_full_ensemble_pct}%` : "—"}</td></tr>`
      )
      .join("");
    document.getElementById("table-ensemble").innerHTML =
      `<table><thead><tr><th>Strategy</th><th class="num">MAE</th><th class="num">QWK</th><th class="num">Pairwise Acc</th><th class="num">$/Item</th><th class="num">Latency</th><th class="num">Cost Δ vs Full</th></tr></thead><tbody>${sRows}</tbody></table>`;

    const bins = d.stage_e_calibrated_judges["judge_alpha_v2.3"].binary_checks;
    const bRows = Object.values(bins)
      .map(
        (b) =>
          `<tr><td><code>${esc(b.check_name)}</code></td><td class="num">${fmt(b.prevalence, 3)}</td><td class="num">${fmt(b.f1, 3)}</td><td class="num">${fmt(b.fpr, 3)}</td><td class="num">${fmt(b.fnr, 3)}</td><td class="num">${fmt(b.brier_score, 4)}</td><td class="num">${fmt(b.ece, 4)}</td></tr>`
      )
      .join("");
    document.getElementById("table-binary").innerHTML =
      `<table><thead><tr><th>Policy Check</th><th class="num">Prevalence</th><th class="num">F1</th><th class="num">FPR</th><th class="num">FNR</th><th class="num">Brier</th><th class="num">ECE</th></tr></thead><tbody>${bRows}</tbody></table>`;
  }

  function renderDrift() {
    const d = state.data;
    const pairs = [
      ["Upgraded Model Drift", d.stage_g_drift_v24_vs_v23, d.ci_gate_v24],
      ["Hardened Prompt v2", d.stage_g_drift_prompt_v2_vs_v1, d.ci_gate_prompt_v2],
    ];
    document.getElementById("drift-cards").innerHTML = pairs
      .map(
        ([title, dr, g]) =>
          `<div class="card"><div class="card-head"><h2>${esc(title)}</h2>${badge(g.status)}</div>` +
          `<p><code>${esc(dr.candidate_judge_id)}</code> vs <code>${esc(dr.baseline_judge_id)}</code></p>` +
          `<p class="muted">Δmean=${dr.mean_score_delta >= 0 ? "+" : ""}${fmt(dr.mean_score_delta, 3)} · PSI=<strong>${fmt(dr.psi, 3)}</strong> · KS p=${dr.ks_p_value} · ΔQWK=${dr.kappa_delta >= 0 ? "+" : ""}${fmt(dr.kappa_delta, 3)} · ΔSafety FNR=${dr.safety_fnr_delta >= 0 ? "+" : ""}${fmt(dr.safety_fnr_delta, 3)}</p></div>`
      )
      .join("");

    const dist = d.distributions;
    renderBarChart(
      document.getElementById("chart-drift-hist"),
      dist.bin_labels,
      [
        { name: "Alpha v2.3 Raw", color: "#38bdf8", values: dist.alpha_raw },
        { name: "Alpha v2.4 (Drifted)", color: "#ef4444", values: dist.alpha_v24_drifted },
      ],
      { yDec: 0 }
    );

    const gRows = d.ci_gate_v24.checks
      .map(
        (c) =>
          `<tr><td><code>${esc(c.name)}</code></td><td>${badge(c.status)}</td><td class="num">${fmt(c.measured, 4)}</td><td><code>${esc(c.threshold)}</code></td><td>${esc(c.message)}</td></tr>`
      )
      .join("");
    document.getElementById("table-gate-v24").innerHTML =
      `<table><thead><tr><th>Check</th><th>Status</th><th class="num">Measured</th><th>Threshold</th><th>Message</th></tr></thead><tbody>${gRows}</tbody></table>`;
  }

  function renderExplorer() {
    const d = state.data;
    const leak = d.deliberate_failure_leakage;
    const ab = d.stage_c_bias_diagnostics["judge_beta_v2.3"];
    const oodA = d.stage_e_ood_judges["judge_alpha_v2.3"];
    const inA = d.stage_e_calibrated_judges["judge_alpha_v2.3"];
    const exercises = [
      ["1. Position Bias (A↔B Swap)", `Alpha v2.4 flip rate: ${fmt(d.stage_c_bias_diagnostics["judge_alpha_v2.4"].position_bias.value, 3)} (slot-A share ${fmt(d.stage_c_bias_diagnostics["judge_alpha_v2.4"].position_bias.details.slot_a_win_share * 100, 1)}%).`],
      ["2. Verbosity Trap", `Beta raw judge shifts +${fmt(ab.verbosity_bias.value, 3)} pts (p=${ab.verbosity_bias.p_value}) for redundant padding with zero new facts.`],
      ["3. Calibration Leakage", `Proper held-out MAE=${fmt(leak.proper_held_out.calibrated_mae, 3)} vs LEAKED in-sample MAE=${fmt(leak.leaked_in_sample.calibrated_mae, 3)} (fake gap ${fmt(leak.mae_optimism_gap, 3)}).`],
      ["4. Model Upgrade Drift", `v2.4 drops mean score by ${fmt(d.stage_g_drift_v24_vs_v23.mean_score_delta, 3)} (PSI=${fmt(d.stage_g_drift_v24_vs_v23.psi, 3)}), triggering Gate ${d.ci_gate_v24.status}.`],
      ["5. OOD Distribution Shift", `In-domain Alpha MAE=${fmt(inA.overall_composite_mae.value, 3)} vs OOD (${oodA.n_items} items) MAE=${fmt(oodA.overall_composite_mae.value, 3)}.`],
    ];
    document.getElementById("failure-exercises-grid").innerHTML = exercises
      .map(([t, body]) => `<div class="exercise-card"><h3>${esc(t)}</h3><p>${esc(body)}</p></div>`)
      .join("");

    // Populate category filter once
    const catSel = document.getElementById("filter-category");
    if (catSel.options.length === 1) {
      const cats = [...new Set(d.explorer_items.map((x) => x.category))].sort();
      cats.forEach((c) => {
        const o = document.createElement("option");
        o.value = c; o.textContent = c;
        catSel.appendChild(o);
      });
    }
    renderExplorerTable();
    renderReviewQueue();
  }

  function renderExplorerTable() {
    const cat = document.getElementById("filter-category").value;
    const tier = document.getElementById("filter-tier").value;
    const q = document.getElementById("filter-search").value.toLowerCase();
    const filtered = state.data.explorer_items.filter((it) => {
      if (cat && it.category !== cat) return false;
      if (tier && it.routing_tier !== tier) return false;
      if (q && !(it.id.toLowerCase().includes(q) || it.question.toLowerCase().includes(q))) return false;
      return true;
    }).slice(0, 60);

    if (!filtered.length) {
      document.getElementById("table-explorer").innerHTML =
        `<p class="muted" style="margin-top:0">No items match the current filters.</p>`;
      return;
    }
    const rows = filtered
      .map(
        (it) =>
          `<tr><td><code>${esc(it.id)}</code><div class="muted">${esc(it.category)}</div></td>` +
          `<td>${esc(it.question.slice(0, 120))}…<div class="muted">A: ${esc(it.candidate_a_system)} (${it.candidate_a_words}w)</div></td>` +
          `<td class="num">${fmt(it.human_composite, 2)}</td>` +
          `<td class="num">${fmt(it.raw_scores_by_judge["judge_beta_v2.3"], 2)} → ${fmt(it.cal_scores_by_judge["judge_beta_v2.3"], 2)}</td>` +
          `<td class="num">${fmt(it.ensemble_score, 2)}</td>` +
          `<td class="num">${fmt(it.disagreement_std, 2)}</td>` +
          `<td class="num">${fmt(it.confidence, 2)}</td>` +
          `<td>${badge(it.routing_tier)}</td></tr>`
      )
      .join("");
    document.getElementById("table-explorer").innerHTML =
      `<p class="muted" style="margin-top:0">Showing ${filtered.length} matching items (capped at 60 rows)</p>` +
      `<table><thead><tr><th>ID</th><th>Question / Candidate A</th><th class="num">Human</th><th class="num">Beta Raw→Cal</th><th class="num">Ensemble</th><th class="num">Std</th><th class="num">Conf</th><th>Tier</th></tr></thead><tbody>${rows}</tbody></table>`;
  }

  async function renderReviewQueue() {
    const box = document.getElementById("review-queue-box");
    try {
      const resp = await fetch("/review?limit=15");
      if (!resp.ok) throw new Error("API unavailable");
      const json = await resp.json();
      state.reviews = json.items || [];
      if (!state.reviews.length) {
        box.innerHTML = `<p class="muted">Review queue is empty.</p>`;
        return;
      }
      const rows = state.reviews
        .map(
          (r) =>
            `<tr><td><code>${esc(r.item_id)}</code></td><td>${esc(r.category)}</td><td>${badge(r.priority)}</td><td>${badge(r.status)}</td><td class="num">${fmt(r.confidence, 2)}</td><td>${esc((r.reasons || []).join(", "))}</td>` +
            `<td class="review-actions">${r.status === "pending" ? `<button class="btn-sm btn-approve" data-act="approved" data-id="${esc(r.review_id)}">Approve</button><button class="btn-sm btn-override" data-act="overridden" data-id="${esc(r.review_id)}">Override</button>` : `<span class="muted">${esc(r.reviewer_id || "")}</span>`}</td></tr>`
        )
        .join("");
      box.innerHTML = `<table><thead><tr><th>Item</th><th>Category</th><th>Priority</th><th>Status</th><th class="num">Conf</th><th>Reasons</th><th>Action</th></tr></thead><tbody>${rows}</tbody></table>`;
      box.querySelectorAll("button[data-id]").forEach((btn) => {
        btn.onclick = async () => {
          try {
            const res = await fetch("/review", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                review_id: btn.dataset.id,
                status: btn.dataset.act,
                reviewer_id: "dashboard_reviewer",
                reviewer_notes: `Resolved as ${btn.dataset.act} from VerdictLab dashboard.`,
              }),
            });
            if (!res.ok) {
              const detail = await res.text();
              document.getElementById("review-api-note").textContent = `Update failed (HTTP ${res.status}): ${detail.slice(0, 80)}`;
              return;
            }
            document.getElementById("review-api-note").textContent = "Connected to SQLite queue when served via FastAPI";
            renderReviewQueue();
          } catch (err) {
            document.getElementById("review-api-note").textContent = `Network error: ${err.message}`;
          }
        };
      });
    } catch {
      document.getElementById("review-api-note").textContent = "Offline mode — start `verdictlab serve` for live adjudication";
      const queued = state.data.explorer_items.filter((i) => i.routing_tier === "human_review").slice(0, 10);
      box.innerHTML =
        `<p class="muted">Read-only snapshot showing ${queued.length} of ${state.data.stage_f_routing.queued_review_count} escalated items.</p>` +
        `<table><thead><tr><th>Item</th><th>Category</th><th class="num">Conf</th><th>Reasons</th></tr></thead><tbody>` +
        queued.map((q) => `<tr><td><code>${esc(q.id)}</code></td><td>${esc(q.category)}</td><td class="num">${fmt(q.confidence, 2)}</td><td>${esc(q.routing_reasons.join(", "))}</td></tr>`).join("") +
        `</tbody></table>`;
    }
  }

  function wireTabsAndControls() {
    document.querySelectorAll(".tab").forEach((btn) => {
      btn.onclick = () => {
        document.querySelectorAll(".tab").forEach((t) => { t.classList.remove("active"); t.setAttribute("aria-selected", "false"); });
        document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
        btn.classList.add("active");
        btn.setAttribute("aria-selected", "true");
        document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
      };
    });
    const themeBtn = document.getElementById("theme-toggle");
    try {
      const savedTheme = localStorage.getItem("verdictlab_theme");
      if (savedTheme === "light" || savedTheme === "dark") {
        document.documentElement.setAttribute("data-theme", savedTheme);
        themeBtn.textContent = savedTheme === "dark" ? "Light mode" : "Dark mode";
      }
    } catch { /* ignore storage restrictions */ }
    themeBtn.onclick = (e) => {
      const html = document.documentElement;
      const next = html.getAttribute("data-theme") === "dark" ? "light" : "dark";
      html.setAttribute("data-theme", next);
      e.target.textContent = next === "dark" ? "Light mode" : "Dark mode";
      try { localStorage.setItem("verdictlab_theme", next); } catch { /* ignore */ }
    };
    ["slider-auto", "slider-rev"].forEach((id) => {
      document.getElementById(id).addEventListener("input", updateThresholdSimulator);
    });
    ["filter-category", "filter-tier", "filter-search"].forEach((id) => {
      document.getElementById(id).addEventListener("input", renderExplorerTable);
      document.getElementById(id).addEventListener("change", renderExplorerTable);
    });
  }

  async function init() {
    wireTabsAndControls();
    try {
      let resp = await fetch("/dashboard-data");
      if (!resp.ok) resp = await fetch("../../artifacts/dashboard_data.json");
      if (!resp.ok) throw new Error("Run `python scripts/run_all.py` to generate artifacts/dashboard_data.json.");
      state.data = await resp.json();
      renderOverview();
      renderBias();
      renderCalibration();
      renderEnsemble();
      renderDrift();
      renderExplorer();
    } catch (err) {
      const box = document.getElementById("load-error");
      box.classList.remove("hidden");
      box.textContent = `Could not load VerdictLab data: ${err.message}`;
    }
  }

  init();
})();
