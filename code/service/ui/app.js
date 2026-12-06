// CardioHybrid 13 — Bilingual (ZH/EN) Google-Aesthetic WebUI Controller
(() => {
  const I18N = {
    zh: {
      brand_sub: "13 分类 12 导联心电图 · 心率规则 · CaseBank 相似病例检索",
      upload_title: "上传数字 12 导联心电图",
      drop_title: "拖拽数字心电图文件到此处，或点击选择",
      drop_hint: "支持 .npy、.npz、.csv/.tsv、.mat 或 WFDB（.hea + .dat）",
      fs_label: "采样率 (Hz，留空自动)",
      fs_placeholder: "自动识别",
      unit_label: "幅值单位",
      unit_auto: "自动识别 (mV / uV / V)",
      adapt_prefix: "上传自适应适配：",
      adapt_fmt: (fs, unit, actions) =>
        `已识别采样率 ${fs} Hz、原始单位 ${unit}${actions ? `（${actions}）` : ""}。如与采集设备不符，可在左侧手动覆盖后重跑。`,
      analyze_btn: "运行 13 分类混合分析",
      demo_title: "开源示范病例（一键体验）",
      settings_title: "临床工作点与心率规则",
      op_label: "OOF 冻结工作点",
      op_f1: "F1 均衡",
      op_spec90: "特异度 90%",
      op_spec95: "特异度 95%",
      hr_cutoffs: "窦性心率覆写阈值 (bpm)",
      hr_low: "窦缓 <",
      hr_high: "窦速 >",
      rr_override_label: "RR 极差 >160 ms 强制覆写正常结论",
      conclusion_label: "分层混合综合结论",
      hr_metric: "实测心室率",
      rr_metric: "RR 间期极差",
      qc_metric: "信号质控与窗口",
      ecg_title: "标准 12 导联心电图波形（0.05–150 Hz 物理 mV）",
      ecg_sub: "标准 3×4 + II 导联 10 s 长节律条 · 严格 25 mm/s · 10 mm/mV 正方形毫米格（250 Hz 保峰）",
      jump_peak_btn: "定位异常峰值窗",
      jump_peak_fmt: (cls, s, e) => `异常峰值窗 (${cls}: ${s}–${e} s)`,
      view_grid: "12 导联总览",
      view_single: "单导联放大",
      prob_title: "13 分类 Platt 校准概率分布",
      cb_title: "CaseBank Top-10 相似参考病例",
      cb_click_hint: "点击下方任意参考病例行，可弹出与当前心电图的同比例 12 导联波形直观对比图。",
      cb_cmp_btn: "对比波形",
      cb_col_sim: "相似度",
      cb_col_cohort: "来源队列 / 人口学",
      cb_col_labels: "13 分类及伴随域外参考诊断",
      cmp_title: "心电图波形直观对比：当前心电图 vs. CaseBank 参考病例",
      cmp_sub: "统一物理比例 25 mm/s · 10 mm/mV · 0.05–150 Hz · 左侧含 1 mV 定标方波（点击任意导联可同步放大）",
      cmp_query_badge: "当前心电图",
      cmp_ref_badge: (rank) => `CaseBank 第 #${rank} 相似病例`,
      cmp_loading: "正在读取参考病例 12 导联波形…",
      cmp_err: "无法读取该参考病例波形：",
      disclaimer: "仅供科研辅助参考：模型输出、确定性心率规则与 CaseBank 相似病例不能替代临床医师独立判读。",
      ready_prefix: "就绪",
      offline_prefix: "服务离线",
      cb_disabled: "未启用",
      cb_meta_fmt: (k, n, sim) => `Top-${k} · 参考库 ${n} 例 · 平均相似度 ${sim}%`,
      protocol_multi: "机理分层多窗（阵发MAX / 持续MEAN / 正常MIN）+ 逐窗异常抓取",
      protocol_single: "10 秒单窗 + QC-1..4 质控",
      transient_prefix: "单窗一过性异常自动抓取提示：",
      transient_body: (items) =>
        `以下持续性类别在全记录均值聚合下未达总阈值，但已在单个 10 秒时间窗内越过判定阈值，请点击跳转波形复核：${items}`,
      transient_jump: (s, e) => `定位 ${s}–${e} s`,
      single_lead_title: (lead, s, e) => `导联 ${lead}（${s}–${e} s · 10 mm/mV · 轻点返回总览 / 左右拖拉全长）`,
      qc_pass: "质控通过",
      qc_fail: "质控拒诊",
      hr_override_msg: (hr, flags) =>
        `确定性心率后处理规则已触发：实测心室率 ${hr} bpm，已将候选“正常心电图”覆写为 ${flags}，防止单纯窦性异常被误判为正常。`,
      sa_advisory_msg: (rr) =>
        `窦性心律不齐提示：实测 RR 间期极差为 ${rr} ms（>160 ms）。当前为锁定主规则模式（仅提示不覆写正常结论）。`,
      rescue_prefix: "CaseBank 亚阈值防漏诊复核提示：",
      rescue_body: (items) =>
        `以下异常在主分类器当前阈值下未触发，但在 Top-10 最相似历史参考病例中高频出现，建议重点复核波形：${items}。`,
      oos_prefix: "相似参考病例高频伴随域外提示：",
      gt_prefix: "参考标注：",
      windows_fmt: (w, rej, ms) => `${w} 窗有效（拒诊 ${rej}）· ${ms} ms`,
      beats_fmt: (n, lead) => `${n} 个心搏 · 导联 ${lead || "II"}`,
      rr_normal: "节律规则",
      rr_irreg: "超过 160 ms 提示线",
      op_names: { f1: "F1 均衡阈值", spec90: "Spec = 0.90 阈值", spec95: "Spec = 0.95 高特异度阈值" },
      classes: {
        NORM: "正常心电图",
        MI: "心肌梗死",
        STTC: "ST-T 异常",
        LVH: "左心室肥厚",
        LBBB: "左束支阻滞",
        RBBB: "右束支阻滞",
        "1AVB": "一度房室阻滞",
        "2AVB": "二度房室阻滞",
        "3AVB": "三度房室阻滞",
        WPW: "心室预激 (WPW)",
        AFIB_AFL: "房颤 / 房扑",
        PVC: "室性早搏 (PVC)",
        PAC: "房性早搏 (PAC)",
        UNKNOWN: "结果不确定，建议人工复核",
        QC_REJECTED: "波形质控拒诊，禁止自动判读",
      },
    },
    en: {
      brand_sub: "13-Class 12-Lead ECG · HR Rules · CaseBank Retrieval",
      upload_title: "Upload Digital 12-Lead ECG",
      drop_title: "Drop digital ECG files here or click to browse",
      drop_hint: ".npy, .npz, .csv/.tsv, .mat, or WFDB (.hea + .dat)",
      fs_label: "Sampling (Hz, blank=Auto)",
      fs_placeholder: "Auto",
      unit_label: "Amplitude unit",
      unit_auto: "Auto (mV / uV / V)",
      adapt_prefix: "Adaptive ingestion: ",
      adapt_fmt: (fs, unit, actions) =>
        `Resolved ${fs} Hz, raw unit ${unit}${actions ? ` (${actions})` : ""}. Override on the left if device settings differ.`,
      analyze_btn: "Run 13-Class Hybrid Analysis",
      demo_title: "Open-Access Demo ECGs",
      settings_title: "Clinical Rule Settings",
      op_label: "OOF-frozen operating point",
      op_f1: "F1 Balanced",
      op_spec90: "Spec 90%",
      op_spec95: "Spec 95%",
      hr_cutoffs: "Sinus rate override cutoffs (bpm)",
      hr_low: "Brady <",
      hr_high: "Tachy >",
      rr_override_label: "Hard override NORM on RR range >160 ms",
      conclusion_label: "Hierarchical hybrid conclusion",
      hr_metric: "Ventricular rate",
      rr_metric: "RR interval range",
      qc_metric: "Signal QC & Windows",
      ecg_title: "Standard 12-Lead ECG Waveform (0.05–150 Hz, physical mV)",
      ecg_sub: "Standard 3×4 + 10 s Lead II Rhythm Strip · True 25 mm/s · 10 mm/mV Square Grid (250 Hz)",
      jump_peak_btn: "Jump to Peak Window",
      jump_peak_fmt: (cls, s, e) => `Peak Window (${cls}: ${s}–${e} s)`,
      view_grid: "12-Lead Grid",
      view_single: "Lead Zoom",
      prob_title: "13-Class Platt-Calibrated Probabilities",
      cb_title: "CaseBank Top-10 Similar Reference ECGs",
      cb_click_hint: "Click any reference case row below to open a matched-scale 12-lead ECG waveform comparison.",
      cb_cmp_btn: "Compare",
      cb_col_sim: "Sim",
      cb_col_cohort: "Cohort / Demo",
      cb_col_labels: "13-Class & Auditable OOS Labels",
      cmp_title: "Visual ECG Comparison: Current ECG vs. CaseBank Reference",
      cmp_sub: "Matched scale 25 mm/s · 10 mm/mV · 0.05–150 Hz · 1 mV calibration pulse on left (click any lead to zoom)",
      cmp_query_badge: "Current ECG",
      cmp_ref_badge: (rank) => `CaseBank Rank #${rank}`,
      cmp_loading: "Loading 12-lead reference waveform…",
      cmp_err: "Failed to load reference ECG waveform: ",
      disclaimer: "Research decision-support tool only. Model probabilities, deterministic HR rules, and CaseBank neighbors do not replace clinician review.",
      ready_prefix: "Ready",
      offline_prefix: "Offline",
      cb_disabled: "Disabled",
      cb_meta_fmt: (k, n, sim) => `Top-${k} · ${n} pool · Mean Sim ${sim}%`,
      protocol_multi: "Protocol 2 (Max/Mean/Min) + Auto Window Capture",
      protocol_single: "10 s Single-Window + QC-1..4",
      transient_prefix: "Transient single-window anomaly captured: ",
      transient_body: (items) =>
        `Mean-pooled record score remained below cutoff, but >=1 individual 10 s window exceeded threshold: ${items}`,
      transient_jump: (s, e) => `Jump ${s}–${e} s`,
      single_lead_title: (lead, s, e) => `Lead ${lead} (${s}–${e} s · 10 mm/mV · Click to return / Drag to pan)`,
      qc_pass: "QC Pass",
      qc_fail: "QC Rejected",
      hr_override_msg: (hr, flags) =>
        `Deterministic HR post-processing triggered: measured rate ${hr} bpm overrode candidate NORM to ${flags} to prevent sinus-variant false-normal classification.`,
      sa_advisory_msg: (rr) =>
        `Sinus arrhythmia advisory: measured RR range is ${rr} ms (>160 ms). Under the locked primary rule, this is flagged as advisory without overriding NORM.`,
      rescue_prefix: "CaseBank sub-threshold review alert: ",
      rescue_body: (items) =>
        `The following abnormal classes were below the active classifier threshold but appeared frequently among Top-10 nearest reference cases — verify waveform carefully: ${items}.`,
      oos_prefix: "Frequent out-of-scope findings in similar reference cases: ",
      gt_prefix: "Reference annotation: ",
      windows_fmt: (w, rej, ms) => `${w} valid win (${rej} QC rej) · ${ms} ms`,
      beats_fmt: (n, lead) => `${n} beats · Lead ${lead || "II"}`,
      rr_normal: "Regular RR",
      rr_irreg: "Exceeds 160 ms advisory",
      op_names: { f1: "F1 Balanced", spec90: "Spec = 0.90", spec95: "Spec = 0.95" },
      classes: {
        NORM: "Normal ECG",
        MI: "Myocardial infarction",
        STTC: "ST–T change",
        LVH: "LV hypertrophy",
        LBBB: "Left bundle block",
        RBBB: "Right bundle block",
        "1AVB": "1st-degree AV block",
        "2AVB": "2nd-degree AV block",
        "3AVB": "3rd-degree AV block",
        WPW: "Pre-excitation (WPW)",
        AFIB_AFL: "Atrial fib / flutter",
        PVC: "Ventricular ectopy",
        PAC: "Atrial ectopy",
        UNKNOWN: "Indeterminate / review",
        QC_REJECTED: "Signal QC rejected — manual review",
      },
    },
  };

  let lang = localStorage.getItem("cardiohybrid_lang") || "zh";
  let currentOp = "f1";
  let currentDemoId = null;
  let uploadedFiles = [];
  let lastResult = null;
  let sysInfoCache = null;
  let demos = [];
  let viewMode = "grid"; // 'grid' | 'single'
  let zoomedLeadIdx = 1; // default Lead II
  let viewStartSec = 0.0;
  let isDraggingEcg = false;
  let dragMovedPx = 0;
  let dragLastX = 0;
  let cmpMode = "grid"; // 'grid' | 'single'
  let cmpLeadIdx = 1;
  let activeCompareNeighbor = null;
  let activeCompareRefData = null;
  const cbWaveformCache = new Map();

  const $ = (id) => document.getElementById(id);

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function t(key) {
    return I18N[lang][key] || I18N.en[key] || key;
  }

  function applyLanguage() {
    document.documentElement.lang = lang === "zh" ? "zh-CN" : "en";
    $("langZh").classList.toggle("active", lang === "zh");
    $("langEn").classList.toggle("active", lang === "en");
    document.querySelectorAll("[data-i18n]").forEach((el) => {
      const k = el.getAttribute("data-i18n");
      if (I18N[lang][k]) el.textContent = I18N[lang][k];
    });
    $("ecgSubtitle").textContent = t("ecg_sub");
    if ($("fsInput")) $("fsInput").placeholder = t("fs_placeholder");
    if (sysInfoCache) {
      const devLabel = (sysInfoCache.device || "cpu").toUpperCase();
      const cbCount = sysInfoCache.casebank?.reference_pool_size?.toLocaleString() || "0";
      $("sysStatusText").textContent = `${t("ready_prefix")} · ${devLabel} · CaseBank ${cbCount}`;
    }
    renderDemoList();
    if (lastResult) renderResult(lastResult);
    if ($("cbCompareModal").classList.contains("show") && activeCompareNeighbor && activeCompareRefData) {
      renderCompareModal();
    }
  }

  function setLoading(flag) {
    $("loadingOverlay").classList.toggle("show", flag);
  }

  function getRuleParams() {
    return {
      operating_point: currentOp,
      hr_low: parseFloat($("hrLow").value) || 60.0,
      hr_high: parseFloat($("hrHigh").value) || 100.0,
      rr_thresh_ms: 160.0,
      rr_hard_override: $("rrHardToggle").checked,
      top_k: 10,
    };
  }

  async function loadSystemAndDemos() {
    try {
      const [sysRes, demoRes] = await Promise.all([
        fetch("/api/system_info").then((r) => r.json()),
        fetch("/api/demo_samples").then((r) => r.json()),
      ]);
      sysInfoCache = sysRes;
      const devLabel = (sysRes.device || "cpu").toUpperCase();
      const cbCount = sysRes.casebank?.reference_pool_size?.toLocaleString() || "0";
      $("sysStatusText").textContent = `${t("ready_prefix")} · ${devLabel} · CaseBank ${cbCount}`;
      demos = demoRes.samples || [];
      renderDemoList();
      if (demos.length > 0) {
        await runDemo(demos[0].demo_id);
      }
    } catch (err) {
      $("sysStatusText").textContent = `${t("offline_prefix")}: ${err.message}`;
    }
  }

  function renderDemoList() {
    const box = $("demoList");
    box.innerHTML = "";
    demos.forEach((d) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "demo-item" + (d.demo_id === currentDemoId ? " active" : "");
      const title = lang === "zh" ? d.title_zh : d.title_en;
      const lbls = (d.gt_labels || []).join(" · ");
      btn.innerHTML = `<span class="demo-item-title">${escapeHtml(title)}</span><span class="demo-item-sub">${escapeHtml(d.record_id)} · ${escapeHtml(lbls)}</span>`;
      btn.addEventListener("click", () => runDemo(d.demo_id));
      box.appendChild(btn);
    });
  }

  async function runDemo(demoId) {
    currentDemoId = demoId;
    uploadedFiles = [];
    $("selectedFiles").textContent = "";
    $("analyzeBtn").disabled = true;
    renderDemoList();
    setLoading(true);
    try {
      const res = await fetch("/api/infer_demo", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ demo_id: demoId, ...getRuleParams() }),
      });
      if (!res.ok) throw new Error(await res.text());
      lastResult = await res.json();
      renderResult(lastResult);
    } catch (err) {
      alert(err.message);
    } finally {
      setLoading(false);
    }
  }

  async function runUpload() {
    if (!uploadedFiles.length) return;
    currentDemoId = null;
    renderDemoList();
    setLoading(true);
    try {
      const fd = new FormData();
      uploadedFiles.forEach((f) => fd.append("files", f));
      fd.append("fs_hz", ($("fsInput").value || "").trim() || "auto");
      fd.append("unit", $("unitSelect").value || "auto");
      const rp = getRuleParams();
      fd.append("operating_point", rp.operating_point);
      fd.append("hr_low", String(rp.hr_low));
      fd.append("hr_high", String(rp.hr_high));
      fd.append("rr_thresh_ms", String(rp.rr_thresh_ms));
      fd.append("rr_hard_override", String(rp.rr_hard_override));
      fd.append("top_k", String(rp.top_k));

      const res = await fetch("/api/infer_upload", { method: "POST", body: fd });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: res.statusText }));
        throw new Error(typeof err.detail === "string" ? err.detail : JSON.stringify(err.detail));
      }
      lastResult = await res.json();
      renderResult(lastResult);
    } catch (err) {
      alert(err.message);
    } finally {
      setLoading(false);
    }
  }

  function renderResult(data) {
    // 1. Top Conclusion & Metrics
    const labelsText = (lang === "zh" ? data.final_labels_zh : data.final_labels_en).join(lang === "zh" ? "、" : " · ");
    const diagMain = $("diagMain");
    diagMain.textContent = labelsText || "—";
    diagMain.className = "diag-main";
    if (data.hr_module?.norm_overridden_by_hr) {
      diagMain.classList.add("is-override");
    } else if (data.final_labels?.length === 1 && data.final_labels[0] === "NORM") {
      diagMain.classList.add("is-normal");
    } else if (!data.uncertain) {
      diagMain.classList.add("is-abnormal");
    }

    const opName = I18N[lang].op_names[data.operating_point] || data.operating_point;
    let subParts = [`${data.record_id}`, opName];
    if (data.gt_labels && data.gt_labels.length) {
      subParts.push(`${t("gt_prefix")}${data.gt_labels.join(", ")}`);
    }
    $("diagSub").textContent = subParts.join(" · ");

    const hr = data.hr_module || {};
    $("hrVal").textContent = hr.valid && hr.hr_bpm !== null ? `${hr.hr_bpm} bpm` : "N/A";
    $("hrNote").textContent = hr.valid ? t("beats_fmt")(hr.n_beats, hr.used_lead) : "—";

    const rrCutoff = Number(hr.rr_thresh_ms || 160);
    $("rrVal").textContent = hr.valid && hr.rr_range_ms !== null ? `${hr.rr_range_ms} ms` : "N/A";
    $("rrNote").textContent = hr.valid && hr.rr_range_ms > rrCutoff ? t("rr_irreg") : t("rr_normal");

    const qc = data.qc || {};
    const sm = data.signal_meta || {};
    $("qcVal").textContent = qc.passed ? t("qc_pass") : `${t("qc_fail")} (${qc.code})`;
    $("qcVal").style.color = qc.passed ? "var(--ok)" : "var(--danger)";
    $("qcNote").textContent = t("windows_fmt")(sm.windows_evaluated || 1, sm.windows_qc_rejected || 0, data.elapsed_ms);

    // Contextual HR / QC notices
    const hrNotice = $("hrNotice");
    if (hr.norm_overridden_by_hr) {
      const ftxt = (lang === "zh" ? hr.sinus_flags_zh : hr.sinus_flags_en).join(lang === "zh" ? "、" : ", ");
      hrNotice.textContent = t("hr_override_msg")(hr.hr_bpm, ftxt);
      hrNotice.className = "notice-strip warn show";
    } else if (hr.sa_advisory_only) {
      hrNotice.textContent = t("sa_advisory_msg")(hr.rr_range_ms);
      hrNotice.className = "notice-strip info show";
    } else {
      hrNotice.className = "notice-strip";
    }

    const transientNotice = $("transientNotice");
    const tAlerts = sm.transient_window_alerts || [];
    if (tAlerts.length > 0) {
      const desc = tAlerts
        .map((a) => {
          const name = lang === "zh" ? a.name_zh : a.name_en;
          return `${a.class} (${name}: ${a.best_window_start_s}–${a.best_window_end_s} s, peak ${(a.peak_prob * 100).toFixed(1)}% / mean ${(a.mean_prob * 100).toFixed(1)}%)`;
        })
        .join(lang === "zh" ? "；" : "; ");
      const btns = tAlerts
        .map((a) => `<button type="button" class="notice-jump-btn" data-jump-sec="${a.best_window_start_s}">${escapeHtml(a.class)}: ${escapeHtml(t("transient_jump")(a.best_window_start_s, a.best_window_end_s))}</button>`)
        .join("");
      transientNotice.innerHTML = `<strong>${escapeHtml(t("transient_prefix"))}</strong>${escapeHtml(t("transient_body")(desc))}${btns}`;
      transientNotice.querySelectorAll(".notice-jump-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          setViewStartSec(parseFloat(btn.getAttribute("data-jump-sec")) || 0);
        });
      });
      transientNotice.className = "notice-strip warn show";
    } else {
      transientNotice.className = "notice-strip";
    }

    const qcNotice = $("qcNotice");
    if (!qc.passed) {
      qcNotice.textContent = lang === "zh" ? qc.reason_zh : qc.reason_en;
      qcNotice.className = "notice-strip danger show";
    } else {
      qcNotice.className = "notice-strip";
    }

    const adaptNotice = $("adaptNotice");
    const adapt = sm.adaptation;
    if (adapt) {
      const acts = (lang === "zh" ? adapt.actions_zh : adapt.actions_en) || [];
      adaptNotice.innerHTML = `<strong>${escapeHtml(t("adapt_prefix"))}</strong>${escapeHtml(
        t("adapt_fmt")(adapt.resolved_fs_hz, adapt.resolved_unit, acts.join(lang === "zh" ? "、" : "; "))
      )}`;
      adaptNotice.className = "notice-strip info show";
    } else {
      adaptNotice.className = "notice-strip";
    }

    // 2. 13-Class Probability Bars
    const rescueSet = new Set((data.casebank?.rescue_alerts || []).map((a) => a.class));
    const probList = $("probList");
    probList.innerHTML = "";
    const protoText = (sm.windows_evaluated || 0) > 1 ? t("protocol_multi") : t("protocol_single");
    $("probMeta").textContent = `${opName} · ${protoText}`;

    (data.classes || []).forEach((c) => {
      const p = data.probabilities[c] ?? 0;
      const thr = data.thresholds[c] ?? 0.5;
      const trig = Boolean(data.triggered[c]);
      const isRescue = rescueSet.has(c);

      const row = document.createElement("div");
      row.className = "prob-row";

      const cname = I18N[lang].classes[c] || c;
      const fillCls = trig ? (c === "NORM" ? "prob-fill triggered-norm" : "prob-fill triggered") : isRescue ? "prob-fill rescue-hint" : "prob-fill";
      const valCls = trig ? (c === "NORM" ? "prob-val triggered-norm" : "prob-val triggered") : "prob-val";

      row.innerHTML = `
        <div class="prob-name" title="${c} — ${cname} (thr ${(thr * 100).toFixed(1)}%)">
          <strong>${c}</strong> · ${cname}
        </div>
        <div class="prob-track" title="Prob ${(p * 100).toFixed(2)}% | Threshold ${(thr * 100).toFixed(2)}%">
          <div class="${fillCls}" style="width: ${Math.min(100, Math.max(0.8, p * 100)).toFixed(2)}%"></div>
          <div class="prob-thr-tick" style="left: ${Math.min(99, Math.max(1, thr * 100)).toFixed(2)}%"></div>
        </div>
        <div class="${valCls}">${(p * 100).toFixed(1)}%</div>
      `;
      probList.appendChild(row);
    });

    // 3. CaseBank Top-10 Panel
    const cb = data.casebank || {};
    $("cbMeta").textContent = cb.enabled
      ? t("cb_meta_fmt")(cb.top_k, (cb.reference_pool_size || 0).toLocaleString(), ((cb.mean_top_similarity || 0) * 100).toFixed(1))
      : t("cb_disabled");

    const rescueNotice = $("rescueNotice");
    if (cb.rescue_alerts && cb.rescue_alerts.length > 0) {
      const items = cb.rescue_alerts
        .map((a) => `${a.class} (${lang === "zh" ? a.name_zh : a.name_en}, ${a.neighbor_hits}/${a.top_k})`)
        .join(lang === "zh" ? "、" : "; ");
      rescueNotice.innerHTML = `<strong>${escapeHtml(t("rescue_prefix"))}</strong>${escapeHtml(t("rescue_body")(items))}`;
      rescueNotice.className = "notice-strip warn show";
    } else {
      rescueNotice.className = "notice-strip";
    }

    const oosNotice = $("oosNotice");
    if (cb.oos_summary && cb.oos_summary.length > 0) {
      const items = cb.oos_summary
        .map((o) => `${lang === "zh" ? o.name_zh : o.name_en} (${o.hits}/${cb.top_k})`)
        .join(lang === "zh" ? "、" : "; ");
      oosNotice.innerHTML = `<strong>${escapeHtml(t("oos_prefix"))}</strong>${escapeHtml(items)}`;
      oosNotice.className = "notice-strip info show";
    } else {
      oosNotice.className = "notice-strip";
    }

    const tbody = $("cbTableBody");
    tbody.innerHTML = "";
    (cb.neighbors || []).forEach((nb) => {
      const tr = document.createElement("tr");
      tr.className = "cb-row-clickable";
      if (activeCompareNeighbor && activeCompareNeighbor.pool_idx === nb.pool_idx) {
        tr.classList.add("selected");
      }
      const lbls = (lang === "zh" ? nb.labels_zh : nb.labels_en).join(", ") || nb.labels.join(", ");
      const oos = (lang === "zh" ? nb.oos_zh : nb.oos_en).join(", ");
      const demoStr = `${nb.cohort}${nb.age != null ? ` · ${nb.age}y` : ""}${nb.gender && nb.gender !== "U" ? ` · ${nb.gender}` : ""}`;
      tr.innerHTML = `
        <td>${nb.rank}</td>
        <td class="cb-sim">${(nb.similarity * 100).toFixed(1)}%</td>
        <td>${escapeHtml(demoStr)}</td>
        <td>
          <div>${escapeHtml(lbls)}<span class="cb-cmp-pill">${escapeHtml(t("cb_cmp_btn"))}</span></div>
          ${oos ? `<div class="cb-oos">+ ${escapeHtml(oos)}</div>` : ""}
        </td>
      `;
      tr.addEventListener("click", () => openCaseBankCompare(nb, tr));
      tbody.appendChild(tr);
    });

    // 4. Render 12-Lead ECG Canvas (default to peak window on long abnormal strips, pan across full length)
    const wf = data.waveform || {};
    const totalDur = Number(wf.duration_s || 10.0);
    const maxStart = Math.max(0, totalDur - 10.0);
    viewStartSec = Math.min(maxStart, Math.max(0, Number(wf.default_start_s || 0)));
    updatePanBarUI();
    renderECGToCanvas($("ecgCanvas"), wf, { mode: viewMode, leadIdx: zoomedLeadIdx, startSec: viewStartSec });
  }

  function updatePanBarUI() {
    const bar = $("ecgPanBar");
    const canvas = $("ecgCanvas");
    const wf = lastResult?.waveform;
    const totalDur = Number(wf?.duration_s || 10.0);
    const maxStart = Math.max(0, totalDur - 10.0);

    if (maxStart > 0.05) {
      bar.classList.add("show");
      canvas.classList.add("can-pan");
      const slider = $("ecgPanSlider");
      slider.max = maxStart.toFixed(2);
      slider.value = viewStartSec.toFixed(2);
      const endSec = Math.min(totalDur, viewStartSec + 10.0);
      $("ecgPanRange").textContent = `${viewStartSec.toFixed(1)} s – ${endSec.toFixed(1)} s / ${totalDur.toFixed(1)} s`;

      const pk = lastResult?.signal_meta?.peak_window;
      const jumpBtn = $("jumpPeakBtn");
      if (pk) {
        jumpBtn.style.display = "inline-block";
        jumpBtn.textContent = t("jump_peak_fmt")(pk.top_abnormal_class, pk.start_s, pk.end_s);
      } else {
        jumpBtn.style.display = "none";
      }
    } else {
      bar.classList.remove("show");
      canvas.classList.remove("can-pan");
    }
  }

  function setViewStartSec(sec) {
    const wf = lastResult?.waveform;
    if (!wf) return;
    const totalDur = Number(wf.duration_s || 10.0);
    const maxStart = Math.max(0, totalDur - 10.0);
    viewStartSec = Math.min(maxStart, Math.max(0, sec));
    updatePanBarUI();
    renderECGToCanvas($("ecgCanvas"), wf, { mode: viewMode, leadIdx: zoomedLeadIdx, startSec: viewStartSec });
  }

  async function openCaseBankCompare(nb, trEl) {
    if (!lastResult || !lastResult.waveform) return;
    $("cbTableBody").querySelectorAll("tr").forEach((r) => r.classList.remove("selected"));
    if (trEl) trEl.classList.add("selected");

    activeCompareNeighbor = nb;
    const modal = $("cbCompareModal");
    modal.classList.add("show");
    $("cmpRefBadge").textContent = t("cmp_ref_badge")(nb.rank);
    $("cmpRefMeta").textContent = t("cmp_loading");

    // Immediately draw the current ECG while fetching the reference waveform
    renderCompareQueryHeader();
    renderECGToCanvas($("cmpQueryCanvas"), lastResult.waveform, { mode: cmpMode, leadIdx: cmpLeadIdx, startSec: viewStartSec });

    try {
      let refData = cbWaveformCache.get(nb.pool_idx);
      if (!refData) {
        const res = await fetch(`/api/casebank_waveform/${nb.pool_idx}`);
        if (!res.ok) throw new Error(await res.text());
        refData = await res.json();
        cbWaveformCache.set(nb.pool_idx, refData);
      }
      activeCompareRefData = refData;
      renderCompareModal();
    } catch (err) {
      $("cmpRefMeta").textContent = `${t("cmp_err")}${err.message}`;
    }
  }

  function renderCompareQueryHeader() {
    if (!lastResult) return;
    const labelsText = (lang === "zh" ? lastResult.final_labels_zh : lastResult.final_labels_en).join(lang === "zh" ? "、" : " · ");
    const hr = lastResult.hr_module || {};
    const hrStr = hr.valid && hr.hr_bpm !== null ? `${hr.hr_bpm} bpm` : "HR N/A";
    $("cmpQueryMeta").textContent = `${lastResult.record_id} · ${labelsText || "—"} · ${hrStr}`;
  }

  function renderCompareModal() {
    if (!lastResult || !activeCompareNeighbor || !activeCompareRefData) return;
    $("cmpModalTitle").textContent = t("cmp_title");
    $("cmpModalSub").textContent = t("cmp_sub");
    $("cmpRefBadge").textContent = t("cmp_ref_badge")(activeCompareNeighbor.rank);
    renderCompareQueryHeader();

    const ref = activeCompareRefData;
    const lbls = (lang === "zh" ? ref.labels_zh : ref.labels_en).join(lang === "zh" ? "、" : " · ") || (ref.labels || []).join(", ");
    const oos = (lang === "zh" ? ref.oos_zh : ref.oos_en).join(lang === "zh" ? "、" : ", ");
    const demoStr = `${ref.cohort} (${ref.record_id})${ref.age != null ? ` · ${ref.age}y` : ""}${ref.gender && ref.gender !== "U" ? ` · ${ref.gender}` : ""}`;
    const simStr = `${(activeCompareNeighbor.similarity * 100).toFixed(1)}%`;
    $("cmpRefMeta").textContent = `${t("cb_col_sim")} ${simStr} · ${demoStr} · ${lbls}${oos ? ` (+ ${oos})` : ""}`;

    $("cmpLeadSelect").value = String(cmpLeadIdx);
    $("cmpLeadSelect").style.display = cmpMode === "single" ? "inline-block" : "none";
    $("cmpViewGroup").querySelectorAll("button").forEach((b) => {
      b.classList.toggle("active", b.getAttribute("data-mode") === cmpMode);
    });

    renderECGToCanvas($("cmpQueryCanvas"), lastResult.waveform, { mode: cmpMode, leadIdx: cmpLeadIdx, startSec: viewStartSec });
    renderECGToCanvas($("cmpRefCanvas"), ref.waveform, { mode: cmpMode, leadIdx: cmpLeadIdx, startSec: 0 });
  }

  function closeCaseBankCompare() {
    $("cbCompareModal").classList.remove("show");
  }

  function renderECGToCanvas(canvas, wf, opts = {}) {
    if (!canvas || !wf || !wf.signals_mv) return;
    const mode = opts.mode || "grid";
    const leadIdx = typeof opts.leadIdx === "number" ? opts.leadIdx : 1;
    const fsPreview = Number(wf.fs_preview_hz || 250);
    const winPts = Math.round(10.0 * fsPreview);
    const totalPts = wf.signals_mv[0]?.length || 0;
    const startSec = Math.max(0, Number(opts.startSec || 0));
    const maxStartIdx = Math.max(0, totalPts - winPts);
    const startOffsetIdx = Math.min(maxStartIdx, Math.round(startSec * fsPreview));
    const effStartS = (startOffsetIdx / fsPreview).toFixed(1);
    const effEndS = (Math.min(totalPts, startOffsetIdx + winPts) / fsPreview).toFixed(1);

    // True square 1 mm x 1 mm clinical ECG paper geometry:
    // Total width = 52 major squares (2 major cal-pulse margin + 50 major = 250 mm = 10.0 s @ 25 mm/s)
    // Vertical gain = 2 major squares per 1.0 mV (10 mm/mV)
    const dpr = window.devicePixelRatio || 1;
    const parentW = canvas.parentElement?.getBoundingClientRect().width || canvas.getBoundingClientRect().width || 960;
    const W = Math.max(624, Math.floor(parentW));
    const totalMajorX = 52; // 260 minor (1 mm) squares
    const major = W / totalMajorX;
    const minor = major / 5.0;
    const scaleY = major * 2.0; // Strictly 10 mm / mV

    // 3x4 + 1 Rhythm strip = 4 rows * 6 major + 2 major margins = 26 major squares tall
    // Single-lead zoom = 12 major squares tall
    const totalMajorY = mode === "single" ? 12 : 26;
    const H = Math.round(totalMajorY * major);

    canvas.style.height = `${H}px`;
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(H * dpr);

    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Clinical ECG thermal paper background
    ctx.fillStyle = "#fff9fa";
    ctx.fillRect(0, 0, W, H);

    // 1 mm minor pink grid
    ctx.lineWidth = 0.55;
    ctx.strokeStyle = "#f9dee0";
    ctx.beginPath();
    for (let i = 0; i <= totalMajorX * 5; i++) {
      const x = i * minor;
      ctx.moveTo(x, 0);
      ctx.lineTo(x, H);
    }
    for (let j = 0; j <= totalMajorY * 5; j++) {
      const y = j * minor;
      ctx.moveTo(0, y);
      ctx.lineTo(W, y);
    }
    ctx.stroke();

    // 5 mm major pink grid
    ctx.lineWidth = 0.95;
    ctx.strokeStyle = "#eeaeb3";
    ctx.beginPath();
    for (let i = 0; i <= totalMajorX; i++) {
      const x = i * major;
      ctx.moveTo(x, 0);
      ctx.lineTo(x, H);
    }
    for (let j = 0; j <= totalMajorY; j++) {
      const y = j * major;
      ctx.moveTo(0, y);
      ctx.lineTo(W, y);
    }
    ctx.stroke();

    const leads = wf.leads;
    const sigs = wf.signals_mv;
    const traceX0 = 2.0 * major; // Exactly 2 major squares from left edge
    const traceW = 50.0 * major; // Exactly 50 major squares = 250 mm = 10.0 s @ 25 mm/s

    // Standard 1 mV (2 major = 10 mm) x 0.2 s (1 major = 5 mm) calibration pulse
    function drawCalPulse(yBase) {
      const x0 = 0.25 * major;
      ctx.strokeStyle = "#111827";
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      ctx.moveTo(x0, yBase);
      ctx.lineTo(x0 + 0.25 * major, yBase);
      ctx.lineTo(x0 + 0.25 * major, yBase - scaleY);
      ctx.lineTo(x0 + 1.25 * major, yBase - scaleY);
      ctx.lineTo(x0 + 1.25 * major, yBase);
      ctx.lineTo(x0 + 1.50 * major, yBase);
      ctx.stroke();
    }

    // Standard bottom-right paper specification stamp
    function drawPaperStamp() {
      const stamp = `25 mm/s · 10 mm/mV · 0.05–150 Hz · ${fsPreview} Hz · ${effStartS}–${effEndS} s`;
      ctx.fillStyle = "#475569";
      ctx.font = "500 11px -apple-system, BlinkMacSystemFont, 'Segoe UI', 'PingFang SC', 'Microsoft YaHei', sans-serif";
      const tw = ctx.measureText(stamp).width;
      ctx.fillText(stamp, W - tw - 8, H - 6);
    }

    if (mode === "single") {
      const fullS = sigs[leadIdx] || sigs[1];
      const s = fullS.slice(startOffsetIdx, Math.min(fullS.length, startOffsetIdx + winPts));
      const midY = 6.5 * major;

      ctx.fillStyle = "#0f172a";
      ctx.font = "600 13px -apple-system, BlinkMacSystemFont, 'Segoe UI', 'PingFang SC', 'Microsoft YaHei', sans-serif";
      ctx.fillText(t("single_lead_title")(leads[leadIdx], effStartS, effEndS), traceX0 + 4, 1.1 * major);

      drawCalPulse(midY);

      ctx.strokeStyle = "#111827";
      ctx.lineWidth = 1.4;
      ctx.lineJoin = "round";
      ctx.beginPath();
      const denom = Math.max(1, winPts - 1);
      for (let i = 0; i < s.length; i++) {
        const x = traceX0 + (i / denom) * traceW;
        const y = midY - s[i] * scaleY;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
      drawPaperStamp();
      return;
    }

    // Hospital Standard 3x4 (2.5 s per column = 12.5 major squares) + 10 s Lead II Rhythm Strip (Row 4)
    const layoutIdx = [
      [0, 3, 6, 9],   // Row 0: I, aVR, V1, V4
      [1, 4, 7, 10],  // Row 1: II, aVL, V2, V5
      [2, 5, 8, 11],  // Row 2: III, aVF, V3, V6
    ];
    const rowStepMajor = 6.0;
    const colW = traceW / 4.0; // Exactly 12.5 major squares = 62.5 mm = 2.5 s
    const segPts = Math.floor(winPts / 4);

    for (let r = 0; r < 3; r++) {
      const yMid = (1.0 + r * rowStepMajor + 3.2) * major;
      drawCalPulse(yMid);

      for (let c = 0; c < 4; c++) {
        const lIdx = layoutIdx[r][c];
        const fullS = sigs[lIdx];
        const s = fullS.slice(startOffsetIdx, Math.min(fullS.length, startOffsetIdx + winPts));
        const startI = c * segPts;
        const endI = Math.min(s.length, startI + segPts);
        const colX0 = traceX0 + c * colW;

        // Vertical lead-switch tick mark at 2.5 s, 5.0 s, 7.5 s boundaries
        if (c > 0) {
          ctx.strokeStyle = "#475569";
          ctx.lineWidth = 1.1;
          ctx.beginPath();
          ctx.moveTo(colX0, yMid - 0.85 * major);
          ctx.lineTo(colX0, yMid + 0.85 * major);
          ctx.stroke();
        }

        // Crisp clinical lead label
        ctx.fillStyle = "#0f172a";
        ctx.font = "600 12px -apple-system, BlinkMacSystemFont, 'Segoe UI', 'PingFang SC', 'Microsoft YaHei', sans-serif";
        ctx.fillText(leads[lIdx], colX0 + 5, (1.0 + r * rowStepMajor + 0.95) * major);

        // Waveform trace mapped strictly to 25 mm/s horizontal and 10 mm/mV vertical
        ctx.strokeStyle = "#111827";
        ctx.lineWidth = 1.18;
        ctx.lineJoin = "round";
        ctx.beginPath();
        const denom = Math.max(1, segPts - 1);
        for (let i = startI; i < endI; i++) {
          const x = colX0 + ((i - startI) / denom) * colW;
          const y = yMid - s[i] * scaleY;
          if (i === startI) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
      }
    }

    // Row 3 (Bottom): Full 10.0 s Continuous Lead II Rhythm Strip
    const rhythmYMid = (1.0 + 3 * rowStepMajor + 3.2) * major;
    drawCalPulse(rhythmYMid);

    ctx.fillStyle = "#1a73e8";
    ctx.font = "600 12px -apple-system, BlinkMacSystemFont, 'Segoe UI', 'PingFang SC', 'Microsoft YaHei', sans-serif";
    ctx.fillText(lang === "zh" ? "II（10 秒长节律导联）" : "II (10 s Rhythm Strip)", traceX0 + 5, (1.0 + 3 * rowStepMajor + 0.95) * major);

    const fullII = sigs[1] || sigs[0];
    const sII = fullII.slice(startOffsetIdx, Math.min(fullII.length, startOffsetIdx + winPts));
    ctx.strokeStyle = "#111827";
    ctx.lineWidth = 1.18;
    ctx.lineJoin = "round";
    ctx.beginPath();
    const denomFull = Math.max(1, winPts - 1);
    for (let i = 0; i < sII.length; i++) {
      const x = traceX0 + (i / denomFull) * traceW;
      const y = rhythmYMid - sII[i] * scaleY;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    drawPaperStamp();
  }

  // Event Bindings
  $("langZh").addEventListener("click", () => {
    lang = "zh";
    localStorage.setItem("cardiohybrid_lang", lang);
    applyLanguage();
  });
  $("langEn").addEventListener("click", () => {
    lang = "en";
    localStorage.setItem("cardiohybrid_lang", lang);
    applyLanguage();
  });

  $("opGroup").querySelectorAll("button").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("opGroup").querySelectorAll("button").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      currentOp = btn.getAttribute("data-op");
      if (currentDemoId) runDemo(currentDemoId);
      else if (uploadedFiles.length) runUpload();
    });
  });

  ["hrLow", "hrHigh", "rrHardToggle"].forEach((id) => {
    $(id).addEventListener("change", () => {
      if (currentDemoId) runDemo(currentDemoId);
      else if (uploadedFiles.length) runUpload();
    });
  });

  $("leadViewGroup").querySelectorAll("button").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("leadViewGroup").querySelectorAll("button").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      viewMode = btn.getAttribute("data-view");
      if (lastResult) renderECGToCanvas($("ecgCanvas"), lastResult.waveform, { mode: viewMode, leadIdx: zoomedLeadIdx, startSec: viewStartSec });
    });
  });

  // Full-length horizontal drag-pan (mouse + touch) + click-to-zoom disambiguation
  const ecgCanvasEl = $("ecgCanvas");
  ecgCanvasEl.addEventListener("pointerdown", (ev) => {
    if (!lastResult) return;
    isDraggingEcg = true;
    dragMovedPx = 0;
    dragLastX = ev.clientX;
    ecgCanvasEl.setPointerCapture(ev.pointerId);
    if (Number(lastResult.waveform?.duration_s || 10) > 10.05) {
      ecgCanvasEl.classList.add("dragging");
    }
  });

  ecgCanvasEl.addEventListener("pointermove", (ev) => {
    if (!isDraggingEcg || !lastResult) return;
    const dx = ev.clientX - dragLastX;
    dragLastX = ev.clientX;
    dragMovedPx += Math.abs(dx);
    const totalDur = Number(lastResult.waveform?.duration_s || 10.0);
    if (totalDur > 10.05) {
      const rect = ecgCanvasEl.getBoundingClientRect();
      const secPerPx = 10.0 / Math.max(200, rect.width);
      setViewStartSec(viewStartSec - dx * secPerPx);
    }
  });

  function endEcgDrag(ev) {
    if (!isDraggingEcg) return;
    isDraggingEcg = false;
    ecgCanvasEl.classList.remove("dragging");
    try {
      ecgCanvasEl.releasePointerCapture(ev.pointerId);
    } catch (_) {}
  }
  ecgCanvasEl.addEventListener("pointerup", endEcgDrag);
  ecgCanvasEl.addEventListener("pointercancel", endEcgDrag);

  ecgCanvasEl.addEventListener("wheel", (ev) => {
    if (!lastResult) return;
    const totalDur = Number(lastResult.waveform?.duration_s || 10.0);
    if (totalDur <= 10.05) return;
    if (Math.abs(ev.deltaX) > 0 || ev.shiftKey) {
      ev.preventDefault();
      const delta = Math.abs(ev.deltaX) > 0 ? ev.deltaX : ev.deltaY;
      setViewStartSec(viewStartSec + (delta > 0 ? 1.0 : -1.0));
    }
  }, { passive: false });

  $("ecgPanSlider").addEventListener("input", (ev) => {
    setViewStartSec(parseFloat(ev.target.value) || 0);
  });

  $("jumpPeakBtn").addEventListener("click", () => {
    const pk = lastResult?.signal_meta?.peak_window;
    if (pk) setViewStartSec(Number(pk.start_s || 0));
  });

  ecgCanvasEl.addEventListener("click", (ev) => {
    if (!lastResult || dragMovedPx >= 6) return;
    if (viewMode === "single") {
      viewMode = "grid";
    } else {
      const rect = ecgCanvasEl.getBoundingClientRect();
      const relX = Math.max(0, (ev.clientX - rect.left) / rect.width);
      const relY = Math.max(0, (ev.clientY - rect.top) / rect.height);
      const col = Math.min(3, Math.max(0, Math.floor(((relX - 2 / 52) / (50 / 52)) * 4)));
      const row = Math.min(3, Math.max(0, Math.floor(((relY - 1 / 26) / (24 / 26)) * 4)));
      const layoutIdx = [
        [0, 3, 6, 9],
        [1, 4, 7, 10],
        [2, 5, 8, 11],
      ];
      zoomedLeadIdx = row >= 3 ? 1 : layoutIdx[row][col]; // Row 3 is Lead II rhythm strip
      viewMode = "single";
    }
    $("leadViewGroup").querySelectorAll("button").forEach((b) => {
      b.classList.toggle("active", b.getAttribute("data-view") === viewMode);
    });
    renderECGToCanvas(ecgCanvasEl, lastResult.waveform, { mode: viewMode, leadIdx: zoomedLeadIdx, startSec: viewStartSec });
  });

  // CaseBank Comparison Modal Bindings
  $("cmpCloseBtn").addEventListener("click", closeCaseBankCompare);
  $("cmpBackdrop").addEventListener("click", closeCaseBankCompare);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && $("cbCompareModal").classList.contains("show")) {
      closeCaseBankCompare();
    }
  });

  $("cmpViewGroup").querySelectorAll("button").forEach((btn) => {
    btn.addEventListener("click", () => {
      cmpMode = btn.getAttribute("data-mode");
      renderCompareModal();
    });
  });

  $("cmpLeadSelect").addEventListener("change", (e) => {
    cmpLeadIdx = parseInt(e.target.value, 10) || 0;
    renderCompareModal();
  });

  ["cmpQueryCanvas", "cmpRefCanvas"].forEach((cid) => {
    $(cid).addEventListener("click", (ev) => {
      if (!activeCompareRefData) return;
      if (cmpMode === "single") {
        cmpMode = "grid";
      } else {
        const rect = $(cid).getBoundingClientRect();
        const relX = Math.max(0, (ev.clientX - rect.left) / rect.width);
        const relY = Math.max(0, (ev.clientY - rect.top) / rect.height);
        const col = Math.min(3, Math.max(0, Math.floor(((relX - 2 / 52) / (50 / 52)) * 4)));
        const row = Math.min(3, Math.max(0, Math.floor(((relY - 1 / 26) / (24 / 26)) * 4)));
        const layoutIdx = [
          [0, 3, 6, 9],
          [1, 4, 7, 10],
          [2, 5, 8, 11],
        ];
        cmpLeadIdx = row >= 3 ? 1 : layoutIdx[row][col];
        cmpMode = "single";
      }
      renderCompareModal();
    });
  });

  // File Dropzone
  const dz = $("dropzone");
  const fi = $("fileInput");
  dz.addEventListener("click", () => fi.click());
  dz.addEventListener("dragover", (e) => {
    e.preventDefault();
    dz.classList.add("dragover");
  });
  dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
  dz.addEventListener("drop", (e) => {
    e.preventDefault();
    dz.classList.remove("dragover");
    handleFileSelect(e.dataTransfer.files);
  });
  fi.addEventListener("change", (e) => handleFileSelect(e.target.files));

  function handleFileSelect(fileList) {
    uploadedFiles = Array.from(fileList || []);
    $("selectedFiles").textContent = uploadedFiles.map((f) => f.name).join(" + ");
    $("analyzeBtn").disabled = uploadedFiles.length === 0;
  }

  $("analyzeBtn").addEventListener("click", runUpload);
  window.addEventListener("resize", () => {
    if (lastResult) renderECGToCanvas($("ecgCanvas"), lastResult.waveform, { mode: viewMode, leadIdx: zoomedLeadIdx, startSec: viewStartSec });
    if ($("cbCompareModal").classList.contains("show") && activeCompareRefData) {
      renderCompareModal();
    }
  });

  applyLanguage();
  loadSystemAndDemos();
})();
