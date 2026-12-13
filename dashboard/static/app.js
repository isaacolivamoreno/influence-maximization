(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const M = {
    ip: { name: "Knapsack IP", color: "#d9534f" },
    greedy: { name: "Budget-aware greedy", color: "#42b72a" },
    degree: { name: "Most friends first", color: "#f0883e" },
  };
  const ORDER = ["ip", "greedy", "degree"];
  const TIER = [
    { k: "top", name: "Top 10%", color: "#29487d" },
    { k: "mid", name: "Next 30%", color: "#8b9dc3" },
    { k: "low", name: "Remaining 60%", color: "#e2c822" },
  ];
  const fmt = (v, d = 1) => Number(v).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
  const usd = (v) => "$" + Number(v).toLocaleString("en-US", { maximumFractionDigits: 0 });

  const state = { nets: [], layout: null, result: null, method: "ip", hover: -1, req: 0, timer: null, dotTimer: null };

  // ---------- controls ----------
  const pair = (rangeId, numId, min, max) => {
    const r = $(rangeId), n = $(numId);
    r.addEventListener("input", () => { n.value = r.value; });
    n.addEventListener("change", () => {
      let v = Math.round(Number(n.value) || min);
      v = Math.min(max, Math.max(min, v));
      n.value = v; r.value = v;
    });
  };
  pair("budget", "budget-n", 100, 2500);
  pair("cap", "cap-n", 1, 15);
  $("nocap").addEventListener("change", () => {
    const off = $("nocap").checked;
    $("cap").disabled = off; $("cap-n").disabled = off;
    $("cap").closest(".ctl").classList.toggle("off", off);
  });
  const feeInputs = [0, 1, 2].map((i) => $("fee" + i));
  const markPreset = () => {
    const cur = feeInputs.map((f) => Number(f.value)).join(",");
    document.querySelectorAll(".chip[data-fees]").forEach((b) => b.classList.toggle("on", b.dataset.fees === cur));
  };
  feeInputs.forEach((f) => f.addEventListener("input", markPreset));
  document.querySelectorAll(".chip[data-fees]").forEach((b) => b.addEventListener("click", () => {
    b.dataset.fees.split(",").forEach((v, i) => { feeInputs[i].value = v; });
    markPreset(); run();
  }));
  markPreset();
  $("run").addEventListener("click", () => run());
  $("ego").addEventListener("change", () => { showNetFacts(); run(); });
  document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => setMethod(t.dataset.m)));

  function setMethod(m) {
    state.method = m;
    document.querySelectorAll(".tab").forEach((t) => t.setAttribute("aria-selected", String(t.dataset.m === m)));
    $("ring-key").style.borderColor = M[m].color;
    renderLineup(); draw();
  }

  function setStatus(msg, err) { const s = $("status"); s.textContent = msg; s.classList.toggle("err", !!err); }
  function stopBannerTimers() {
    if (state.timer) { clearInterval(state.timer); state.timer = null; }
    if (state.dotTimer) { clearInterval(state.dotTimer); state.dotTimer = null; }
  }
  function showBanner(msg, err, t0) {
    const b = $("solve-banner"), m = $("solve-banner-msg"), tm = $("solve-banner-time");
    stopBannerTimers();
    b.classList.remove("hidden");
    b.classList.toggle("err", !!err);
    m.innerHTML = msg;
    if (t0 != null && !err) {
      let step = 1;
      const dots = $("solve-dots");
      if (dots) {
        dots.textContent = ".";
        state.dotTimer = setInterval(() => {
          step = (step % 3) + 1;
          dots.textContent = ".".repeat(step);
        }, 420);
      }
      tm.textContent = "0.0 s";
      state.timer = setInterval(() => { tm.textContent = fmt((performance.now() - t0) / 1000, 1) + " s"; }, 100);
    } else {
      tm.textContent = "";
    }
  }
  function hideBanner() {
    stopBannerTimers();
    $("solve-banner").classList.add("hidden");
  }

  function showNetFacts() {
    const e = Number($("ego").value);
    const n = state.nets.find((x) => x.ego === e);
    if (!n) return;
    $("f-people").textContent = n.people.toLocaleString("en-US");
    $("f-edges").textContent = n.friendships.toLocaleString("en-US");
    $("f-tiers").innerHTML = TIER.map((t, i) => '<li><i class="sw ' + t.k + '"></i>' + t.name + ' by friend count<b>' + n.tiers[i] + ' people</b></li>').join("");
  }

  async function api(path, body) {
    const r = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
    if (!r.ok) {
      let msg = r.status + " " + r.statusText;
      try { const j = await r.json(); msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail); } catch (_) {}
      throw new Error(msg);
    }
    return r.json();
  }

  // ---------- run ----------
  async function run() {
    const ego = Number($("ego").value);
    const fees = feeInputs.map((f) => Math.max(1, Number(f.value) || 1));
    const body = {
      ego,
      budget: Number($("budget-n").value),
      max_seeds: $("nocap").checked ? null : Number($("cap-n").value),
      fees,
    };
    const id = ++state.req;
    $("run").disabled = true; document.body.classList.add("busy");
    const t0 = performance.now();
    setStatus("Solving ILP on ego " + ego + "...");
    showBanner("<strong>Solving ILP<span class=\"dots\" id=\"solve-dots\">.</span></strong> Running the integer linear program on ego " + ego + " (usually a few seconds).", false, t0);
    try {
      if (!state.layout || state.layout.ego !== ego) {
        const lay = await api("/api/network/" + ego);
        if (id !== state.req) return;
        state.layout = lay; prepLayout();
      }
      const res = await api("/api/solve", body);
      if (id !== state.req) return;
      state.result = res;
      render();
      hideBanner();
      setStatus("Solved in " + fmt((performance.now() - t0) / 1000, 1) + " s.");
    } catch (err) {
      if (id === state.req) {
        setStatus(err.message, true);
        showBanner("<strong>Solve failed:</strong> " + err.message, true, null);
      }
    } finally {
      if (id === state.req) { $("run").disabled = false; document.body.classList.remove("busy"); }
    }
  }

  // ---------- render ----------
  function render() {
    const R = state.result, ms = R.methods;
    const best = ORDER.reduce((a, b) => (ms[b].fresh_reach > ms[a].fresh_reach ? b : a), "ip");
    const b = ms[best], d = ms.degree;
    $("k-reach").textContent = fmt(b.fresh_reach);
    $("k-reach-s").textContent = "people on average, " + M[best].name;
    $("k-spend").textContent = usd(b.total_spend);
    $("k-spend-s").textContent = "of " + usd(R.budget) + " (" + fmt(R.budget ? (100 * b.total_spend) / R.budget : 0, 0) + "%)";
    $("k-head").textContent = b.headcount;
    $("k-head-s").textContent = (R.max_seeds ? "cap " + R.max_seeds : "no cap") + ", " + b.tier_mix.top + " / " + b.tier_mix.mid + " / " + b.tier_mix.low + " by tier";
    const gain = b.fresh_reach - d.fresh_reach;
    $("k-gain").textContent = (gain >= 0 ? "+" : "") + fmt(gain);
    $("k-gain-s").textContent = d.fresh_reach > 0 ? (gain >= 0 ? "+" : "") + fmt((100 * gain) / d.fresh_reach) + "% more people reached" : "most friends first chose nobody";

    const max = Math.max(...ORDER.map((m) => ms[m].fresh_reach), 1);
    $("bars").innerHTML = ORDER.map((m) =>
      '<div class="brow' + (m === best ? " best" : "") + '"><span class="t">' + M[m].name + '</span><span class="track"><span class="fill ' + m + '" style="width:' + ((100 * ms[m].fresh_reach) / max).toFixed(1) + '%"></span></span><span class="v">' + fmt(ms[m].fresh_reach) + "</span></div>").join("");
    $("bars-note").textContent = R.note || "Seeds are chosen on 200 sampled scenarios and scored on 1,000 fresh ones. Bars start at zero.";

    const cap = Math.max(R.budget, ...ORDER.map((m) => ms[m].total_spend), 1);
    $("spend").innerHTML = ORDER.map((m) => {
      const s = ms[m].tier_spend, x = ms[m].tier_mix;
      const seg = TIER.map((t) => '<span class="' + t.k + '" style="width:' + ((100 * s[t.k]) / cap).toFixed(2) + '%" title="' + t.name + ": " + usd(s[t.k]) + '"></span>').join("");
      return '<div class="srow"><span class="t">' + M[m].name + '</span><span class="stack">' + seg + '</span><span class="s">' + usd(ms[m].total_spend) + " on " + ms[m].headcount + " people: " + x.top + " top, " + x.mid + " next, " + x.low + " remaining</span></div>";
    }).join("");

    const rows = [
      ["Fresh reach", (m) => fmt(ms[m].fresh_reach), "fresh_reach"],
      ["In-sample reach", (m) => fmt(ms[m].in_sample), "in_sample"],
      ["Headcount", (m) => ms[m].headcount],
      ["Total spend", (m) => usd(ms[m].total_spend)],
      ["Tier mix", (m) => ms[m].tier_mix.top + " / " + ms[m].tier_mix.mid + " / " + ms[m].tier_mix.low],
      ["Solve time", (m) => (ms[m].time < 0.01 ? "< 0.01 s" : fmt(ms[m].time, 2) + " s")],
    ];
    $("details").innerHTML = rows.map(([lab, f, key]) => {
      const win = key ? ORDER.reduce((a, c) => (ms[c][key] > ms[a][key] ? c : a), "ip") : null;
      return "<tr><td>" + lab + "</td>" + ORDER.map((m) => '<td class="r' + (m === win ? " win" : "") + '">' + f(m) + "</td>").join("") + "</tr>";
    }).join("");
    const ip = ms.ip, cs = $("ip-status");
    if (ip.status === "nobody fits") { cs.className = "callout"; cs.textContent = R.note; }
    else if (ip.optimal) { cs.className = "callout ok"; cs.textContent = "IP status: optimal for the 200 sampled scenarios (proven gap " + fmt(100 * (ip.gap || 0), 2) + "%), solved in " + fmt(ip.time, 2) + " s with HiGHS."; }
    else { cs.className = "callout"; cs.textContent = "IP status: stopped at the " + fmt(ip.time_limit, 0) + " s limit with a remaining MIP gap of " + (ip.gap == null ? "unknown" : fmt(100 * ip.gap, 2) + "%") + ". The lineup is the best one HiGHS found so far."; }
    renderLineup(); draw();
  }

  function renderLineup() {
    const R = state.result; if (!R) return;
    const m = R.methods[state.method];
    $("lineup-h").innerHTML = '<i class="dot ' + state.method + '"></i>Selected lineup: ' + M[state.method].name;
    if (!m.people.length) { $("lineup").innerHTML = '<tr class="empty"><td colspan="5">Nobody fits this budget.</td></tr>'; return; }
    $("lineup").innerHTML = m.people.map((p, i) =>
      '<tr data-idx="' + p.idx + '"><td>' + (i + 1) + '</td><td class="id">' + p.id + "</td><td>" + p.friends + ' <span class="hint">(rank ' + p.rank + ')</span></td><td><span class="pill ' + TIER[p.tier].k + '"><i class="sw ' + TIER[p.tier].k + '"></i>' + TIER[p.tier].name + '</span></td><td class="r">' + usd(p.fee) + "</td></tr>").join("") +
      '<tr><td></td><td colspan="3"><b>' + m.headcount + " people</b></td><td class=\"r\"><b>" + usd(m.total_spend) + "</b></td></tr>";
    $("lineup").querySelectorAll("tr[data-idx]").forEach((tr) => {
      tr.addEventListener("mouseenter", () => { state.hover = Number(tr.dataset.idx); draw(); showTip(state.hover); });
      tr.addEventListener("mouseleave", () => { state.hover = -1; draw(); $("tip").hidden = true; });
    });
  }

  // ---------- network canvas ----------
  const cv = $("map"), ctx = cv.getContext("2d");
  let pts = [];
  function prepLayout() {
    const L = state.layout;
    $("map-note").textContent = "Ego " + L.ego + ": " + L.people.toLocaleString("en-US") + " people, " + (L.edges_drawn < L.edges_total ? L.edges_drawn.toLocaleString("en-US") + " of " + L.edges_total.toLocaleString("en-US") + " friendships drawn" : L.edges_total.toLocaleString("en-US") + " friendships") + ". Dot size follows friend count.";
  }
  function size() {
    const dpr = window.devicePixelRatio || 1, w = cv.clientWidth, h = cv.clientHeight;
    if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return [w, h];
  }
  function draw() {
    const L = state.layout; if (!L) return;
    const [w, h] = size(), pad = 22, n = L.ids.length;
    const maxDeg = Math.max(1, ...L.deg);
    pts = new Array(n);
    for (let i = 0; i < n; i++) {
      pts[i] = [pad + L.xy[2 * i] * (w - 2 * pad), pad + L.xy[2 * i + 1] * (h - 2 * pad), 1.6 + 4.2 * Math.sqrt(L.deg[i] / maxDeg)];
    }
    ctx.clearRect(0, 0, w, h);
    ctx.lineWidth = 0.6; ctx.strokeStyle = "rgba(59, 89, 152, 0.10)";
    ctx.beginPath();
    const E = L.edges;
    for (let j = 0; j < E.length; j += 2) { const a = pts[E[j]], b = pts[E[j + 1]]; ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); }
    ctx.stroke();
    const sel = new Set(state.result ? state.result.methods[state.method].seeds : []);
    for (let t = 2; t >= 0; t--) {
      ctx.fillStyle = TIER[t].color;
      ctx.globalAlpha = t === 2 ? 0.85 : 0.9;
      for (let i = 0; i < n; i++) {
        if (L.tier[i] !== t || sel.has(i)) continue;
        ctx.beginPath(); ctx.arc(pts[i][0], pts[i][1], pts[i][2], 0, 6.2832); ctx.fill();
      }
    }
    ctx.globalAlpha = 1;
    const col = M[state.method].color;
    sel.forEach((i) => {
      const [x, y, r] = pts[i];
      ctx.beginPath(); ctx.arc(x, y, r + 7, 0, 6.2832); ctx.fillStyle = col + "33"; ctx.fill();
      ctx.beginPath(); ctx.arc(x, y, r + 3.5, 0, 6.2832); ctx.fillStyle = col; ctx.fill();
      ctx.lineWidth = 2; ctx.strokeStyle = "#fff"; ctx.stroke();
      ctx.beginPath(); ctx.arc(x, y, Math.max(2, r - 0.5), 0, 6.2832); ctx.fillStyle = TIER[L.tier[i]].color; ctx.fill();
    });
    if (state.hover >= 0 && pts[state.hover]) {
      const [x, y, r] = pts[state.hover];
      ctx.beginPath(); ctx.arc(x, y, r + 9, 0, 6.2832); ctx.lineWidth = 2; ctx.strokeStyle = "#1d2129"; ctx.stroke();
    }
  }
  function showTip(i) {
    const L = state.layout, tip = $("tip");
    if (i < 0 || !pts[i]) { tip.hidden = true; return; }
    const R = state.result, m = R ? R.methods[state.method] : null;
    const chosen = m && m.seeds.includes(i);
    const fee = R ? R.fees[L.tier[i]] : null;
    tip.innerHTML = "<b>Facebook ID " + L.ids[i] + "</b><br>" + L.deg[i] + " friends in ego " + L.ego + "<br>" + TIER[L.tier[i]].name + (fee != null ? ", fee " + usd(fee) : "") + "<br>" + (chosen ? '<span class="sel">Chosen by ' + M[state.method].name + "</span>" : "Not chosen");
    tip.hidden = false;
    const [x, y] = pts[i], w = cv.clientWidth;
    tip.style.left = Math.min(x + 14, w - 190) + "px";
    tip.style.top = Math.max(y - 70, 6) + "px";
  }
  cv.addEventListener("mousemove", (ev) => {
    if (!pts.length) return;
    const b = cv.getBoundingClientRect(), x = ev.clientX - b.left, y = ev.clientY - b.top;
    let best = -1, bd = 144;
    for (let i = 0; i < pts.length; i++) { const dx = pts[i][0] - x, dy = pts[i][1] - y, d = dx * dx + dy * dy; if (d < bd) { bd = d; best = i; } }
    if (best !== state.hover) { state.hover = best; draw(); }
    showTip(best);
  });
  cv.addEventListener("mouseleave", () => { state.hover = -1; draw(); $("tip").hidden = true; });
  window.addEventListener("resize", () => draw());

  // ---------- boot ----------
  (async () => {
    try {
      const j = await api("/api/networks");
      state.nets = j.networks;
      $("ego").innerHTML = j.networks.map((n) => '<option value="' + n.ego + '">Ego ' + n.ego + " (" + n.people.toLocaleString("en-US") + " people, " + n.friendships.toLocaleString("en-US") + " friendships)</option>").join("");
      $("ego").value = "0";
      showNetFacts();
      setMethod("ip");
      run();
    } catch (err) { setStatus("Could not load networks: " + err.message, true); }
  })();
})();
