/* GeoTENET project page: results explorer, analysis charts with tooltips, example browser, tabs, section tracking,
   BibTeX copy and the wall of the paper's imagery in the hero. All numbers come from js/data.js, which copies them from the paper. */
(function () {
  "use strict";

  const D = window.GEOTENET_DATA;
  const $ = (s, el = document) => el.querySelector(s);
  const $$ = (s, el = document) => Array.from(el.querySelectorAll(s));
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const f2 = (v) => v.toFixed(2);
  const f1 = (v) => v.toFixed(1);
  const REDUCED = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  /* Header, section tracking, tabs, details ------------------------------- */
  function header() {
    const h = $("[data-header]");
    const onScroll = () => h.classList.toggle("is-scrolled", window.scrollY > 8);
    onScroll();
    window.addEventListener("scroll", onScroll, { passive: true });
    if (!("IntersectionObserver" in window)) return;
    const sections = $$(".side-nav a").map((a) => document.getElementById(a.getAttribute("href").slice(1))).filter(Boolean);
    const io = new IntersectionObserver((entries) => {
      for (const e of entries) {
        if (!e.isIntersecting) continue;
        $$(".side-nav a, .site-nav a").forEach((a) => a.classList.toggle("is-active", a.getAttribute("href") === "#" + e.target.id));
      }
    }, { rootMargin: "-40% 0px -55% 0px" });
    sections.forEach((s) => io.observe(s));
  }

  function tablists() {
    $$('[role="tablist"]').forEach((list) => {
      const tabs = $$('[role="tab"]', list);
      if (!tabs.length || list.closest(".loop")) return;  // lists with their own code (the examples, the loop)
      const select = (t, focus) => {
        tabs.forEach((x) => {
          const on = x === t;
          x.setAttribute("aria-selected", String(on));
          x.tabIndex = on ? 0 : -1;
          document.getElementById(x.getAttribute("aria-controls")).hidden = !on;
        });
        if (focus) t.focus();
      };
      list._select = (i) => select(tabs[(i + tabs.length) % tabs.length]);
      list._index = () => tabs.findIndex((t) => t.getAttribute("aria-selected") === "true");
      list._count = tabs.length;
      tabs.forEach((t) => t.addEventListener("click", () => select(t)));
      list.addEventListener("keydown", (e) => {
        const i = tabs.indexOf(document.activeElement);
        if (i < 0 || (e.key !== "ArrowRight" && e.key !== "ArrowLeft")) return;
        e.preventDefault();
        select(tabs[(i + (e.key === "ArrowRight" ? 1 : tabs.length - 1)) % tabs.length], true);
      });
      select(tabs.find((t) => t.getAttribute("aria-selected") === "true") || tabs[0]);
    });
  }

  function details() {
    $$(".more-btn").forEach((b) => {
      const label = b.textContent;
      b.addEventListener("click", () => {
        const open = b.getAttribute("aria-expanded") !== "true";
        b.setAttribute("aria-expanded", String(open));
        if (b.closest(".finding")) b.textContent = open ? "Less" : label;
        b.nextElementSibling.hidden = !open;
      });
    });
  }

  // links that are still placeholders (href="#", aria-disabled) must not jump to the top
  function placeholders() {
    $$('a[href="#"]').forEach((a) => a.addEventListener("click", (e) => e.preventDefault()));
  }

  /* Results explorer ------------------------------------------------------ */
  function heat(v, vals) {
    const hi = Math.max(...vals), lo = Math.min(...vals);
    return hi === lo ? 5 : Math.round(((v - lo) / (hi - lo)) * 5);
  }

  function results() {
    const tables = D.tables;
    const tabs = [...new Set(tables.map((t) => t.tab))];
    const state = { tab: tabs[0], variant: 0, sort: null, asc: false, open: new Set() };
    const inTab = () => tables.filter((t) => t.tab === state.tab);
    const current = () => inTab()[Math.min(state.variant, inTab().length - 1)];
    const allRows = (t) => t.groups.flatMap((g, gi) => g.rows.map((r, ri) => ({ ...r, _g: g.name, _id: `${gi}.${ri}` })));
    const dp = (t, r) => (r.dp != null ? r.dp : t.dp != null ? t.dp : 2);

    const renderTabs = () => {
      $("#bench-filter").innerHTML = tabs.map((name) => `<button type="button" data-tab="${esc(name)}" aria-pressed="${name === state.tab}">${esc(name)}</button>`).join("");
      const vs = inTab();
      const vf = $("#variant-filter");
      vf.hidden = vs.length < 2;
      vf.innerHTML = vs.length < 2 ? "" : vs.map((t, i) => `<button type="button" data-variant="${i}" aria-pressed="${i === state.variant}">${esc(t.variant)}</button>`).join("");
    };

    const renderTiles = (t) => {
      $("#result-tiles").innerHTML = t.tiles.map((x) => `<div class="tile"><b class="${x.cls || ""}">${esc(x.v)}</b><span>${esc(x.label)}</span></div>`).join("");
    };

    const factsHtml = (t, r) => {
      const f = [];
      if (r.se) f.push(...t.columns.map((c, i) => [c.label, `<b>${r.v[i].toFixed(dp(t, r))}</b> ± ${f2(r.se[i])}`]));
      const note = r.note || (r.ours ? t.oursNote : t.rowNote);
      if (note) f.push(["Note", esc(note)]);
      f.push(["Source", `Paper, ${esc(t.source)} (p. ${t.page})${r.se ? "; mean ± standard error" : ""}`]);
      return `<div class="facts">${f.map(([k, v]) => `<div><span class="k">${esc(k)}</span>${v}</div>`).join("")}</div>`;
    };

    const render = () => {
      const t = current();
      renderTiles(t);
      $("#table-cap").textContent = t.caption;
      $("#table-note").textContent = t.note || "";
      $("#best-legend").hidden = !t.best;
      const rows = allRows(t);
      const ranked = rows.filter((r) => !r.ref);
      const colVals = t.columns.map((c, i) => ranked.map((r) => r.v[i]).filter((v) => v != null));
      const best = t.columns.map((c, i) => (t.best && c.best !== false && colVals[i].length ? Math.max(...colVals[i]) : null));

      // header
      const n = t.columns.length;
      let head = "";
      if (t.colGroups) {
        head += `<tr class="cg"><th class="blank bench" scope="col"></th>${t.colGroups.map(([g, span]) => `<th colspan="${span}" scope="colgroup">${esc(g)}</th>`).join("")}</tr>`;
      }
      head += `<tr><th class="bench" scope="col"${state.sort == null ? "" : ' aria-sort="none"'}><button type="button" data-sort="order">Agent<small>default order</small></button></th>`
        + t.columns.map((c, i) => {
          const on = state.sort === i;
          return `<th scope="col" aria-sort="${on ? (state.asc ? "ascending" : "descending") : "none"}"><button type="button" data-sort="${i}" class="${on ? "sorted" + (state.asc ? " asc" : "") : ""}">${esc(c.label)}${c.sub ? `<small>${esc(c.sub)}</small>` : "<small>&nbsp;</small>"}</button></th>`;
        }).join("") + "</tr>";
      $("#results-table thead").innerHTML = head;
      $("#results-table").style.minWidth = `${210 + 78 * n}px`;

      // body
      const cell = (r, i) => {
        const v = r.v[i], c = t.columns[i];
        if (v == null) return `<td><span class="cell na">–</span></td>`;
        const txt = v.toFixed(dp(t, r));
        if (r.ref || c.heat === false) return `<td><span class="cell plain">${txt}</span></td>`;
        const isBest = best[i] != null && v === best[i];
        return `<td><span class="cell${isBest ? " best" : ""}" style="background: var(--h${heat(v, colVals[i])})">${txt}</span></td>`;
      };
      const rowHtml = (r) => {
        const open = state.open.has(r._id);
        const cls = ["row-main", r.ours ? "ours" : "", r.ref ? "ref" : ""].join(" ").trim();
        return `<tr class="${cls}" data-id="${r._id}"><td class="bench"><button type="button" aria-expanded="${open}">${esc(r.name)}</button></td>`
          + t.columns.map((c, i) => cell(r, i)).join("") + "</tr>"
          + (open ? `<tr class="detail"><td colspan="${n + 1}">${factsHtml(t, r)}</td></tr>` : "");
      };
      let html = "";
      if (state.sort == null) {
        for (const g of t.groups) {
          const style = g.name === "Ours" ? "g-ours" : /Commercial|GPT-5$/.test(g.name) ? "g-blue" : /Open-source|9B/.test(g.name) ? "g-violet" : /Reference/.test(g.name) ? "g-grey" : "g-peach";
          html += `<tr class="grp ${style}"><th colspan="${n + 1}" scope="rowgroup"><span>${esc(g.name)}</span></th></tr>`;
          html += rows.filter((r) => r._g === g.name).map(rowHtml).join("");
        }
      } else {
        const k = state.sort, dir = state.asc ? 1 : -1;
        html = [...rows].sort((a, b) => (a.v[k] == null) - (b.v[k] == null) || dir * (a.v[k] - b.v[k])).map(rowHtml).join("");
      }
      $("#results-table tbody").innerHTML = html;
    };

    $("#bench-filter").addEventListener("click", (e) => {
      const b = e.target.closest("button[data-tab]");
      if (!b) return;
      state.tab = b.dataset.tab; state.variant = 0; state.sort = null; state.asc = false; state.open.clear();
      renderTabs(); render();
    });
    $("#variant-filter").addEventListener("click", (e) => {
      const b = e.target.closest("button[data-variant]");
      if (!b) return;
      state.variant = Number(b.dataset.variant); state.sort = null; state.asc = false; state.open.clear();
      renderTabs(); render();
    });
    $("#results-table thead").addEventListener("click", (e) => {
      const b = e.target.closest("button[data-sort]");
      if (!b) return;
      const k = b.dataset.sort;
      if (k === "order") { state.sort = null; state.asc = false; }
      else if (state.sort === Number(k)) state.asc = !state.asc;
      else { state.sort = Number(k); state.asc = false; }
      render();
      const again = $(`#results-table thead button[data-sort="${k}"]`);
      if (again) again.focus();
    });
    $("#results-table tbody").addEventListener("click", (e) => {
      const tr = e.target.closest("tr.row-main");
      if (!tr) return;
      const id = tr.dataset.id;
      if (state.open.has(id)) state.open.delete(id); else state.open.add(id);
      render();
      const btn = $(`tr.row-main[data-id="${id}"] .bench button`);
      if (btn && e.target.closest("button")) btn.focus();
    });
    renderTabs();
    render();
  }

  /* Charts --------------------------------------------------------------- */
  function axis(ticks, x, title) {
    return `<div class="axis"><span></span><div class="ticks">${ticks.map(([v, t]) => `<span style="left:${x(v)}%">${t}</span>`).join("")}</div><span></span></div>`
      + `<div class="axis-title">${title}</div>`;
  }
  const grid = (ticks, x) => ticks.map(([v]) => `<span class="gridline" style="left:${x(v)}%"></span>`).join("");
  const scale = (lo, hi) => (v) => ((Math.min(Math.max(v, lo), hi) - lo) / (hi - lo)) * 100;
  const tipRow = (name, tip, track, tail, cls = "", style = "") =>
    `<div class="row ${cls}" tabindex="0" data-tip="${esc(tip)}"${style}><span class="lbl">${esc(name)}</span><div class="track">${track}</div><span class="tail">${tail}</span></div>`;
  const gainCls = (g) => (g.startsWith("−") ? "down" : g.startsWith("+") ? "up" : "flat");
  const tierHtml = (label, inner, ours) => `<div class="tier${ours ? " ours" : ""}"><div class="tier-label">${esc(label)}</div>${inner}</div>`;

  // a horizontal bar from the axis start to v, with the value written after the bar
  function bar(x, v, label) {
    const e = x(v);
    return `<span class="bar" style="left:0;width:${e}%"></span><span class="val" style="left:calc(${e}% + 6px)">${label}</span>`;
  }

  // a dumbbell from `from` (open circle) to `to` (filled), values written outside the two ends
  function dumbbell(x, from, to) {
    const a = x(from), b = x(to), up = to >= from;
    const head = Math.abs(b - a) < 2.5 ? "" : up
      ? `<span class="db-head right" style="left:calc(${b}% - 15px)"></span>` : `<span class="db-head left" style="left:calc(${b}% + 6px)"></span>`;
    const lv = up ? `<span class="db-val" style="right:calc(${100 - a}% + 10px)">${f2(from)}</span><span class="db-val" style="left:calc(${b}% + 10px)">${f2(to)}</span>`
      : `<span class="db-val" style="right:calc(${100 - b}% + 10px)">${f2(to)}</span><span class="db-val" style="left:calc(${a}% + 10px)">${f2(from)}</span>`;
    return `<span class="db-line" style="left:${Math.min(a, b)}%;width:${Math.abs(a - b)}%"></span>${head}`
      + `<span class="db-dot open" style="left:${a}%"></span><span class="db-dot fill" style="left:${b}%"></span>${lv}`;
  }

  function reviewChart() {
    const C = D.charts.review, x = scale(65, 87);
    const ticks = [[65, "65"], [70, "70"], [75, "75"], [80, "80"], [85, "85"]];
    let html = "";
    for (const t of C.tiers) {
      html += tierHtml(t.label, t.rows.map((r) => {
        const tip = `<b>${esc(r.name)}, ${esc(t.label.toLowerCase())}</b><span class="tip-sub">${f2(r.from)}% without review → ${f2(r.to)}% with review (${esc(r.gain)} points)</span>`;
        return tipRow(r.name, tip, grid(ticks, x) + dumbbell(x, r.from, r.to), `<span class="tail ${gainCls(r.gain)}">${esc(r.gain)}</span>`, r.ours ? "ours" : "");
      }).join(""), t.rows.some((r) => r.ours));
    }
    $("#review-chart .chart-body").innerHTML = html + axis(ticks, x, "Answer accuracy (%)")
      + `<div class="chart-legend"><span><i class="open"></i>without review</span><span><i class="fill"></i>with review</span><span><i class="ours"></i>with review: GeoTENET</span></div>`;
  }

  function checksChart() {
    const C = D.charts.checks, x = scale(70, 86);
    const ticks = [[70, "70"], [75, "75"], [80, "80"], [85, "85"]];
    let html = "";
    for (const t of C.tiers) {
      html += tierHtml(t.label, t.rows.map((r) => {
        const tip = `<b>${esc(r.name)}</b><span class="tip-sub">${esc(t.label)}: ${f2(r.v)}% Ans${r.d === "—" ? "" : ` (${esc(r.d)} points over the preceding row)`}</span>`;
        return tipRow(r.name, tip, grid(ticks, x) + bar(x, r.v, f2(r.v)), `<span class="tail ${gainCls(r.d)}">${esc(r.d)}</span>`, t.ours ? "ours" : "");
      }).join(""), t.ours);
    }
    $("#checks-chart .chart-body").innerHTML = html + axis(ticks, x, "Answer accuracy (%); the axis starts at 70");
  }

  function commercialChart() {
    const C = D.charts.commercial, x = scale(65, 87);
    const ticks = [[65, "65"], [70, "70"], [75, "75"], [80, "80"], [85, "85"]];
    const inner = C.rows.map((r) => {
      const tip = `<b>${esc(r.name)}, single agent</b><span class="tip-sub">${f2(r.from)}% without review → ${f2(r.to)}% with our reviewer (${esc(r.gain)} points)</span>`;
      return tipRow(r.name, tip, grid(ticks, x) + dumbbell(x, r.from, r.to), `<span class="tail ${gainCls(r.gain)}">${esc(r.gain)}</span>`, r.gain.startsWith("−") ? "neg" : "");
    }).join("");
    $("#commercial-chart .chart-body").innerHTML = tierHtml("Commercial single agents", inner) + axis(ticks, x, "Answer accuracy (%)")
      + `<div class="chart-legend"><span><i class="open"></i>without review</span><span><i class="fill"></i>with our reviewer</span></div>`;
  }

  function toolsChart(mode = "Ans") {
    const C = D.charts.tools;
    const [lo, hi, ticks] = mode === "Ans" ? [60, 86, [[60, "60"], [65, "65"], [70, "70"], [75, "75"], [80, "80"], [85, "85"]]]
      : [80, 96, [[80, "80"], [85, "85"], [90, "90"], [95, "95"]]];
    const x = scale(lo, hi);
    const inner = C.rows.map((r) => {
      const d = r["d" + mode];
      const tip = `<b>${esc(r.name)}</b><span class="tip-sub">Ans ${f2(r.Ans)}% (${esc(r.dAns)}), Gen ${f2(r.Gen)}% (${esc(r.dGen)})</span>`;
      return tipRow(r.name, tip, grid(ticks, x) + bar(x, r[mode], f2(r[mode])), `<span class="tail ${gainCls(d)}">${esc(d)}</span>`, r.ours ? "ours" : "");
    }).join("");
    $("#tools-chart .chart-body").innerHTML = tierHtml("Trained planner and executor", inner) + axis(ticks, x, `${mode} (%); the axis starts at ${lo}`);
    $$("#tools-mode button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.mode === mode)));
  }

  function iclChart() {
    const C = D.charts.icl, x = scale(70, 77);
    const ticks = [[70, "70"], [72, "72"], [74, "74"], [76, "76"]];
    const inner = C.rows.map((r) => {
      const tip = `<b>${esc(r.name)}</b><span class="tip-sub">${f2(r.v)}% Ans, ${esc(r.d)} points over both roles zero-shot (72.29%)</span>`;
      return tipRow(r.name, tip, grid(ticks, x) + bar(x, r.v, f2(r.v)), `<span class="tail ${gainCls(r.d)}">${esc(r.d)}</span>`, r.ours ? "ours" : "");
    }).join("");
    $("#icl-chart .chart-body").innerHTML = tierHtml("Both roles, no review", inner) + axis(ticks, x, "Answer accuracy (%); the axis starts at 70");
  }

  function routerChart(m = 0) {
    const C = D.charts.router, x = scale(0, 100);
    const ticks = [[0, "0"], [25, "25"], [50, "50"], [75, "75"], [100, "100"]];
    $("#router-mode").innerHTML = C.metrics.map((k, i) => `<button type="button" data-m="${i}" aria-pressed="${i === m}">${esc(k)}</button>`).join("");
    let html = "";
    for (const t of C.tiers) {
      html += tierHtml(t.label, t.rows.map((r) => {
        const v = r.v[m];
        const track = grid(ticks, x) + (v == null ? `<span class="val na" style="left:0">– unavailable, scored as zero</span>` : bar(x, v, f1(v)));
        const tip = `<b>${esc(r.name)}</b><span class="tip-sub">${C.metrics.map((k, i) => `${k} ${r.v[i] == null ? "–" : f1(r.v[i])}`).join(" · ")}</span>`;
        return tipRow(r.name, tip, track, "", [r.ours ? "ours" : "", r.oracle ? "oracle" : ""].join(" ").trim(), ' style="--tail:0.4rem"');
      }).join(""), t.rows.some((r) => r.ours));
    }
    $("#router-chart .chart-body").innerHTML = html + axis(ticks, x, `Utility (×100), ${C.metrics[m] === "All" ? "all 2,452 requests" : C.metrics[m] + " queries"}`)
      .replace('class="axis"', 'class="axis" style="--tail:0.4rem"')
      + `<div class="chart-legend"><span><i class="fill sq"></i>detector or selection</span><span><i class="ours sq"></i>trained router (GeoTENET)</span><span><i class="dash"></i>oracle</span></div>`;
  }

  function runtimeChart() {
    const C = D.charts.runtime, x = scale(0, 3);
    const ticks = window.innerWidth < 640 ? [[0, "0"], [1, "1"], [2, "2"], [3, "3"]]
      : [[0, "0"], [0.5, "0.5"], [1, "1"], [1.5, "1.5"], [2, "2"], [2.5, "2.5"], [3, "3"]];
    let html = "";
    for (const t of C.tiers) {
      html += tierHtml(t.label, t.rows.map((r) => {
        const parts = C.cols.map((k, i) => (r.parts[i] == null ? null : `${k} ${f2(r.parts[i])}`)).filter(Boolean).join(" · ");
        const tip = `<b>${esc(r.name)}</b><span class="tip-sub">Mean ${f2(r.mean)} min, median ${f2(r.median)} min per record</span>`
          + `<span class="tip-sub">${esc(parts)} min</span><span class="tip-sub">${f1(r.calls)} model calls, ${f2(r.rounds)} rounds (means)</span>`;
        return tipRow(r.name, tip, grid(ticks, x) + bar(x, r.mean, f2(r.mean)), `<span class="tail flat">median ${f2(r.median)}</span>`, r.ours ? "ours" : "", ' style="--tail:6.2rem"');
      }).join(""), t.rows.some((r) => r.ours));
    }
    $("#runtime-chart .chart-body").innerHTML = html + axis(ticks, x, "Mean end-to-end minutes per record").replace('class="axis"', 'class="axis" style="--tail:6.2rem"');
  }

  function perception() {
    $("#minis").innerHTML = D.perception.map((t) => `<div class="mini"><h4>${esc(t.title)} <span class="muted">(paper, ${esc(t.source)})</span></h4><p>${esc(t.caption)}</p>`
      + `<div class="mini-wrap" tabindex="0" role="region" aria-label="${esc(t.title)}"><table><thead><tr>${t.head.map((h) => `<th scope="col">${esc(h)}</th>`).join("")}</tr></thead><tbody>`
      + t.rows.map((r, i) => `<tr${i === t.ours ? ' class="ours"' : ""}>${r.map((c, j) => (j === 0 ? `<th scope="row">${esc(c)}</th>` : `<td>${esc(c)}</td>`)).join("")}</tr>`).join("")
      + `</tbody></table></div></div>`).join("");
  }

  function tooltips(panel) {
    const tip = document.createElement("div");
    tip.className = "tip";
    tip.hidden = true;
    tip.setAttribute("role", "status");
    panel.appendChild(tip);
    let current = null;
    const show = (row) => {
      if (current) current.classList.remove("is-tip");
      current = row;
      row.classList.add("is-tip");
      tip.innerHTML = row.dataset.tip;
      tip.hidden = false;
      const pr = panel.getBoundingClientRect(), rr = row.getBoundingClientRect(), track = $(".track", row).getBoundingClientRect();
      let top = rr.top - pr.top - tip.offsetHeight - 6;
      if (top < 4) top = rr.bottom - pr.top + 6;
      const left = Math.min(Math.max(track.left - pr.left + track.width / 2 - tip.offsetWidth / 2, 8), pr.width - tip.offsetWidth - 8);
      tip.style.top = `${top}px`;
      tip.style.left = `${left}px`;
    };
    const hide = () => {
      if (current) current.classList.remove("is-tip");
      current = null;
      tip.hidden = true;
    };
    panel.addEventListener("pointerover", (e) => { const row = e.target.closest(".row"); if (row) show(row); });
    panel.addEventListener("pointerleave", hide);
    panel.addEventListener("focusin", (e) => { const row = e.target.closest(".row"); if (row) show(row); });
    panel.addEventListener("focusout", hide);
    panel.addEventListener("click", (e) => { const row = e.target.closest(".row"); if (row) show(row); else hide(); });
  }

  /* Examples: a static browser (tabs and arrows, no autoplay). For GeoTENET the trajectory is shown stage by stage,
     with the reviewer's checks inline where they acted; the other models show only their final answer. ----------- */
  // [[...]]: highlighted red in the paper's figure (wrong step or result); {{...}}: highlighted green
  const marks = (s) => esc(s).replace(/\[\[(.+?)\]\]/g, '<span class="hl-bad">$1</span>').replace(/\{\{(.+?)\}\}/g, '<span class="hl-good">$1</span>');
  const ICON = {
    planner: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M9 5h11M9 12h11M9 19h11M4 5h.01M4 12h.01M4 19h.01"/></svg>',
    executor: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M14.7 6.3a4 4 0 0 0-5.4 5.4L4 17l3 3 5.3-5.3a4 4 0 0 0 5.4-5.4l-2.5 2.5-2.4-.6-.6-2.4z"/></svg>',
    check: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3l7 3v6c0 4.4-3 7.7-7 9-4-1.3-7-4.6-7-9V6z"/><path d="M8.5 12l2.5 2.5 4.5-5"/></svg>',
    final: '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="9"/><path d="M8 12.5l2.7 2.7L16 10"/></svg>',
  };

  function callsHtml(steps) {
    return `<ol class="calls">` + steps.map((c) => `<li><span class="k">${esc(c.n)}</span><span><b>${esc(c.call)}</b>${c.post ? " " + esc(c.post) : ""} → ${marks(c.out)}</span></li>`).join("") + `</ol>`;
  }

  function stageHtml(st) {
    if (st.kind === "planner") {
      return `<li class="stage planner"><div class="st-head">${ICON.planner}<span class="st-role">Planner</span><span class="sub">${esc(st.note)}</span></div>`
        + `<div class="st-body"><ol class="calls">${st.steps.map(([n, t]) => `<li><span class="k">${esc(n)}</span><span>${marks(t)}</span></li>`).join("")}</ol></div></li>`;
    }
    if (st.kind === "executor") {
      return `<li class="stage executor"><div class="st-head">${ICON.executor}<span class="st-role">Executor</span><span class="sub">${esc(st.note)}</span></div>`
        + `<div class="st-body">${callsHtml(st.steps)}</div></li>`;
    }
    if (st.kind === "final") {
      return `<li class="stage final"><div class="st-head">${ICON.final}<span class="st-role">Final answer</span></div>`
        + `<div class="st-body"><p class="fin"><b>${esc(st.answer)}</b> <span class="mark ${st.ok ? "ok" : "bad"}" role="img" aria-label="${st.ok ? "correct" : "wrong"}">${st.ok ? "✓" : "✗"}</span> <span class="muted">${esc(st.ref)}</span></p>`
        + `<p class="status">${st.status.map((x) => `<span>${esc(x)} <span class="mark ok" aria-hidden="true">✓</span></span>`).join("")}</p></div></li>`;
    }
    // a reviewer check: always shown, set apart from the planner and executor stages
    const acted = st.verdict !== "Passed";
    const bands = st.bands
      ? `<p class="bands"><span class="bandset bad" aria-label="band order of the draft run">${st.bands.from.map((b) => `<i>${esc(b)}</i>`).join("")}<span class="mark bad" aria-hidden="true">✗</span></span>`
        + `<span class="arrow" aria-hidden="true">→</span><span class="bandset good" aria-label="band order the model expects">${st.bands.to.map((b) => `<i>${esc(b)}</i>`).join("")}<span class="mark ok" aria-hidden="true">✓</span></span></p>`
      : "";
    const thumb = st.thumb ? `<img class="thumb" src="${st.thumb.src}" alt="${esc(st.thumb.alt)}" width="${st.thumb.w}" height="${st.thumb.h}" loading="lazy">` : "";
    const edit = st.edit ? `<p class="edit">${esc(st.edit).replace(/^(Edit:|Re-run:)/, "<b>$1</b>")}</p>` : "";
    const rerun = st.rerun ? `<div class="rerun"><span class="sub">Executor, after the answer check</span>${callsHtml(st.rerun)}</div>` : "";
    const after = st.after ? `<p class="after">${esc(st.after)}</p>` : "";
    const said = `<p class="said">${acted ? "" : "<b>Passed:</b> "}${st.text.map(esc).join(" ")}</p>`;
    return `<li class="stage stage-check${acted ? " acted" : ""}"><div class="st-head">${ICON.check}<span class="st-role">Reviewer: ${esc(st.check.toLowerCase())}</span>`
      + `<span class="verdict${acted ? " acted" : ""}">${esc(st.verdict)}</span>${st.note ? `<span class="sub">${esc(st.note)}</span>` : ""}</div>`
      + `<div class="st-body${thumb ? " with-thumb" : ""}"><div>${said}${bands}${edit}${rerun}${after}</div>${thumb}</div></li>`;
  }

  function exampleHtml(e, i, n) {
    const keys = e.keys.length ? `<ul class="s-keys">${e.keys.map(([k, t]) => `<li class="${k ? "" : "nokey"}">${k ? `<b>${esc(k)}</b>` : ""}<span>${esc(t)}</span></li>`).join("")}</ul>` : "";
    const alt = `Input for “${esc(e.title)}”${e.imgCap ? ` (${esc(e.imgCap)})` : ""}, from Figure ${esc(e.fig)} of the paper${e.keys.some(([k]) => k) ? ", with the letter labels explained below" : ""}`;
    const media = `<div class="s-media"><figure><img src="${e.img}" alt="${alt}" width="${e.w}" height="${e.h}"${i ? ' loading="lazy"' : ""}>`
      + (e.imgCap ? `<figcaption>${esc(e.imgCap)}</figcaption>` : "") + `</figure>${keys}`
      + `<a class="s-full" href="${e.full}" target="_blank" rel="noopener"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M14 4h6v6M20 4l-8 8M18 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h5"/></svg>Full figure with every system’s tool calls (Figure ${esc(e.fig)})</a></div>`;
    const meta = `<p class="s-meta"><b>Reference:</b> ${esc(e.reference)} · <b>Input:</b> ${esc(e.input)}${e.tolerance ? `<br>${esc(e.tolerance)}` : ""}</p>`;
    const rows = e.baselines.map((m) => `<li><span class="who">${esc(m.who)}<small>${esc(m.role)}</small></span><span class="ans">${esc(m.answer)}</span>`
      + `<span class="mark bad" role="img" aria-label="wrong">✗</span></li>`).join("")
      + `<li class="ours"><span class="who ours">GeoTENET-27B<small>planner, executor, reviewer</small></span><span class="ans">${esc(e.ours.answer)}${e.ours.note ? `<small>${esc(e.ours.note)}</small>` : ""}</span>`
      + `<span class="mark ${e.ours.ok ? "ok" : "bad"}" role="img" aria-label="${e.ours.ok ? "correct" : "wrong"}">${e.ours.ok ? "✓" : "✗"}</span></li>`;
    const traj = `<div class="traj"><h4>What GeoTENET did</h4><p class="traj-sub">As in the paper’s Figure ${esc(e.fig)}: the planner’s draft, the reviewer’s plan check, the executor’s calls, then the tool-result and answer checks. Red marks a wrong step or result, green the corrected one.</p>`
      + `<ol class="flow">${e.trajectory.map(stageHtml).join("")}</ol></div>`;
    return `<article class="panel example" id="ex-${i}" role="tabpanel" aria-labelledby="ex-tab-${i}" tabindex="0"${i ? " hidden" : ""}>`
      + `<div class="ex-top">${media}<div class="s-body"><div class="s-head"><span class="s-chip">${esc(e.bench)}</span><span class="s-grp">Example ${i + 1} of ${n} · paper, Figure ${esc(e.fig)}</span><h3>${esc(e.title)}</h3></div>`
      + `<p class="s-q">${esc(e.question)}</p>${meta}<ul class="s-models">${rows}</ul></div></div>`
      + traj + `<p class="s-verdict ${e.ours.ok ? "good" : "honest"}">${esc(e.caption)}</p></article>`;
  }

  function examples() {
    const E = D.examples;
    if (!E || !E.length) return;
    const tabs = $("#ex-tabs"), panels = $("#ex-panels");
    tabs.innerHTML = E.map((e, i) => `<button type="button" role="tab" id="ex-tab-${i}" aria-controls="ex-${i}" aria-selected="${i === 0}" tabindex="${i ? -1 : 0}">${esc(e.bench)}<span class="count">Fig. ${esc(e.fig)}</span></button>`).join("");
    panels.innerHTML = E.map((e, i) => exampleHtml(e, i, E.length)).join("");
    const btns = $$('[role="tab"]', tabs);
    let cur = 0;
    const select = (i, focus) => {
      cur = (i + E.length) % E.length;
      btns.forEach((b, k) => { b.setAttribute("aria-selected", String(k === cur)); b.tabIndex = k === cur ? 0 : -1; });
      $$(".example", panels).forEach((el, k) => { el.hidden = k !== cur; });
      $("#ex-count").textContent = `${cur + 1} / ${E.length}`;
      if (focus) btns[cur].focus();
    };
    btns.forEach((b, k) => b.addEventListener("click", () => select(k)));
    tabs.addEventListener("keydown", (e) => {
      if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
      e.preventDefault();
      const at = btns.indexOf(document.activeElement);
      select((at < 0 ? cur : at) + (e.key === "ArrowRight" ? 1 : -1), true);
    });
    $("#ex-prev").addEventListener("click", () => select(cur - 1));
    $("#ex-next").addEventListener("click", () => select(cur + 1));
    select(0);
  }

  /* BibTeX --------------------------------------------------------------- */
  function bibtex() {
    const btn = $("#copy-bib"), pre = $("#bibtex");
    btn.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(pre.textContent);
        btn.textContent = "Copied";
      } catch (err) {
        const range = document.createRange();
        range.selectNodeContents(pre);
        const sel = window.getSelection();
        sel.removeAllRanges();
        sel.addRange(range);
        btn.textContent = "Selected: press Ctrl+C";
      }
      setTimeout(() => { btn.textContent = "Copy"; }, 2000);
    });
  }

  /* Wall of the paper's imagery behind the hero ----------------------------------------------------------------
     A grid of square tiles cut from the paper's figures (js/data.js `wall`) drifts slowly (CSS transform). Tiles with
     two states crossfade (CSS opacity); a pseudo-random delay and length per cell keep them out of step. Neighbouring
     cells never repeat a tile. Animations pause while the hero is off screen or the tab is hidden; with reduced motion
     the wall stands still (CSS). */
  function wall() {
    const track = $("#wall"), T = D && D.wall;
    if (!track || !T || !T.length) return;
    const hero = track.closest(".hero");
    const fades = T.filter((t) => t.states.length > 1), stills = T.filter((t) => t.states.length === 1);
    const order = [];
    for (let i = 0; i < Math.max(fades.length, stills.length); i++) {
      if (fades[i]) order.push(fades[i]);
      if (stills[i]) order.push(stills[i]);
    }
    const N = order.length;
    const cellHtml = (t, k) => {
      const two = t.states.length > 1;
      const xf = 14 + ((k * 5) % 7), xd = -((k * 3.7) % xf);
      const imgs = t.states.map((st, i) => `<img class="${i ? "b" : "a"}" src="${st.src}" alt="" width="376" height="376" decoding="async">`).join("");
      const badges = two ? t.states.map((st, i) => `<span class="xb ${i ? "on-b" : "on-a"}">${esc(st.badge)}</span>`).join("") : "";
      return `<div class="cell"><div class="img"${two ? ` style="--xf:${xf}s;--xd:${xd.toFixed(1)}s"` : ""}>${imgs}${badges}</div>`
        + `<div class="place">${esc(t.label)} <span>Fig. ${esc(t.fig)}</span></div></div>`;
    };
    const build = () => {
      const vw = document.documentElement.clientWidth, small = vw < 720;
      const cw = small ? 148 : 214, ch = small ? 186 : 262;
      const cols = Math.ceil((vw + 560) / cw) + 1;
      const rows = Math.ceil((hero.clientHeight + 260) / ch) + 1;
      track.style.setProperty("--cols", cols);
      let html = "";
      for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) html += cellHtml(order[(r * 7 + c) % N], r * cols + c);
      track.innerHTML = html;
    };
    build();
    let w = document.documentElement.clientWidth;
    window.addEventListener("resize", () => { const v = document.documentElement.clientWidth; if (Math.abs(v - w) > 80) { w = v; build(); } });
    let onScreen = true;
    const sync = () => hero.classList.toggle("is-paused", !onScreen || document.hidden);
    if ("IntersectionObserver" in window) new IntersectionObserver((es) => { onScreen = es[0].isIntersecting; sync(); }).observe(hero);
    document.addEventListener("visibilitychange", sync);
  }

  /* One watcher for scroll-driven effects: runs once per frame on scroll, resize, anchor jumps, tab return and load. */
  const watchers = [];
  let watchRaf = 0;
  const runWatchers = () => { watchRaf = 0; const vh = window.innerHeight || document.documentElement.clientHeight; watchers.forEach((w) => w(vh)); };
  const kickWatchers = () => { if (!watchRaf) watchRaf = requestAnimationFrame(runWatchers); };
  function watch(fn) {
    if (!watchers.length) {
      ["scroll", "resize", "hashchange", "load", "pageshow"].forEach((ev) => window.addEventListener(ev, kickWatchers, { passive: true }));
      document.addEventListener("visibilitychange", kickWatchers);
      [300, 1200, 3000].forEach((t) => setTimeout(kickWatchers, t));
    }
    watchers.push(fn);
    kickWatchers();
  }

  /* Scroll reveal: blocks fade and rise into place once. A block is revealed as soon as its top is above the bottom of
     the viewport, so blocks that were jumped over (nav links, anchors, fast scrolling) are revealed too and nothing is
     ever left hidden above the reader; blocks inside hidden tab panels are revealed at once. Nothing is hidden with
     reduced motion. Children of a grid get a small stagger. --------------------------------------------------------- */
  function reveal() {
    if (REDUCED) return;
    const sel = [".section-head", ".tldr", ".abstract-text", ".demo-grid > .vid", ".loop", ".figure", ".tiles", ".controls",
      ".table-cap", ".results-panel", ".findings > .finding", ".paper-cta", ".chart", "#ex-panels", ".bib"].join(", ");
    const els = $$(sel).filter((el) => !el.closest(".rv"));
    for (const el of els) {
      const sibs = Array.from(el.parentElement.children).filter((x) => els.includes(x));
      const i = sibs.indexOf(el);
      if (sibs.length > 1 && i > 0) el.style.setProperty("--rd", `${Math.min(i, 5) * 0.09}s`);
      el.classList.add("rv");
    }
    let pending = els.slice();
    watch((vh) => {
      if (!pending.length) return;
      pending = pending.filter((el) => {
        if (el.getBoundingClientRect().top < vh * 0.94) { el.classList.add("in"); return false; }
        return true;
      });
    });
    window.addEventListener("beforeprint", () => els.forEach((el) => el.classList.add("in")));
  }

  /* Counters: numbers count up from zero the first time they come into view, then show exactly the original text.
     Leading figure spaces keep the width steady while counting. A number that was scrolled past unseen shows its
     value at once. */
  function counters(sel) {
    if (REDUCED) return;
    let items = [];
    for (const el of $$(sel)) {
      const node = Array.from(el.childNodes).find((n) => n.nodeType === 3 && /\d/.test(n.nodeValue));
      const m = node && node.nodeValue.match(/^(\s*[+−-]?)(\d+)(?:\.(\d+))?(%?\s*)$/);
      if (!m) continue;
      items.push({ el, node, final: node.nodeValue, pre: m[1], int: m[2].length, val: parseFloat(`${m[2]}.${m[3] || "0"}`), dp: (m[3] || "").length, post: m[4] });
    }
    const show = (it, v) => {
      let t = v.toFixed(it.dp);
      const n = t.split(".")[0].length;
      if (n < it.int) t = " ".repeat(it.int - n) + t;
      it.node.nodeValue = it.pre + t + it.post;
    };
    const run = (it) => {
      let t0 = 0;
      const step = (now) => {
        if (!t0) t0 = now;
        const k = Math.min(1, (now - t0) / 1400);
        if (k < 1) { show(it, it.val * (1 - Math.pow(1 - k, 3))); requestAnimationFrame(step); } else it.node.nodeValue = it.final;
      };
      requestAnimationFrame(step);
    };
    items.forEach((it) => show(it, 0));
    watch((vh) => {
      if (!items.length) return;
      items = items.filter((it) => {
        const r = it.el.getBoundingClientRect();
        if (r.bottom <= 0) { it.node.nodeValue = it.final; return false; }
        if (r.top < vh * 0.9) { run(it); return false; }
        return true;
      });
    });
  }

  /* Auto-advancing figure tabs: the selected tab fills a progress bar, then the next tab opens. Runs only while the
     figure is on screen; pauses while the pointer or focus is on the tabs or the figure; stops for good once the
     reader clicks a tab, presses a key on the tabs or touches the figure. Off with reduced motion. */
  function autoTabs(sel, ms) {
    const list = $(sel);
    if (!list || !list._select || REDUCED || !("IntersectionObserver" in window)) return;
    const tabs = $$('[role="tab"]', list);
    const panels = tabs.map((x) => document.getElementById(x.getAttribute("aria-controls"))).filter(Boolean);
    const bars = tabs.map((t) => { const p = document.createElement("i"); p.className = "prog"; p.setAttribute("aria-hidden", "true"); t.appendChild(p); return p; });
    let stopped = false, hold = 0, t = 0, last = 0, raf = 0;
    const seen = new Map();
    const visible = () => Array.from(seen.values()).some(Boolean);
    const stop = () => { stopped = true; bars.forEach((b) => b.classList.remove("on")); };
    list.addEventListener("click", (e) => { if (e.isTrusted) stop(); });
    list.addEventListener("keydown", stop);
    panels.forEach((p) => p.addEventListener("pointerdown", stop));
    [list, ...panels].forEach((el) => {
      el.addEventListener("pointerenter", () => { hold++; });
      el.addEventListener("pointerleave", () => { hold = Math.max(0, hold - 1); });
      el.addEventListener("focusin", () => { hold++; });
      el.addEventListener("focusout", () => { hold = Math.max(0, hold - 1); });
    });
    const tick = (now) => {
      raf = 0;
      if (stopped || !visible()) { last = 0; return; }
      const dt = last ? Math.min(64, now - last) : 0;
      last = now;
      if (!hold && !document.hidden) t += dt;
      const cur = list._index();
      bars.forEach((b, i) => { b.classList.toggle("on", i === cur); if (i === cur) b.style.setProperty("--p", Math.min(1, t / ms).toFixed(4)); });
      if (t >= ms) { t = 0; list._select(cur + 1); }
      raf = requestAnimationFrame(tick);
    };
    const io = new IntersectionObserver((es) => {
      for (const e of es) seen.set(e.target, e.isIntersecting && (e.intersectionRatio >= 0.45 || e.intersectionRect.height > window.innerHeight * 0.5));
      if (!raf && !stopped && visible()) raf = requestAnimationFrame(tick);
    }, { threshold: [0, 0.25, 0.45, 0.7] });
    panels.forEach((p) => io.observe(p));
  }

  /* The plan-execute-review loop of Figure 2(a). The boxes are HTML, on one straight vertical line: planner, plan check,
     executor (tool result), tool-result check (dashed: only when triggered), executor (draft answer), answer check,
     answer. This draws, in one SVG behind the boxes, the line between them with arrowheads that end exactly on the box
     edges, the two return arcs (re-plan back to the planner, re-execute back to the executor), and a dot that runs
     through one of three runs: every check accepts; the plan check asks for a re-plan (Figure 2(b)); the answer check
     asks for a re-execution (Figure 1). The dot moves from box edge to box edge and disappears into each box it
     reaches; the path it has taken stays lit until the run restarts. Geometry is computed analytically from the
     boxes' measured edges (no getTotalLength, no transforms) and recomputed whenever a box or the stage changes size,
     so lines stay on the edges at any width or zoom. Tabs pick the run and advance by themselves; a button pauses.
     With reduced motion the tabs show each run as a static lit path. ---------------------------------------------- */
  function loop() {
    const card = $("#loop");
    if (!card) return;
    const stage = $(".lp-stage", card), svg = $(".lp-svg", card);
    const tabs = $$('[role="tab"]', card), pause = $(".loop-pause", card);
    const N = (k) => $(`[data-n="${k}"]`, card);
    const root = getComputedStyle(document.documentElement);
    const COL = { planner: root.getPropertyValue("--planner").trim(), executor: root.getPropertyValue("--executor").trim(),
      reviewer: root.getPropertyValue("--reviewer").trim(), ours: root.getPropertyValue("--c-ours").trim() };
    const ORDER = tabs.map((t) => t.dataset.scn);
    // n: a box lights up; s: the dot runs along a line (key, colour); h: a check acts and the reviewer picks an action; e: answer returned
    const RUN = {
      accept: [["n", "P"], ["s", "P-C1", "planner"], ["h", "C1", "AA"], ["s", "C1-E1", "reviewer"], ["n", "E1"], ["s", "E1-E2", "executor"],
        ["n", "E2"], ["s", "E2-C3", "executor"], ["h", "C3", "AA"], ["s", "C3-END", "ours"], ["e"]],
      reexec: [["n", "P"], ["s", "P-C1", "planner"], ["h", "C1", "AA"], ["s", "C1-E1", "reviewer"], ["n", "E1"], ["s", "E1-E2", "executor"],
        ["n", "E2"], ["s", "E2-C3", "executor"], ["h", "C3", "AX"], ["s", "reexec", "executor"], ["n", "E1"], ["s", "E1-E2", "executor"],
        ["n", "E2"], ["s", "E2-C3", "executor"], ["h", "C3", "AA"], ["s", "C3-END", "ours"], ["e"]],
      replan: [["n", "P"], ["s", "P-C1", "planner"], ["h", "C1", "AR"], ["s", "replan", "planner"], ["n", "P"], ["s", "P-C1", "planner"],
        ["h", "C1", "AA"], ["s", "C1-E1", "reviewer"], ["n", "E1"], ["s", "E1-E2", "executor"], ["n", "E2"], ["s", "E2-C3", "executor"],
        ["h", "C3", "AA"], ["s", "C3-END", "ours"], ["e"]],
    };
    const STATIC = { accept: [["C1", "AA"], ["C3", "AA"], ["END"]], reexec: [["C3", "AX"]], replan: [["C1", "AR"]] };
    const bars = tabs.map((t) => { const p = document.createElement("i"); p.className = "prog"; p.setAttribute("aria-hidden", "true"); t.appendChild(p); return p; });

    /* an orthogonal polyline with rounded corners: its SVG path, its length and the point at any distance along it */
    const r2 = (v) => Math.round(v * 100) / 100;
    function route(pts, rad = 0) {
      const parts = [];
      let cur = pts[0], d = `M${r2(cur.x)},${r2(cur.y)}`;
      const lineTo = (p) => { parts.push({ a: cur, b: p, len: Math.hypot(p.x - cur.x, p.y - cur.y) }); d += ` L${r2(p.x)},${r2(p.y)}`; cur = p; };
      for (let i = 1; i < pts.length; i++) {
        const p = pts[i], nx = pts[i + 1];
        if (!nx || !rad) { lineTo(p); continue; }
        const l1 = Math.hypot(p.x - cur.x, p.y - cur.y), l2 = Math.hypot(nx.x - p.x, nx.y - p.y);
        if (l1 < 1 || l2 < 1) { lineTo(p); continue; }
        const din = { x: (p.x - cur.x) / l1, y: (p.y - cur.y) / l1 }, dout = { x: (nx.x - p.x) / l2, y: (nx.y - p.y) / l2 };
        const cross = din.x * dout.y - din.y * dout.x, r = Math.min(rad, l1 / 2, l2 / 2);
        if (Math.abs(cross) < 0.5) { lineTo(p); continue; }
        lineTo({ x: p.x - din.x * r, y: p.y - din.y * r });
        const c = { x: cur.x + dout.x * r, y: cur.y + dout.y * r }, t2 = { x: p.x + dout.x * r, y: p.y + dout.y * r };
        parts.push({ c, din, dout, r, len: (Math.PI / 2) * r });
        d += ` A${r2(r)},${r2(r)} 0 0 ${cross > 0 ? 1 : 0} ${r2(t2.x)},${r2(t2.y)}`;
        cur = t2;
      }
      const len = parts.reduce((n, q) => n + q.len, 0);
      const at = (s) => {
        for (let i = 0; i < parts.length; i++) {
          const q = parts[i];
          if (s <= q.len || i === parts.length - 1) {
            const u = q.len ? Math.max(0, Math.min(1, s / q.len)) : 1;
            if (q.a) return { x: q.a.x + (q.b.x - q.a.x) * u, y: q.a.y + (q.b.y - q.a.y) * u };
            const k = u * Math.PI / 2;
            return { x: q.c.x + q.r * (q.din.x * Math.sin(k) - q.dout.x * Math.cos(k)), y: q.c.y + q.r * (q.din.y * Math.sin(k) - q.dout.y * Math.cos(k)) };
          }
          s -= q.len;
        }
        return cur;
      };
      return { d, len, at };
    }
    // a filled arrowhead whose tip is exactly at `tip`, pointing along (dx, dy)
    const head = (tip, dx, dy, s = 7) => {
      const bx = tip.x - dx * s, by = tip.y - dy * s, w = s * 0.6;
      return `M${r2(tip.x)},${r2(tip.y)} L${r2(bx - dy * w)},${r2(by + dx * w)} L${r2(bx + dy * w)},${r2(by - dx * w)} Z`;
    };

    let G = null, trail = null, dot = null, glow = null, litG = null;
    function geometry() {
      const o = svg.getBoundingClientRect();
      const R = (k) => { const r = N(k).getBoundingClientRect(); return { l: r.left - o.left, r: r.right - o.left, t: r.top - o.top, b: r.bottom - o.top, x: (r.left + r.right) / 2 - o.left, y: (r.top + r.bottom) / 2 - o.top }; };
      const B = { P: R("P"), C1: R("C1"), E1: R("E1"), C2: R("C2"), E2: R("E2"), C3: R("C3"), END: R("END") };
      const x = B.P.x, AH = 7, IN = 15, rad = 10;
      const left = Math.min(B.P.l, B.E1.l, B.E2.l), right = Math.max(B.P.r, B.E1.r, B.E2.r);
      const lane = Math.max(12, Math.min(24, left - 6, o.width - right - 6));
      const pt = (X, Y) => ({ x: X, y: Y });
      const lines = {}, heads = {}, moves = {}, trails = {};
      for (const k of ["P-C1", "C1-E1", "E1-C2", "C2-E2", "E2-C3", "C3-END"]) {
        const [a, b] = k.split("-");
        lines[k] = route([pt(x, B[a].b), pt(x, B[b].t - AH)]);
        heads[k] = head(pt(x, B[b].t), 0, 1);
      }
      for (const k of ["P-C1", "C1-E1", "E1-E2", "E2-C3", "C3-END"]) {
        const [a, b] = k.split("-");
        moves[k] = route([pt(x, B[a].b - IN), pt(x, B[b].t + IN)]);
        trails[k] = route([pt(x, B[a].b), pt(x, B[b].t)]);
      }
      const lx = left - lane, rx = right + lane, arcs = {};
      // re-plan: out of the plan check's left side, up the left lane, into the planner's left side
      const rp = (x0, x1) => [pt(x0, B.C1.y), pt(lx, B.C1.y), pt(lx, B.P.y), pt(x1, B.P.y)];
      arcs.replan = { line: route(rp(B.C1.l, B.P.l - AH), rad), head: head(pt(B.P.l, B.P.y), 1, 0) };
      moves.replan = route(rp(B.C1.l + IN, B.P.l + IN), rad); trails.replan = route(rp(B.C1.l, B.P.l), rad);
      // re-execute: out of the answer check's right side, up the right lane, into the first executor's right side
      const rx_ = (x0, x1) => [pt(x0, B.C3.y), pt(rx, B.C3.y), pt(rx, B.E1.y), pt(x1, B.E1.y)];
      arcs.reexec = { line: route(rx_(B.C3.r, B.E1.r + AH), rad), head: head(pt(B.E1.r, B.E1.y), -1, 0) };
      moves.reexec = route(rx_(B.C3.r - IN, B.E1.r - IN), rad); trails.reexec = route(rx_(B.C3.r, B.E1.r), rad);
      return { lines, heads, arcs, moves, trails, IN };
    }

    let scn = ORDER[0], steps = [], si = 0, st = 0, done = 0, total = 1, raf = 0, last = 0, lit = [];
    let visible = false, userPaused = false;
    // SVG nodes are built with createElementNS (no innerHTML on SVG), which every engine handles the same way
    const NS = "http://www.w3.org/2000/svg";
    const el = (tag, attrs, parent) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (parent) parent.appendChild(e); return e; };
    const litPath = (k, col) => { const e = el("path", { class: "lit", d: G.trails[k].d }, litG); e.style.stroke = col; };
    const relight = () => { if (!litG || !G) return; while (litG.firstChild) litG.removeChild(litG.firstChild); lit.forEach(({ k, col }) => litPath(k, col)); };
    const hideDot = () => { [dot, glow, trail].forEach((el) => { if (el) el.style.opacity = "0"; }); };
    function draw() {
      G = geometry();
      while (svg.firstChild) svg.removeChild(svg.firstChild);
      for (const k in G.lines) { el("path", { class: k.includes("C2") ? "main opt" : "main", d: G.lines[k].d }, svg); el("path", { class: "ah", d: G.heads[k] }, svg); }
      for (const k of ["replan", "reexec"]) {
        const g = el("g", { class: `arc ${k}` }, svg);
        el("path", { d: G.arcs[k].line.d }, g); el("path", { class: "ah", d: G.arcs[k].head }, g);
      }
      litG = el("g", { class: "lit-g" }, svg);
      trail = el("path", { class: "trail", d: "" }, svg);
      glow = el("circle", { class: "glow", r: 12 }, svg);
      dot = el("circle", { class: "dot", r: 6 }, svg);
      hideDot();
      relight();
      const s = steps[si];
      if (!REDUCED && s && s.t === "s") { startSeg(s); update(s, st / s.d); }
    }

    const hit = (k, a, on) => { N(k).classList.toggle("is-hit", on); if (a) N(a).classList.toggle("is-on", on); };
    const clear = () => {
      $$(".is-on, .is-hit", card).forEach((el) => el.classList.remove("is-on", "is-hit"));
      lit = []; relight(); hideDot();
    };
    function startSeg(s) {
      const col = COL[s.c], t = G.trails[s.k];
      trail.setAttribute("d", t.d);
      trail.style.stroke = col;
      trail.style.strokeDasharray = `${r2(t.len)} ${r2(t.len + 40)}`;
      trail.style.strokeDashoffset = String(r2(t.len));
      trail.style.opacity = "1";
      dot.style.fill = col; glow.style.fill = col;
    }
    function update(s, k) {
      const e = k < 0.5 ? 2 * k * k : 1 - Math.pow(-2 * k + 2, 2) / 2;
      const m = G.moves[s.k], q = m.at(e * m.len), t = G.trails[s.k];
      dot.setAttribute("cx", r2(q.x)); dot.setAttribute("cy", r2(q.y));
      glow.setAttribute("cx", r2(q.x)); glow.setAttribute("cy", r2(q.y));
      dot.style.opacity = "1"; glow.style.opacity = "0.22";
      trail.style.strokeDashoffset = String(r2(t.len - Math.max(0, Math.min(t.len, e * m.len - G.IN))));
    }
    function plan(name) {
      return RUN[name].map(([t, k, c]) => {
        if (t === "s") return { t, k, c, d: Math.max(450, Math.min(1300, G.moves[k].len / 0.16)) };
        if (t === "n") return { t, k, d: 380 };
        if (t === "h") return { t, k, a: c, d: 1200 };
        return { t, d: 1800 };
      });
    }
    function enter(s) {
      if (s.t === "n") N(s.k).classList.add("is-on");
      else if (s.t === "h") hit(s.k, s.a, true);
      else if (s.t === "e") N("END").classList.add("is-on");
      else startSeg(s);
    }
    function exit(s) {
      if (s.t === "n") N(s.k).classList.remove("is-on");
      else if (s.t === "h") hit(s.k, s.a, false);
      else if (s.t === "e") N("END").classList.remove("is-on");
      else { lit.push({ k: s.k, col: COL[s.c] }); litPath(s.k, COL[s.c]); hideDot(); }
    }
    const progress = (v) => bars.forEach((b, i) => { b.classList.toggle("on", ORDER[i] === scn && !REDUCED); if (ORDER[i] === scn) b.style.setProperty("--p", v.toFixed(4)); });

    function select(name, focus) {
      scn = name;
      card.dataset.scn = name;
      tabs.forEach((t) => { const on = t.dataset.scn === name; t.setAttribute("aria-selected", String(on)); t.tabIndex = on ? 0 : -1; if (on && focus) t.focus(); });
      stage.setAttribute("aria-labelledby", `lp-tab-${name}`);
      clear();
      if (REDUCED) {
        STATIC[name].forEach(([k, a]) => (k === "END" ? N("END").classList.add("is-on") : hit(k, a, true)));
        const seen = new Set();
        RUN[name].forEach(([t, k, c]) => { if (t === "s" && !seen.has(k)) { seen.add(k); lit.push({ k, col: COL[c] }); } });
        relight();
        return;
      }
      steps = plan(name); si = 0; st = 0; done = 0;
      total = steps.reduce((n, s) => n + s.d, 0);
      enter(steps[0]);
      progress(0);
      kick();
    }
    const running = () => visible && !userPaused && !document.hidden && !REDUCED;
    const kick = () => { if (!raf && running()) raf = requestAnimationFrame(frame); };
    function frame(now) {
      raf = 0;
      if (!running()) { last = 0; return; }
      const dt = last ? Math.min(50, now - last) : 0;
      last = now;
      st += dt;
      while (st >= steps[si].d) {
        st -= steps[si].d; done += steps[si].d; exit(steps[si]); si++;
        if (si >= steps.length) { select(ORDER[(ORDER.indexOf(scn) + 1) % ORDER.length]); return; }
        enter(steps[si]);
      }
      if (steps[si].t === "s") update(steps[si], st / steps[si].d);
      progress((done + st) / total);
      raf = requestAnimationFrame(frame);
    }

    tabs.forEach((t) => t.addEventListener("click", () => select(t.dataset.scn)));
    $(".loop-tabs", card).addEventListener("keydown", (e) => {
      if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
      e.preventDefault();
      const i = ORDER.indexOf(scn) + (e.key === "ArrowRight" ? 1 : -1);
      select(ORDER[(i + ORDER.length) % ORDER.length], true);
    });
    if (!REDUCED) {
      pause.hidden = false;
      pause.addEventListener("click", () => {
        userPaused = !userPaused;
        pause.setAttribute("aria-pressed", String(userPaused));
        pause.setAttribute("aria-label", userPaused ? "Play animation" : "Pause animation");
        kick();
      });
    }
    document.addEventListener("visibilitychange", kick);
    window.addEventListener("pageshow", kick);
    if ("IntersectionObserver" in window) {
      new IntersectionObserver((es) => { visible = es[es.length - 1].isIntersecting; kick(); }, { threshold: 0.15 }).observe(stage);
    } else visible = true;

    draw();
    select(scn);
    // redraw (without restarting the run) whenever the stage or any box changes size: resize, zoom, font load, wrapping
    let pending = 0;
    const redraw = () => { pending = 0; draw(); };
    const later = () => { if (!pending) pending = requestAnimationFrame(redraw); };
    if ("ResizeObserver" in window) {
      const ro = new ResizeObserver(later);
      [stage, ...$$(".lp-node, .lp-check, .lp-end, .lp-actions", card)].forEach((el) => ro.observe(el));
    }
    window.addEventListener("resize", later);
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(later);
  }

  header();
  tablists();
  details();
  placeholders();
  bibtex();
  wall();
  loop();
  reveal();
  counters(".hero .stats dt, #tools .tile b");
  autoTabs('#method .fig-tabs', 16000);
  autoTabs('#tools .fig-tabs', 16000);
  if (!D) return;
  results();
  reviewChart();
  checksChart();
  commercialChart();
  toolsChart();
  iclChart();
  routerChart();
  runtimeChart();
  perception();
  $("#tools-mode").addEventListener("click", (e) => { const b = e.target.closest("button[data-mode]"); if (b) toolsChart(b.dataset.mode); });
  $("#router-mode").addEventListener("click", (e) => { const b = e.target.closest("button[data-m]"); if (b) routerChart(Number(b.dataset.m)); });
  $$(".chart").forEach(tooltips);
  examples();
})();
