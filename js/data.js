// GeoTENET project page data. Every value is copied from the paper (GeoTENET.pdf); `page` gives the PDF page of the
// source table or figure. Gains and differences are the paper's own figures (strings), never recomputed here.
window.GEOTENET_DATA = {
  /* Hero wall: square tiles cut from the paper's embedded figure images (sources in notes/figure_sources.md).
     Two states: the same scene before and after, or raw and with a tool output; the badge words are the figure's. */
  wall: [
    { id: "flood-ba", label: "Flooded roads", fig: "1", page: 1, states: [{ src: "assets/wall/flood-ba-a.jpg", badge: "before flooding" }, { src: "assets/wall/flood-ba-b.jpg", badge: "after flooding" }] },
    { id: "flood-roads", label: "Road length", fig: "1", page: 1, states: [{ src: "assets/wall/flood-roads-a.jpg", badge: "single agent" }, { src: "assets/wall/flood-roads-b.jpg", badge: "GeoTENET-27B" }] },
    { id: "xbd-pp", label: "xBD image pair", fig: "S2", page: 13, states: [{ src: "assets/wall/xbd-pp-a.jpg", badge: "pre-event" }, { src: "assets/wall/xbd-pp-b.jpg", badge: "post-event" }] },
    { id: "xbd-dmg", label: "Building damage", fig: "S2", page: 13, states: [{ src: "assets/wall/xbd-dmg-a.jpg", badge: "post-event" }, { src: "assets/wall/xbd-dmg-b.jpg", badge: "building damage" }] },
    { id: "s9-flood", label: "Flood water", fig: "S9", page: 20, states: [{ src: "assets/wall/s9-flood-a.jpg", badge: "pre-event" }, { src: "assets/wall/s9-flood-b.jpg", badge: "post-event" }] },
    { id: "kodagu-mask", label: "Kodagu landslides", fig: "S12", page: 23, states: [{ src: "assets/wall/kodagu-mask-a.jpg", badge: "true color" }, { src: "assets/wall/kodagu-mask-b.jpg", badge: "re-run masks" }] },
    { id: "nepal-mask", label: "Nepal landslides", fig: "S12", page: 23, states: [{ src: "assets/wall/nepal-mask-a.jpg", badge: "true color" }, { src: "assets/wall/nepal-mask-b.jpg", badge: "re-run masks" }] },
    { id: "s13-veg", label: "Vegetation", fig: "S13", page: 24, states: [{ src: "assets/wall/s13-veg-a.jpg", badge: "post-event" }, { src: "assets/wall/s13-veg-b.jpg", badge: "tool outputs" }] },
    { id: "s14-ba", label: "Blocked roads", fig: "S14", page: 25, states: [{ src: "assets/wall/s14-ba-a.jpg", badge: "pre-event" }, { src: "assets/wall/s14-ba-b.jpg", badge: "post-event" }] },
    { id: "s14-classes", label: "Road classes", fig: "S14", page: 25, states: [{ src: "assets/wall/s14-classes-a.jpg", badge: "classes 1, 2, 3" }, { src: "assets/wall/s14-classes-b.jpg", badge: "classes 2, 3" }] },
    { id: "runway", label: "Runway", fig: "S8", page: 19, states: [{ src: "assets/wall/runway.jpg", badge: "" }] },
    { id: "runway-27", label: "Runway number", fig: "S8", page: 19, states: [{ src: "assets/wall/runway-27.jpg", badge: "" }] },
    { id: "airplane", label: "Main airplane", fig: "S8", page: 19, states: [{ src: "assets/wall/airplane.jpg", badge: "" }] },
    { id: "pool", label: "Pool", fig: "2", page: 3, states: [{ src: "assets/wall/pool.jpg", badge: "" }] },
    { id: "tanks", label: "Storage tanks", fig: "S1", page: 13, states: [{ src: "assets/wall/tanks.jpg", badge: "" }] },
    { id: "baseball", label: "Baseball field", fig: "S10", page: 21, states: [{ src: "assets/wall/baseball.jpg", badge: "" }] },
    { id: "baseball-2", label: "Baseball fields", fig: "S10", page: 21, states: [{ src: "assets/wall/baseball-2.jpg", badge: "" }] },
    { id: "wildfire", label: "Santa Rosa", fig: "S11", page: 22, states: [{ src: "assets/wall/wildfire.jpg", badge: "" }] },
    { id: "wildfire-2", label: "Burned blocks", fig: "S11", page: 22, states: [{ src: "assets/wall/wildfire-2.jpg", badge: "" }] },
    { id: "wildfire-3", label: "Wildfire", fig: "S11", page: 22, states: [{ src: "assets/wall/wildfire-3.jpg", badge: "" }] },
    { id: "kodagu", label: "Kodagu", fig: "S12", page: 23, states: [{ src: "assets/wall/kodagu.jpg", badge: "" }] },
    { id: "nepal", label: "Nepal", fig: "S12", page: 23, states: [{ src: "assets/wall/nepal.jpg", badge: "" }] },
  ],
  /* Results explorer: one entry per table of the paper ------------------------------------------------------ */
  tables: [
    {
      id: "oea", tab: "OpenEarthAgent", page: 6, source: "Table 1",
      caption: "OpenEarthAgent: 1,169 evaluated questions, including 145 requiring generated outputs. Answer accuracy and trajectory metrics (%, higher is better); Eff: reference / max(agent, reference) tool calls. All agents use the same tools. GPT-5.5 scores non-generative answers against references (Ans); Gen requires a successful final call to the reference output tool.",
      best: true,
      columns: [
        { key: "Ans", label: "Ans", sub: "answer acc." }, { key: "Gen", label: "Gen", sub: "generation" },
        { key: "TAny", label: "T-Any" }, { key: "TOrd", label: "T-Ord" }, { key: "TEM", label: "T-EM" },
        { key: "ParAcc", label: "ParAcc" }, { key: "Eff", label: "Eff" },
      ],
      tiles: [
        { v: "82.22", label: "% Ans: answer accuracy of GeoTENET-27B", cls: "up" },
        { v: "95.86", label: "% Gen: final call to the reference output tool succeeds", cls: "up" },
        { v: "+5.11", label: "points over GPT-5.5 (95% CI [3.45, 6.86], p < 10⁻⁴)", cls: "up" },
        { v: "+6.08", label: "points over the zero-shot Qwen3.8-27B backbone (95% CI [4.25, 8.01], p < 10⁻⁴)", cls: "up" },
      ],
      note: "Values are mean ± standard error (open a row). The Qwen3.8-27B baseline is our backbone without adapters or review.",
      groups: [
        { name: "Commercial", rows: [
          { name: "GPT-5.5", v: [77.11, 86.21, 79.35, 74.14, 66.96, 58.52, 98.14], se: [1.79, 2.99, 1.31, 1.62, 2.02, 2.20, 0.28] },
          { name: "Gemini-3.1-Pro-Preview", v: [76.29, 86.90, 83.83, 79.94, 73.11, 58.36, 97.10], se: [1.90, 2.85, 1.01, 1.29, 1.67, 1.94, 0.36] },
          { name: "Claude-Opus-4.8", v: [77.05, 90.57, 83.80, 79.33, 70.27, 60.34, 96.89], se: [2.06, 2.94, 1.08, 1.42, 1.95, 2.22, 0.42] },
          { name: "GPT-5.2", v: [71.96, 86.21, 83.91, 79.74, 69.84, 57.76, 92.72], se: [1.79, 2.90, 1.03, 1.31, 1.81, 1.94, 0.65] },
        ] },
        { name: "Open-source", rows: [
          { name: "Qwen3.8-27B", v: [76.14, 94.48, 89.55, 85.32, 68.56, 56.96, 86.65], se: [1.87, 1.92, 0.72, 1.01, 1.96, 1.96, 0.90], note: "Our backbone without adapters or review." },
          { name: "Qwen3-32B", v: [49.90, 34.48, 72.50, 68.47, 51.54, 41.33, 92.93], se: [1.77, 4.78, 1.51, 1.66, 1.44, 1.22, 0.49] },
          { name: "Gemma-4-31B", v: [73.14, 87.59, 82.51, 78.71, 69.40, 57.80, 94.10], se: [1.80, 2.92, 1.09, 1.38, 1.86, 1.92, 0.55] },
          { name: "GLM-4.7-Flash-30B", v: [51.53, 45.52, 71.35, 69.31, 54.90, 44.92, 84.52], se: [2.15, 4.21, 1.66, 1.78, 2.29, 1.98, 0.90] },
          { name: "InternVL3.5-38B", v: [54.04, 68.28, 75.54, 72.79, 47.12, 37.80, 86.94], se: [1.90, 3.69, 1.49, 1.63, 1.46, 1.17, 0.60] },
          { name: "InternVL3.5-14B", v: [40.77, 55.86, 67.69, 64.84, 39.18, 32.43, 83.65], se: [1.78, 4.21, 1.40, 1.56, 1.95, 1.51, 0.74] },
          { name: "Qwen3.5-9B", v: [57.48, 75.17, 75.36, 72.27, 53.81, 39.97, 87.91], se: [1.80, 3.44, 1.23, 1.44, 2.18, 1.73, 0.77] },
        ] },
        { name: "Ours", rows: [
          { name: "GeoTENET-27B", ours: true, v: [82.22, 95.86, 90.62, 87.59, 78.07, 64.47, 87.11], se: [1.65, 1.73, 0.67, 0.87, 1.44, 2.03, 0.91] },
        ] },
      ],
    },
    {
      id: "dora", tab: "DORA v1.1", page: 6, source: "Table 2",
      caption: "DORA v1.1: 515 questions covering perception and assessment (T1), spatial relations (T2), operational planning (T3), temporal evolution (T4) and report synthesis (T5). Task accuracy and trajectory metrics (%, higher is better); DORA: macro-average of T1–T5; Eff: reference / max(agent, reference) tool calls. Shared tools and T5 summarizer. The planner and executor transfer without further adapter training.",
      best: true,
      columns: [
        { key: "DORA", label: "DORA", sub: "macro-avg." }, { key: "T1", label: "T1" }, { key: "T2", label: "T2" }, { key: "T3", label: "T3" },
        { key: "T4", label: "T4" }, { key: "T5", label: "T5" }, { key: "TAny", label: "T-Any" }, { key: "TOrd", label: "T-Ord" },
        { key: "TEM", label: "T-EM" }, { key: "ParAcc", label: "ParAcc" }, { key: "Eff", label: "Eff" },
      ],
      tiles: [
        { v: "70.06", label: "% macro-average accuracy, without further adapter training", cls: "up" },
        { v: "+5.37", label: "points over Claude Opus 4.8 (95% CI [3.42, 7.41], p < 10⁻⁴)", cls: "up" },
        { v: "+6.50", label: "points over the zero-shot Qwen3.8-27B backbone (95% CI [4.37, 8.90], p < 10⁻⁴)", cls: "up" },
        { v: "T1–T5", label: "highest of the compared v1.1 agents on all five task dimensions", cls: "up" },
      ],
      note: "Mean ± standard error (open a row). The unranked Gold Trajectory row executes the reference tool sequences. GeoTENET has lower Eff than the backbone (87.66% versus 90.58%).",
      groups: [
        { name: "Reference (unranked)", rows: [
          { name: "Gold Trajectory", ref: true, v: [80.80, 76.35, 68.28, 82.68, 90.32, 86.35, 100.00, 100.00, 100.00, 100.00, 100.00], note: "Executes the reference tool sequences; unranked." },
        ] },
        { name: "Commercial", rows: [
          { name: "GPT-5.5", v: [64.10, 59.26, 58.83, 63.23, 69.24, 69.91, 67.17, 60.61, 35.41, 41.46, 97.04], se: [3.20, 5.41, 4.73, 4.80, 9.90, 3.65, 2.04, 1.82, 2.06, 1.69, 0.63] },
          { name: "Claude Opus 4.8", v: [64.69, 58.46, 60.68, 66.23, 67.78, 70.32, 71.27, 65.76, 38.56, 45.24, 92.14], se: [2.79, 5.17, 4.00, 4.54, 9.19, 3.59, 1.44, 1.27, 1.82, 1.44, 1.46] },
          { name: "Gemini 3.1 Pro", v: [47.99, 46.64, 45.13, 52.32, 57.15, 38.71, 69.84, 64.31, 38.96, 44.65, 94.70], se: [2.40, 4.37, 4.38, 4.45, 7.56, 4.58, 1.68, 1.48, 2.14, 1.80, 1.35] },
        ] },
        { name: "Open-source", rows: [
          { name: "Qwen3.8-27B", v: [63.56, 57.96, 60.60, 64.23, 64.35, 70.69, 74.70, 67.45, 36.57, 44.12, 90.58], se: [2.86, 4.99, 4.47, 4.71, 9.17, 3.36, 1.26, 1.21, 2.15, 1.57, 1.63], note: "Our backbone without adapters or review." },
          { name: "Gemma-4-31B", v: [60.73, 58.10, 63.61, 64.23, 61.62, 56.07, 70.23, 64.67, 37.11, 43.43, 93.10], se: [3.54, 5.09, 4.40, 4.82, 13.12, 4.39, 1.16, 1.12, 1.89, 1.72, 1.89] },
          { name: "GLM-4.7-Flash-30B", v: [43.27, 43.59, 44.64, 45.88, 35.18, 47.07, 63.67, 58.18, 31.46, 34.81, 81.47], se: [3.49, 5.00, 5.46, 7.27, 7.91, 5.08, 1.86, 1.70, 2.08, 1.97, 2.19] },
        ] },
        { name: "Ours", rows: [
          { name: "GeoTENET-27B", ours: true, v: [70.06, 67.48, 66.91, 69.73, 70.94, 75.22, 80.14, 73.20, 39.64, 46.85, 87.66], se: [3.12, 5.21, 4.36, 4.60, 9.71, 4.16, 1.34, 1.36, 2.08, 1.72, 1.89] },
        ] },
      ],
    },
    {
      id: "eb", tab: "Earth-Bench", page: 7, source: "Table 3",
      caption: "Earth-Bench (Auto-Planning, which supplies no workflow): 247 source records covering spectral imagery, remote-sensing products and RGB imagery. Accuracy by input type and trajectory metrics (%); Eff: agent / reference tool calls (closer to 1 is better). Baselines are from Earth-Agent; we use its evaluator.",
      best: true,
      columns: [
        { key: "Acc", label: "Acc" }, { key: "Spectrum", label: "Spectrum" }, { key: "Products", label: "Products" }, { key: "RGB", label: "RGB" },
        { key: "TAny", label: "T-Any" }, { key: "TOrd", label: "T-Ord" }, { key: "TEM", label: "T-EM" }, { key: "ParAcc", label: "ParAcc" },
        { key: "Eff", label: "Eff", sub: "closer to 1", heat: false, best: false },
      ],
      tiles: [
        { v: "71.26", label: "% Auto-Planning accuracy of GeoTENET-27B", cls: "up" },
        { v: "+5.27", label: "points over the best published baseline, GPT-5 (65.99%)", cls: "up" },
        { v: "66.67 / 76.67", label: "% on spectral / RGB imagery, the highest among the compared agents", cls: "up" },
        { v: "2.01", label: "agent-to-reference tool-call ratio, against GPT-5's 2.36" },
      ],
      note: "GPT-5 is stronger on remote-sensing products and DeepSeek-V3.1 on parameter agreement. Our run follows Earth-Agent's answer extraction and subset split; these aggregate results do not permit a paired significance test.",
      groups: [
        { name: "Baselines (reported by Earth-Agent)", rows: [
          { name: "GPT-5", v: [65.99, 61.00, 75.00, 59.32, 68.74, 57.71, 44.97, 26.11, 2.36] },
          { name: "Gemini-2.5", v: [52.23, 52.00, 62.50, 47.46, 58.04, 45.31, 31.32, 17.26, 3.00] },
          { name: "GPT-4o", v: [43.72, 37.00, 54.55, 45.76, 65.65, 50.76, 46.26, 26.55, 2.12] },
          { name: "Kimi-K2", v: [50.61, 38.00, 62.50, 54.24, 71.03, 57.57, 42.11, 25.90, 1.85] },
          { name: "DeepSeek-V3.1", v: [51.42, 47.00, 50.00, 55.93, 78.31, 62.73, 48.54, 30.81, 2.61] },
          { name: "Qwen3-Max", v: [50.20, 45.00, 56.82, 49.15, 69.56, 53.28, 37.02, 21.83, 1.88] },
          { name: "Seed-1.6", v: [52.48, 40.00, 65.06, 55.93, 55.43, 40.67, 28.39, 18.32, 1.31] },
          { name: "LLaMA-4", v: [44.94, 36.00, 60.23, 37.29, 16.51, 2.45, 1.70, 1.30, 0.29] },
          { name: "Qwen-Plus", v: [42.51, 33.00, 53.41, 42.37, 52.04, 30.75, 11.69, 9.12, 1.51] },
          { name: "GLM-4.5v", v: [32.86, 33.33, 43.18, 16.95, 42.48, 28.57, 14.12, 11.02, 1.71] },
          { name: "Mistral", v: [29.96, 24.00, 36.36, 30.51, 27.73, 11.78, 9.13, 7.24, 0.96] },
          { name: "Qwen3-32B", v: [20.65, 12.00, 27.27, 25.42, 39.76, 21.56, 9.51, 8.17, 2.73] },
          { name: "InternVL-3.5", v: [26.72, 19.00, 36.36, 25.42, 8.83, 3.87, 2.02, 1.46, 0.12] },
        ] },
        { name: "Ours", rows: [
          { name: "GeoTENET-27B", ours: true, v: [71.26, 66.67, 72.73, 76.67, 83.46, 68.29, 55.60, 28.57, 2.01] },
        ] },
      ],
      rowNote: "Reported by Earth-Agent; Earth-Agent's evaluator.",
      oursNote: "Our run follows Earth-Agent's answer extraction and subset split.",
    },
    {
      id: "geo-oea", tab: "Geo-specialized agents", variant: "(a) OpenEarthAgent, official evaluator", page: 7, source: "Table 4(a)",
      caption: "Comparison with geo-specialized agents on OpenEarthAgent with its official evaluator (gpt-4o-mini judge), unlike the main OpenEarthAgent table. Earth-Agent-Pro results are from its paper, and “our setup” rows are zero-shot single agents with our tools. All values in %; each agent uses its own tools.",
      best: false,
      colGroups: [["Task Accuracy", 2], ["Tool Selection F1", 4], ["Tool-Order Fidelity", 3]],
      columns: [
        { key: "Ans", label: "Ans." }, { key: "Gen", label: "Gen." }, { key: "Per", label: "Per." }, { key: "Op", label: "Op." },
        { key: "Logic", label: "Logic" }, { key: "GIS", label: "GIS" }, { key: "AnyOr", label: "AnyOr." }, { key: "SameOr", label: "SameOr." }, { key: "Uni", label: "Uni." },
      ],
      tiles: [
        { v: "58.36", label: "% Ans of GeoTENET-9B, all three roles on Qwen3.5-9B with unchanged tools", cls: "up" },
        { v: "47.06", label: "% Ans of the tuned Earth-Agent-Pro-9B (published)" },
        { v: "46.28", label: "% Ans of zero-shot Qwen3.5-9B in our setup, within 0.78 points of Earth-Agent-Pro-9B" },
        { v: "84.14", label: "% Gen of GeoTENET-9B", cls: "up" },
      ],
      note: "Since Earth-Agent-Pro uses a 9B backbone, GeoTENET is also trained on Qwen3.5-9B with the same recipe. The code of Earth-Agent-Pro is not publicly available, so its published results and evaluation protocol are used.",
      groups: [
        { name: "GPT-5", rows: [
          { name: "Earth-Agent-Pro (GPT-5)", v: [56.54, 74.01, 62.30, 55.68, 35.15, 95.59, 64.23, 64.80, 70.97], note: "Published results from Earth-Agent-Pro; its own tools." },
          { name: "GPT-5, our setup", v: [60.40, 72.41, 52.38, 69.39, 15.02, 98.07, 51.84, 51.59, 54.84], note: "Zero-shot single agent with our tools." },
        ] },
        { name: "9B backbone", rows: [
          { name: "Qwen3.5-9B, our setup", v: [46.28, 75.17, 39.42, 61.31, 44.44, 87.29, 45.76, 44.82, 52.96], note: "Zero-shot single agent with our tools." },
          { name: "Earth-Agent-Pro-9B (tuned)", v: [47.06, 72.99, 57.70, 44.79, 44.80, 96.12, 70.58, 68.70, 73.95], note: "Published results from Earth-Agent-Pro; its own tools." },
          { name: "GeoTENET-9B", ours: true, v: [58.36, 84.14, 46.19, 65.70, 32.81, 97.54, 76.95, 75.15, 81.49], note: "GeoTENET trained on Qwen3.5-9B with our recipe, running all three roles on it with unchanged tools." },
        ] },
      ],
    },
    {
      id: "geo-eb", tab: "Geo-specialized agents", variant: "(b) Earth-Bench", page: 7, source: "Table 4(b)",
      caption: "Comparison with geo-specialized agents: Earth-Bench accuracy (Auto-Planning, %); baselines are from the cited papers, and each agent uses its own tools. The code of RSure-Agent and OpenEarth-Agent is not publicly available, so their published results and evaluation protocols are used.",
      best: true,
      columns: [{ key: "Acc", label: "Acc" }],
      tiles: [
        { v: "71.26", label: "% GeoTENET-27B", cls: "up" },
        { v: "70.2", label: "% RSure-Agent (GPT-5.5)" },
        { v: "68.1", label: "% RSure-Agent (GPT-5)" },
        { v: "67.61", label: "% OpenEarth-Agent (GPT-5)" },
      ],
      note: "",
      groups: [
        { name: "Published geo-specialized agents", rows: [
          { name: "RSure-Agent (GPT-5)", dp: 1, v: [68.1], note: "Published result of RSure-Agent." },
          { name: "RSure-Agent (GPT-5.5)", dp: 1, v: [70.2], note: "Published result of RSure-Agent." },
          { name: "OpenEarth-Agent (GPT-5)", v: [67.61], note: "Published result of OpenEarth-Agent." },
        ] },
        { name: "Ours", rows: [
          { name: "GeoTENET-27B", ours: true, v: [71.26], note: "Earth-Bench, Auto-Planning." },
        ] },
      ],
    },
    {
      id: "terra", tab: "TerraScope-Bench", page: 16, source: "Table S5",
      caption: "TerraScope-Bench, open-ended, under the protocol of Earth-Agent-Pro: 3,549 released questions covering five land-cover tasks on 10 m Sentinel-2 RGB images; question counts are in parentheses. Our Avg. is question-weighted; baseline scores and averages are reproduced as reported by Earth-Agent-Pro.",
      best: true,
      columns: [
        { key: "Bound", label: "Bound.", sub: "(855)" }, { key: "Rank", label: "Rank.", sub: "(855)" }, { key: "Cov", label: "Cov.", sub: "(855)" },
        { key: "Area", label: "Area", sub: "(855)" }, { key: "Dist", label: "Dist.", sub: "(129)" }, { key: "Avg", label: "Avg." },
      ],
      tiles: [
        { v: "69.01", label: "% average accuracy of GeoTENET-9B", cls: "up" },
        { v: "50.58", label: "% Earth-Agent-Pro (Qwen3.5-9B)" },
        { v: "42.60", label: "% TerraScope" },
        { v: "below 6%", label: "distance measurement, for every method" },
      ],
      note: "For these questions a land-cover segmentation tool is added that reports the area and share of each class and the adjacency and distance between classes. The gains come from boundary detection, ranking, coverage and area.",
      groups: [
        { name: "Reported by Earth-Agent-Pro", rows: [
          { name: "GeoChat", v: [57.54, 58.83, 12.16, 0.12, 0.78, 31.02] },
          { name: "TEOChat", v: [56.14, 65.85, 7.25, 0.12, 0.00, 31.16] },
          { name: "EarthDial", v: [55.09, 52.98, 7.02, 0.00, 0.00, 27.73] },
          { name: "LHRS-Bot", v: [55.20, 56.73, 8.07, 1.55, 0.00, 28.97] },
          { name: "EarthMind", v: [54.85, 59.77, 12.28, 4.65, 0.00, 30.74] },
          { name: "TerraScope", v: [66.20, 69.94, 40.70, 0.00, 0.00, 42.60] },
          { name: "Earth-Agent-Pro (GPT-5)", v: [66.43, 70.64, 40.35, 31.58, 1.55, 50.41] },
          { name: "Earth-Agent-Pro (Qwen3.5-9B)", v: [66.43, 71.35, 40.35, 31.58, 1.55, 50.58] },
        ] },
        { name: "Ours", rows: [
          { name: "GeoTENET-9B", ours: true, v: [86.32, 84.56, 60.35, 54.39, 5.43, 69.01], note: "Rules of Earth-Agent-Pro's protocol applied with our own implementation, since its scorer is not released." },
        ] },
      ],
      rowNote: "Score and average reproduced as reported by Earth-Agent-Pro.",
    },
  ],

  /* Analysis charts --------------------------------------------------------------------------------------------- */
  charts: {
    // Figure 3, p. 7: answer accuracy (%) without -> with review; gains as printed in the figure
    review: {
      page: 7,
      tiers: [
        { label: "Zero-shot roles", rows: [
          { name: "Single agent", from: 76.34, to: 77.86, gain: "+1.52" },
          { name: "Planner-Executor", from: 72.29, to: 79.00, gain: "+6.71", dual: true },
        ] },
        { label: "Tuned roles", rows: [
          { name: "Single agent", from: 76.20, to: 77.96, gain: "+1.76" },
          { name: "Planner-Executor (GeoTENET)", from: 75.95, to: 83.05, gain: "+7.10", dual: true, ours: true },
        ] },
      ],
    },
    // Table S6, p. 16: checks enabled cumulatively
    checks: {
      page: 16,
      tiers: [
        { label: "Both roles zero-shot", rows: [
          { name: "No review", v: 72.29, d: "—" }, { name: "+ Plan check", v: 76.44, d: "+4.15" },
          { name: "+ Tool-result check", v: 76.51, d: "+0.07" }, { name: "+ Answer check", v: 79.00, d: "+2.49" },
        ] },
        { label: "Both roles tuned", ours: true, rows: [
          { name: "No review", v: 75.95, d: "—" }, { name: "+ Plan check", v: 80.42, d: "+4.47" },
          { name: "+ Tool-result check", v: 80.70, d: "+0.28" }, { name: "+ Answer check", v: 83.05, d: "+2.35" },
        ] },
      ],
    },
    // Figure S7, p. 17: single agents without -> with our reviewer
    commercial: {
      page: 17,
      rows: [
        { name: "GPT-5.2", from: 70.89, to: 75.12, gain: "+4.23" },
        { name: "GPT-5.5", from: 78.33, to: 79.82, gain: "+1.49" },
        { name: "Claude Opus 4.8", from: 78.13, to: 79.25, gain: "+1.12" },
        { name: "Gemini 3.1 Pro", from: 78.11, to: 76.91, gain: "−1.20" },
      ],
    },
    // Table 6, p. 8: trained planner and executor fixed
    tools: {
      page: 8,
      rows: [
        { name: "Original tools, no reviewer", Ans: 68.28, Gen: 87.76, dAns: "—", dGen: "—" },
        { name: "Updated tools, no reviewer", Ans: 75.95, Gen: 89.80, dAns: "+7.67", dGen: "+2.04" },
        { name: "Original tools, reviewer", Ans: 72.20, Gen: 89.80, dAns: "+3.92", dGen: "+2.04" },
        { name: "Updated tools and reviewer", Ans: 83.05, Gen: 93.88, dAns: "+14.77", dGen: "+6.12", ours: true },
      ],
    },
    // Figure S6, p. 16: in-context demonstrations k for both zero-shot roles, versus both roles tuned
    icl: {
      page: 16,
      rows: [
        { name: "k = 0 (zero-shot)", v: 72.29, d: "0.00" },
        { name: "k = 1", v: 72.75, d: "+0.46" },
        { name: "k = 3", v: 73.02, d: "+0.73" },
        { name: "k = 5", v: 73.17, d: "+0.88" },
        { name: "Both roles tuned", v: 75.95, d: "+3.66", ours: true },
      ],
    },
    // Table S10, p. 18: utility (x100) on 2,452 requests; null = unavailable candidate (a dash in the paper)
    router: {
      page: 18,
      metrics: ["All", "List", "Single", "Ref.", "Absent", "SAR"],
      tiers: [
        { label: "Individual detectors", rows: [
          { name: "G-DINO", v: [13.5, 14.2, 10.3, 15.9, 11.0, 10.0] },
          { name: "SAM3", v: [34.7, 35.3, 28.8, 27.6, 80.8, 13.8] },
          { name: "Rex-Omni", v: [36.5, 47.6, null, 19.2, 55.3, 19.6] },
          { name: "LAE", v: [40.9, 48.3, 22.6, 25.6, 78.5, 15.7] },
          { name: "ITC-OVAD", v: [44.3, 55.1, 21.9, 11.0, 99.1, 21.6] },
          { name: "RSCoVLM", v: [45.5, 46.2, 31.5, 67.9, 69.9, null] },
        ] },
        { label: "Selection among the same candidates", rows: [
          { name: "Rule-based", v: [53.8, 61.7, 27.4, 49.6, 68.5, 29.8] },
          { name: "Zero-shot router", v: [57.0, 63.9, 44.5, 58.8, 58.4, 30.6] },
          { name: "Trained router", v: [61.1, 68.4, 50.0, 66.2, 60.3, 29.4], ours: true },
        ] },
        { label: "Oracle (best candidate per request)", rows: [
          { name: "Oracle", v: [71.1, 75.5, 58.2, 73.7, 100.0, 35.3], oracle: true },
        ] },
      ],
    },
    // Table S7, p. 17: minutes per record on 100 records
    runtime: {
      page: 17,
      cols: ["Planner", "Executor / single", "Reviewer", "Replanning", "Tools"],
      tiers: [
        { label: "Single agent", rows: [
          { name: "Zero-shot single", mean: 0.94, median: 0.35, parts: [null, 0.41, null, null, 0.53], calls: 5.7, rounds: 4.65 },
          { name: "Tuned single", mean: 1.04, median: 0.47, parts: [null, 0.59, null, null, 0.45], calls: 6.9, rounds: 5.92 },
        ] },
        { label: "Planner-Executor", rows: [
          { name: "Zero-shot dual", mean: 1.29, median: 0.61, parts: [0.25, 0.32, null, null, 0.72], calls: 6.9, rounds: 4.93 },
          { name: "Tuned dual", mean: 1.75, median: 0.62, parts: [0.31, 0.33, null, null, 1.10], calls: 7.2, rounds: 5.21 },
        ] },
        { label: "Planner-Executor with review", rows: [
          { name: "Zero-shot dual + review", mean: 2.16, median: 1.32, parts: [0.25, 0.33, 0.77, 0.05, 0.75], calls: 11.3, rounds: 5.09 },
          { name: "GeoTENET", mean: 2.55, median: 1.36, parts: [0.31, 0.34, 0.71, 0.04, 1.13], calls: 11.4, rounds: 5.30, ours: true },
        ] },
      ],
    },
  },

  /* Perception-tool tables (Tables 8, 9 and S9) ----------------------------------------------------------- */
  perception: [
    {
      title: "Structured change evidence", source: "Table 8", page: 8,
      caption: "651 count, 318 box and 31 centroid queries. Overall averages per-question scores: exact count, box F1 at IoU 0.5, or centroid F1 within 8 px; unparsed answers score zero. ±1: count within one building; MAE over parsed count answers. Scene + Qwen reads the image pair; Table + Qwen reads our building table. Percentages except MAE.",
      head: ["Evidence / reader", "Overall ↑", "Count exact ↑", "Count ±1 ↑", "Count MAE ↓", "Box F1 ↑"],
      rows: [
        ["TEOChat", "27.69", "38.25", "52.07", "40.13", "5.00"],
        ["Scene + Qwen", "43.55", "41.17", "49.31", "14.59", "48.18"],
        ["Table + Qwen", "54.86", "47.00", "62.21", "6.11", "70.13"],
      ],
      ours: 2,
    },
    {
      title: "Region attributes: prompt and views", source: "Table 9", page: 8,
      caption: "Color (n = 145), heading (143) and damage (200; post-event imagery, xBD labels). Exact: the answer names the labeled color, one of eight compass headings, or the xBD damage class; ±45°: same or neighboring heading; ±1: within one damage class. Original: the OpenEarthAgent prompt on the box crop; deployed: our prompt. Multi-view: whole image, surroundings and close-up.",
      head: ["Views / prompt", "Color exact", "Heading exact", "Heading ±45°", "Damage exact", "Damage ±1"],
      rows: [
        ["Crop / original", "86.21", "56.64", "69.23", "32.50", "64.50"],
        ["Crop / deployed", "90.34", "72.73", "81.12", "17.50", "36.50"],
        ["Multi-view / deployed", "92.41", "81.82", "89.51", "36.50", "70.00"],
      ],
      ours: 2,
    },
    {
      title: "OCR tool", source: "Table S9", page: 18,
      caption: "Spot./Loc.: text-spotting/localization F1; Num.: exact-match accuracy for text containing digits; Empty: text-free images with any predicted box; CER: character error rate. Aerial set: 100 images; scene-text set: 80 images.",
      head: ["Tool", "Aerial Spot. ↑", "Aerial Loc. ↑", "Aerial Num. ↑", "Aerial Empty ↓", "Scene Spot. ↑", "Scene Loc. ↑", "Scene CER ↓"],
      rows: [
        ["EasyOCR", "2.08", "40.62", "2.53", "10.00", "12.97", "67.59", "59.34"],
        ["HunyuanOCR-1.5", "33.33", "50.39", "22.78", "0.00", "43.22", "66.67", "38.80"],
      ],
      ours: 1,
    },
  ],

  /* Examples: two of the paper's qualitative figures, one per benchmark that has one (Figure S8, p. 19; Figure S12,
     p. 23). Every string is copied from the figure. Benchmark attribution: Appendix J (p. 18) compares GeoTENET with
     "the strongest API model"; GPT-5.5 is that model on OpenEarthAgent (Table 1, Ans) and Claude Opus 4.8 on DORA v1.1
     (Table 2); Figure S8 uses OpenEarthAgent tools (TextToBbox/OCR, Figure S16), Figure S12 compares with Claude Opus 4.8
     and scores an answer field with a numerical tolerance, as DORA's evaluator does (Appendix E). No qualitative figure
     shows an Earth-Bench question (Earth-Bench answers are option letters, and the paper ran no API model on it).
     Markup in strings: [[...]] is highlighted red in the figure (the step or result that is wrong), {{...}} green. */
  examples: [
    {
      bench: "OpenEarthAgent", fig: "S8", page: 19, title: "Runway-to-airplane distance",
      question: "Detect the runway marking and the main airplane, and calculate the distance (in meters, GSD = 0.3 m/px) between their centers.",
      reference: "≈153 m", input: "one image, 979 × 751 px, GSD 0.3 m/px",
      img: "assets/examples/figS8_input.jpg", w: 756, h: 532, full: "assets/examples/figS8_full.jpg", imgCap: "",
      keys: [["A", "Runway marking: the painted runway number “27”."], ["B", "Main airplane, on the runway."], ["C", "Grass strip beside the runway, returned by a detector for “runway marking”."]],
      baselines: [
        { who: "Qwen3.8-27B", role: "zero-shot single", answer: "63.09 m" },
        { who: "GPT-5.5", role: "API model, single", answer: "63.09 m" },
      ],
      ours: { answer: "153.22 m", ok: true },
      trajectory: [
        { kind: "planner", note: "draft, before any tool runs",
          steps: [["1", "[[Detect “runway marking”.]]"], ["2", "Detect the airplane."], ["3", "Center of each box."], ["4", "Distance × 0.3 m/px."]] },
        { kind: "check", check: "Plan check", verdict: "Edit",
          text: ["Step 1 detects painted text (the runway number).", "Painted text is read with OCR."],
          edit: "Edit: step 1 → OCR; step 3 takes the box of “27”.",
          thumb: { src: "assets/examples/figS8_plancheck.jpg", w: 435, h: 183,
                   alt: "Left, marked wrong: the detector box for “runway marking”, on the grass strip. Right, marked right: the OCR box on the painted “27”." } },
        { kind: "executor", note: "revised plan",
          steps: [
            { n: "1", call: "OCR", out: "{{“27”}} at (652, 225, 684, 252)" },
            { n: "2", call: "Detect “airplane”", out: "box on B, confidence 0.97" },
            { n: "3", call: "Box centers", out: "(668.0, 238.5), (185.5, 406.0)" },
            { n: "4", call: "Distance", out: "510.7 px × 0.3 = {{153.22 m}}" },
          ] },
        { kind: "check", check: "Tool-result check", verdict: "Passed", text: ["every call returned a result."] },
        { kind: "check", check: "Answer check", verdict: "Passed", text: ["153.22 m answers the question; kept."] },
        { kind: "final", answer: "153.22 m", ok: true, ref: "reference: ≈153 m", status: ["Plan repaired", "Tool results checked", "Answer checked"] },
      ],
      caption: "Both baselines take the detector’s box for “runway marking”, a grass strip (C), and report 63.09 m. The plan check of GeoTENET replaces the detector step with OCR, which reads the painted “27” (A); the distance to the airplane is 153.22 m (reference: about 153 m).",
    },
    {
      bench: "DORA v1.1", fig: "S12", page: 23, title: "Total landslide area of two regions",
      question: "Compute the total landslide area sum of Kodagu_all and Nepal_all, and return the summed area in m2.",
      reference: "6,562,000 m²", input: "six images (Sentinel-2, DEM, slope per region), 3,439 × 2,520 px and 1,457 × 1,472 px, GSD 10 m/px",
      tolerance: "An area counts as correct within 1 m² + 20% of the reference.",
      img: "assets/examples/figS12_input.jpg", w: 960, h: 388, full: "assets/examples/figS12_full.jpg", imgCap: "true color (Sentinel-2 B4, B3, B2)",
      keys: [["", "The landslide model takes each region as one 14-band stack; its band normalization expects 1–12 Sentinel-2, 13 slope, 14 DEM."], ["", "One mask pixel is 10 m × 10 m = 100 m²."]],
      baselines: [
        { who: "Qwen3.8-27B", role: "zero-shot single", answer: "0.0 m²" },
        { who: "Claude Opus 4.8", role: "API model, single", answer: "0.0 m²" },
      ],
      ours: { answer: "5,659,900 m²", ok: true, note: "−14%, inside the 20% tolerance" },
      trajectory: [
        { kind: "planner", note: "draft, before any tool runs",
          steps: [["1–2", "Stack multispectral, [[DEM, slope]], per region."], ["3–4", "Segment landslides per region."], ["5–8", "Area at 10 m/px, add the two, answer."]] },
        { kind: "check", check: "Plan check", verdict: "Passed", text: ["the draft plan is kept unchanged."] },
        { kind: "executor", note: "draft plan",
          steps: [
            { n: "1–2", call: "Stack", out: "[[band 13 = DEM, band 14 = slope]]" },
            { n: "3–6", call: "Segment, area", out: "[[empty masks: 0.0 m²]]" },
            { n: "7–8", call: "Add, answer", post: "(draft)", out: "[[0.0 m²]]" },
          ] },
        { kind: "check", check: "Tool-result check", verdict: "Passed", text: ["every call returned a result."] },
        { kind: "check", check: "Answer check", note: "on the draft answer", verdict: "Re-run",
          text: ["“this run stacked the DEM before the slope”; the model expects “[multispectral, slope, DEM]”."],
          bands: { from: ["1–12", "13 DEM", "14 slope"], to: ["1–12", "13 slope", "14 DEM"] },
          edit: "Re-run: slope before DEM, then every later step.",
          rerun: [
            { n: "9–10", call: "Stack", out: "{{band 13 = slope, band 14 = DEM}}" },
            { n: "11–14", call: "Segment, area", out: "{{4,829,600 m²}}, {{830,300 m²}}" },
            { n: "15–16", call: "Add, answer", out: "{{5,659,900 m²}}" },
          ],
          after: "Revised answer kept over the draft (0.0 m²).",
          thumb: { src: "assets/examples/figS12_rerun.jpg", w: 752, h: 312,
                   alt: "Re-run landslide masks in red on the Kodagu and Nepal close-ups: 4,829,600 m² (48,296 px) and 830,300 m² (8,303 px)." } },
        { kind: "final", answer: "5,659,900 m²", ok: true, ref: "reference: 6,562,000 m² (−14%, inside the 20% tolerance)", status: ["Plan checked", "Tool results checked", "Answer repaired"] },
      ],
      caption: "Both baselines stack the DEM before the slope, the reverse of what the landslide model expects, so it marks no landslide and they answer 0 m². The answer check of GeoTENET finds the band order and re-runs: 5,659,900 m², within 20% of the reference (6,562,000 m²).",
    },
  ],
};
