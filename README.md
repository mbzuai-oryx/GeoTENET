<div align="center">

# GeoTENET: When Plans Meet Evidence in Geospatial Agentic Reasoning

**Mohamed Atef Abouelhadid**<sup>1</sup> · **Muhammad Akhtar Munir**<sup>1</sup> · **Fahad Shahbaz Khan**<sup>1,2</sup> · **Salman Khan**<sup>1,3</sup>

<sup>1</sup>Mohamed bin Zayed University of AI, United Arab Emirates · <sup>2</sup>Linköping University, Sweden · <sup>3</sup>Australian National University, Australia

<!-- PLACEHOLDER: paper badge. Replace the badge text "coming soon" with the arXiv id and the link (#) with the arXiv URL. -->
[![Project page](https://img.shields.io/badge/Project-Page-1a6599?style=flat-square)](https://mbzuai-oryx.github.io/GeoTENET/)
[![Paper](https://img.shields.io/badge/arXiv-coming%20soon-b31b1b?style=flat-square)](#)
[![Adapters](https://img.shields.io/badge/Adapters-Hugging%20Face-f2a900?style=flat-square)](https://huggingface.co/mx297/GeoTENET-e2-adapters)
[![Data](https://img.shields.io/badge/Data-Hugging%20Face-e07b00?style=flat-square)](https://huggingface.co/datasets/mx297/GeoTENET-data)
[![Cite](https://img.shields.io/badge/Cite-BibTeX-3a8f5c?style=flat-square)](#citation)
[![License: MIT](https://img.shields.io/badge/License-MIT-5b8bc7?style=flat-square)](LICENSE)

**Website: [mbzuai-oryx.github.io/GeoTENET](https://mbzuai-oryx.github.io/GeoTENET/)** · [Results explorer](https://mbzuai-oryx.github.io/GeoTENET/#results) · [Analysis](https://mbzuai-oryx.github.io/GeoTENET/#analysis) · [Examples](https://mbzuai-oryx.github.io/GeoTENET/#examples)

<img src="assets/figures/fig1_teaser.jpg" alt="Flood-response question: calculate the total length of road segments classified as flooded (reference 5.89 km). The Qwen3.8-27B single agent measures 11.05 km, including intact roads. In GeoTENET-27B, the reviewer's plan check replaces region perimeters with road centerlines and the answer check re-executes on flooded roads only, giving 5.98 km." width="100%">

<sub><b>Separating planning and execution enables grounded recovery.</b> The single agent falsely includes intact roads (11.05 km). GeoTENET reviews the plan to use road centerlines and the answer to exclude intact roads (5.98 km; reference: 5.89 km).</sub>

</div>

## TL;DR

Geospatial agents can execute valid tool calls yet answer the wrong question. **GeoTENET** is a plan-execute-review
framework that separates what should be computed from what was done: a **planner** specifies operations and their
dependencies, an **executor** grounds tool arguments in observations as they become available, and a frozen
**reviewer** compares the plan, selected tool results and final answer against the question and visual evidence,
directing re-execution for action-level errors or replanning for workflow-level failures.

| | |
|---|---|
| **82.22%** | answer accuracy on OpenEarthAgent: +5.11 points over GPT-5.5 and +6.08 over the zero-shot Qwen3.8-27B backbone |
| **70.06%** | macro-average on DORA v1.1: +5.37 over Claude Opus 4.8 and +6.50 over the backbone, without further adapter training |
| **71.26%** | on Earth-Bench (Auto-Planning): +5.27 over the best published baseline in the Earth-Bench comparison (GPT-5, 65.99%) |
| **+7.10** | points of answer accuracy from review, with the trained planner and executor and updated tools |
| **+10.85** | points from the perception-tool upgrades, with all three roles fixed |

The same planner and executor adapters, trained only on OpenEarthAgent trajectories, transfer to DORA and Earth-Bench
without further training.

**Project page:** <https://mbzuai-oryx.github.io/GeoTENET/>: results explorer, analysis charts and the paper's
qualitative examples.

## How it works

<p align="center">
  <img src="assets/figures/fig2_overview.png" alt="Overview of GeoTENET. (a) The fine-tuned planner proposes a plan before execution, the fine-tuned executor produces tool results and a draft answer, and the frozen reviewer, which also sees the input image, runs a plan check, a tool-result check and an answer check, choosing to accept, re-execute or re-plan after each. (b) Example: for a pool surface-area question, the plan computes bounding-box area, which includes background; the reviewer re-plans to segment pool pixels." width="100%">
</p>

- **Planner.** Before tool use, it writes a plan of steps, each with an instruction and the intended tool or the
  final-answer step. Instructions reference earlier outputs by step identifier instead of supplying unobserved values,
  and repeated operations use a single for-each step.
- **Executor.** At each round it identifies the active step, fills arguments from observed boxes, measurements or
  artifact references, and issues one tool call; once the required operations finish, it answers from the recorded
  evidence.
- **Reviewer.** The shared frozen Qwen3.8-27B backbone without either adapter, and the only role that directly receives
  the input images. A **plan check** before execution, a **tool-result check** when execution triggers review, and an
  **answer check** before the final response; each can accept, request re-execution, or request a re-plan (the plan
  check only accept or re-plan), within a fixed intervention budget. On OpenEarthAgent, the plan check also uses the
  plans (not the answers) of the 3 most similar training questions.
- **Training.** Separate rank-32 LoRA adapters for the planner and executor on the frozen backbone, trained on 14,538
  paired examples reconstructed from OpenEarthAgent trajectories. Planner targets replace execution-derived values with
  step references and express repeated per-object operations as for-each instructions; executor histories retain the
  observed values needed to resolve arguments.
- **Grounded evidence.** Upgraded perception tools: a query-conditioned detection router for `TextToBbox`, building-level
  damage records for `ChangeDetection`, context-preserving multi-view region descriptions for
  `RegionAttributeDescription`, and HunyuanOCR-1.5 in place of EasyOCR.

## Key results

| Benchmark | Metric | GeoTENET | Compared agents |
|---|---|---|---|
| OpenEarthAgent (1,169 questions) | Ans | **82.22** | GPT-5.5 77.11 · Claude-Opus-4.8 77.05 · Qwen3.8-27B 76.14 |
| DORA v1.1 (515 questions) | macro-average of T1–T5 | **70.06** | Claude Opus 4.8 64.69 · GPT-5.5 64.10 · Qwen3.8-27B 63.56 |
| Earth-Bench (Auto-Planning) | Acc | **71.26** | RSure-Agent (GPT-5.5) 70.2 · RSure-Agent (GPT-5) 68.1 · OpenEarth-Agent (GPT-5) 67.61 · GPT-5 65.99 |

GeoTENET is GeoTENET-27B; all values in %. On OpenEarthAgent and DORA v1.1 every agent uses the same tools. The
Earth-Bench baselines are published results; each geo-specialized agent uses its own tools.

Controlled ablations on a fixed sample of 400 OpenEarthAgent records (answer accuracy on its 351 text questions):

- **Role-specific training:** tuning both roles raises Ans from 72.29% to 75.95% without review, and erroneous tool
  calls fall by 88.4%.
- **Decomposition with review:** review adds 7.10 points to the tuned planner-executor but only 1.76 to the tuned
  single agent; without review, the planner-executor does not improve over the single agent.
- **Perception upgrades:** updated tools raise Ans by 7.67 points without review and by 10.85 points with review; the
  trained detection router reaches 61.1 utility, against 13.5 for GroundingDINO, the original detector.

## Getting started

The planner, executor and detector-router adapters are on Hugging Face
([mx297/GeoTENET-e2-adapters](https://huggingface.co/mx297/GeoTENET-e2-adapters)); `geotenet setup` downloads them
together with every other model. The tools and the licences of the models they use are listed in [TOOLS.md](TOOLS.md).

### 1. Requirements

- Linux with an NVIDIA driver for CUDA 13.0 (>= 580), a CUDA 12.x toolkit with `nvcc` (set `CUDA_HOME` if it is not in
  `/usr/local/cuda`) and conda ([Miniforge](https://github.com/conda-forge/miniforge) recommended).
- One GPU with about 141 GB (an H200-class GPU) per run; training needs one GPU of the same size.
- About 100 GB of disk for the environments and 150 GB for the weights; the benchmarks add 3 GB (OpenEarthAgent),
  18 GB (DORA) and 16 GB (Earth-Bench).
- System packages:

  ```bash
  sudo apt-get install -y build-essential git curl fonts-dejavu-core fonts-noto-cjk libgl1 libglib2.0-0t64 python3.12-venv
  ```

### 2. Install

```bash
git clone https://github.com/mbzuai-oryx/GeoTENET.git && cd GeoTENET
pip install -e . huggingface_hub                          # the `geotenet` and `hf` commands
cp configs/geotenet.example.yaml configs/geotenet.yaml
```

### 3. Configure

Edit `configs/geotenet.yaml`:

| Key | What |
|---|---|
| `paths.models`, `paths.data`, `paths.output` | where the weights, the benchmark data and the runs go (default `models/`, `data/`, `output/`) |
| `gpu` | the GPU to use (each run needs one whole GPU) |
| `keys.openai_api_key` | the GPT-5.5 judge of OpenEarthAgent (and Earth-Bench's InstructSAM tool) |
| `keys.serper_api_key` | the web-search tool ([serper.dev](https://serper.dev)) |
| `keys.gee_key_file` | the JSON key file of a Google Earth Engine service account (the spectral-index tools) |
| `models.adapters` | your own adapters (empty: the released ones) |
| `overpass.db_dir`, `overpass.exec_dir` | optional: a frozen local OpenStreetMap server ([scripts/overpass/README.md](scripts/overpass/README.md)) |
| `tools.change_detection` | `cache` (default: the building tables shipped for the OpenEarthAgent test pairs) or `live` (built for the image pairs of your run before it starts; slower) |

A key can also be given as the environment variable of the same name (for example `OPENAI_API_KEY`).

### 4. Set up

SAM 3 is gated on Hugging Face: request access on [its page](https://huggingface.co/facebook/sam3) and log in with
`hf auth login` first.

```bash
geotenet setup              # conda environments, third-party code and model weights, all at pinned versions
```

With `tools.change_detection: live`, `geotenet setup` also installs two environments and about 8 GB of weights.

### 5. Download the benchmarks

```bash
geotenet setup --only models --benchmark openearthagent
geotenet setup --only models --benchmark dora
geotenet setup --only models --benchmark earth_bench
```

- **DORA** is gated: accept the form at [huggingface.co/datasets/Kingdrone-Junjue/DORA](https://huggingface.co/datasets/Kingdrone-Junjue/DORA)
  and log in with `hf auth login` first.
- **Earth-Bench** needs two weights downloaded by hand into `<models>/earth_bench/weights/`: SM3Det (Kaggle model
  `greatbird/sm3det`, into `SM3Det_convnext_b/`) and MSCN (`AID_0_97.14.pth` from the Baidu Pan link in Earth-Agent's
  `online_infer` branch, code `1234`, into `mscn/`).

### 6. Check the tools

```bash
geotenet check-tools                          # starts the servers and tests the adapters and every tool
geotenet check-tools --benchmark dora         # or earth_bench
```

Each tool is reported as ok, FAILED, or skipped (its key is not set).

### 7. Evaluate

```bash
geotenet eval --benchmark openearthagent      # runs and scores -> output/openearthagent/results.json
geotenet eval --benchmark dora
geotenet eval --benchmark earth_bench
```

- A run resumes where it stopped: run the same command again. Answers are in `<out>/answers.jsonl`, scores in
  `<out>/results.json`, logs in each shard folder (`execution.log`, `run/logs/`).
- `--shards K --shard I` runs shard I of K (one GPU each, for example one Slurm job per shard:
  `scripts/slurm/eval.sbatch`); score once all are done with `geotenet score --benchmark NAME --out DIR --shards K`.
- `--limit N` runs N records per shard as a quick test (give it its own `--out`); `--gpu` and `--port-base` override
  the configuration (two runs on one machine need different port blocks); `--dry-run` prints what would run.

**Your own questions:** `geotenet eval --benchmark openearthagent --data my_questions.json [--images DIR]`, with
records like

```json
[{"idx": 0, "images": ["harbour.jpg"], "label": "7",
  "conversation": [{"from": "human", "value": "Input context:\n- input_modality: single_image\n- image_count: 1\n- image_type: standard_image\n\nQuestion: How many ships are docked in the harbour?"}]}]
```

- `images`: `[]`, one image, or two (pre-event, post-event), looked up in the folder of the records file (or `--images DIR`);
- the input context: `input_modality` is `none`, `single_image`, `image_pair` or `single_geotiff`; `image_count` 0, 1
  or 2; `image_type` `none`, `standard_image` or `geotiff`;
- `label` (optional): a reference answer, to have the answers judged.

### 8. Train

```bash
python3.12 -m venv .venv-train && .venv-train/bin/pip install -r train/requirements.txt      # training environment
hf download mx297/GeoTENET-data --include "training/*" --repo-type dataset --local-dir data   # training data
geotenet train --role planner --python .venv-train/bin/python
geotenet train --role executor --python .venv-train/bin/python
```

Each role is a LoRA fine-tune of Qwen3.8-27B on one GPU (recipe: `train/configs/<role>.yaml`; the 52 GB base model is
downloaded on first use), written to `output/train/<role>/lora_adapter`. To evaluate your adapters, put `planner/`,
`executor/` and the released `router/` in one folder and set `models.adapters`. The training records' images are in the
[OpenEarthAgent dataset](https://huggingface.co/datasets/MBZUAI/OpenEarthAgent) (training is text-only).

## Citation

<!-- PLACEHOLDER: arXiv identifier. Replace XXXX.XXXXX once the paper is on arXiv. -->
```bibtex
@article{abouelhadid2026geotenet,
  title   = {{GeoTENET}: When Plans Meet Evidence in Geospatial Agentic Reasoning},
  author  = {Abouelhadid, Mohamed Atef and Munir, Muhammad Akhtar and
             Khan, Fahad Shahbaz and Khan, Salman},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}
```

## License

The code in this repository is released under the [MIT License](LICENSE). GeoTENET builds on the OpenEarthAgent
framework; datasets, benchmarks, third-party code and models keep their own licences ([TOOLS.md](TOOLS.md)).

## Acknowledgements

We build on [OpenEarthAgent](https://github.com/mbzuai-oryx/OpenEarthAgent) and evaluate on
[DORA](https://github.com/Junjue-Wang/DORA) and [Earth-Agent / Earth-Bench](https://github.com/opendatalab/Earth-Agent).
We thank the authors of the tool models listed in [TOOLS.md](TOOLS.md).
