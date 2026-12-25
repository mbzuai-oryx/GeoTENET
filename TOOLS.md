# Tools, models and licences

## OpenEarthAgent tools

| Tool | What it does | Model or service |
|---|---|---|
| Calculator | evaluates one Python math expression | - |
| Solver | runs Python / SymPy code that defines `solution()` | - |
| Plot | runs Python code that returns a matplotlib figure | - |
| GoogleSearch | web search | serper.dev (`keys.serper_api_key`) |
| OCR | text and its boxes | HunyuanOCR |
| TextToBbox | boxes for a text description | a detector router: the router LoRA on Qwen3.8-27B picks one of six detectors' answers (Grounding DINO, LAE-DINO, Rex-Omni, SAM 3, ITC-OVAD, RSCoVLM-7B) |
| ObjectDetection | boxes, labels and scores | LAE-DINO |
| CountGivenObject | counts objects in the image or a box | Qwen3.8-27B |
| SegmentObjectPixels | per-object or total pixel counts | SAM 2.1 with the detector router's boxes |
| ImageDescription | describes the image | Qwen3.8-27B |
| RegionAttributeDescription | an attribute of the image or of one region | Qwen3.8-27B |
| ChangeDetection | compares a pre- and a post-event image | Qwen3.8-27B reading the building table of the image pair |
| DrawBox, AddText | draws a box or text on the image | - |
| GetAreaBoundary | an area boundary from a place name or a box | OpenStreetMap (Nominatim), map-tool cache |
| AddPoisLayer | named OpenStreetMap features inside the boundary | Overpass, map-tool cache |
| ComputeDistance | distances and travel times between two layers | OpenStreetMap street network, map-tool cache |
| DisplayOnMap | renders layers on a basemap | CartoDB basemap tiles |
| AddIndexLayer, ComputeIndexChange, ShowIndexLayer | NDVI / NDBI / NBR rasters, their change, a preview | Google Earth Engine (`keys.gee_key_file`) |
| GetBboxFromGeotiff, DisplayOnGeotiff | a GeoTIFF's bounding box; layers over a GeoTIFF | - |
| Terminate | the final answer | - |

Map calls are answered from the benchmark's map-tool cache when they match a cached call; other calls query
OpenStreetMap live (a frozen local server gives stable answers: `scripts/overpass/README.md`). The building tables of
the OpenEarthAgent test image pairs ship in `benchmarks/openearthagent/data/building_tables.json`; with `tools.change_detection: live`
they are built for the image pairs of each run (1024 x 1024 tiles) by xView2 1st and 2nd place, dinov3-hot and SAM 3
(`geotenet/tools/cd_tables/`).

## DORA and Earth-Bench tools

These benchmarks bring their own tools, served behind one endpoint per run: DORA's 108 tools (its six tool servers and
perception models) and Earth-Agent's 104 tools (its five tool servers and the perception services SAM 2.1, RemoteSAM,
InstructSAM, RemoteCLIP, SM3Det, ChangeOS and MSCN). Strip R-CNN is not served (its weights are not public), so that one
Earth-Bench tool fails; without `keys.openai_api_key`, InstructSAM answers only the inputs cached by Earth-Agent.

The tools themselves are unchanged. The Earth-Bench endpoint (`benchmarks/earth_bench/bridge/earth_bridge.py`) adds
three factual notes to a tool's reply: the number of bands of each multi-band GeoTIFF among the call's arguments and
reply (the tool descriptions say whether a tool reads band 1 or pools all bands); the per-band means of a multi-band
raster written earlier in the run by a tool whose description documents several output bands; and a note when one
GeoTIFF is passed to two parameters of different kinds. When a list is given for a single-file argument, it runs the
tool once per item, and an input path that exists only under the run's output folder is pointed there (the tools write
outputs relative to that folder).

## Models

`geotenet setup` downloads them (pinned revisions); they are not redistributed here.

| Model | Source | Licence |
|---|---|---|
| Qwen3.8-27B (base model, reviewer, the tools' vision-language model) | `Qwen/Qwen3.8-27B` | Apache-2.0 |
| GeoTENET planner and executor (LoRA r32), detector router (LoRA r16) | [`mx297/GeoTENET-e2-adapters`](https://huggingface.co/mx297/GeoTENET-e2-adapters) | see the model card |
| Grounding DINO Swin-T OGC | `ShilongLiu/GroundingDINO` | Apache-2.0 |
| bert-base-uncased (text encoder of the detectors) | `google-bert/bert-base-uncased` | Apache-2.0 |
| LAE-DINO Swin-T (LAE-1M) | `jaychempan/LAE-DINO` | MIT |
| Rex-Omni | `IDEA-Research/Rex-Omni` | IDEA License 1.0, **non-commercial research only** (base Qwen2.5-VL-3B: Qwen Research licence) |
| SAM 3 | `facebook/sam3` (gated) | **SAM License** (redistribution with the licence; no military, warfare, nuclear, espionage or weapons uses; attribution) |
| ITC-OVAD (LAE-1M) | `Guoting/ITC-OVAD` | Apache-2.0 (code; the weights' card states no licence) |
| RSCoVLM-7B | `Qingyun/RSCoVLM-7B-2512` | MIT (base Qwen2.5-VL-7B: Apache-2.0) |
| SAM 2.1 hiera-large | `facebook/sam2.1-hiera-large` | Apache-2.0 |
| HunyuanOCR | `tencent/HunyuanOCR` | Tencent Hunyuan Community License (not licensed in the EU, UK or South Korea; outputs may not be used to improve other models) |
| xView2 1st place, 4 localisation and 12 damage U-Nets (only `tools.change_detection: live`) | [DIUx-xView/xView2_first_place](https://github.com/DIUx-xView/xView2_first_place) release `final` (V. Durnov) | MIT, Copyright (c) 2020 vdurnov; trained on xBD |
| xView2 2nd place, 6 localisation U-Nets (only `live`) | [selimsef/xview2_solution](https://github.com/selimsef/xview2_solution) release `0.0.1` (S. Seferbekov) | Apache-2.0; trained on xBD |
| dinov3-hot buildings, DINOv3-L border model (only `live`) | [`kshitijrajsharma/dinov3-hot-buildings`](https://huggingface.co/kshitijrajsharma/dinov3-hot-buildings) (HOT / fAIr, K. R. Sharma) | **DINOv3 License** (its `LICENSE.md` is downloaded next to it; publications must acknowledge DINOv3; no military, warfare, nuclear, espionage or weapons uses; trade controls). Built with DINOv3 (Meta) |
| ResNet-34 and DenseNet-161 ImageNet encoders, loaded by the xView2 models before their checkpoints (only `live`) | torchvision (download.pytorch.org) | BSD-3-Clause |

## Third-party code

`geotenet setup` fetches it into `third_party/` at pinned upstream commits (`setup/third_party/fetch.sh`) and checks every
file against `setup/third_party/fetched.sha256`.

| Package | Upstream | Commit | Licence |
|---|---|---|---|
| `groundingdino/` | [IDEA-Research/GroundingDINO](https://github.com/IDEA-Research/GroundingDINO) | `856dde20` | Apache-2.0 |
| `sam2/` | [facebookresearch/sam2](https://github.com/facebookresearch/sam2) | `2b90b9f5` | Apache-2.0; BSD-3-Clause for `csrc` |
| `mmdetection_lae/` | [jaychempan/LAE-DINO](https://github.com/jaychempan/LAE-DINO) (built on OpenMMLab MMDetection) | `44726020` | MIT (LAE-DINO), Apache-2.0 (MMDetection) |
| `sam3/` | [facebookresearch/sam3](https://github.com/facebookresearch/sam3) | `660a5e9e` | **SAM License** |
| `rex_omni/` | [IDEA-Research/Rex-Omni](https://github.com/IDEA-Research/Rex-Omni) | `6508981c` | **IDEA License 1.0 (non-commercial)** |
| `itc_native/` | [GT-Wei/ITC-OVAD](https://github.com/GT-Wei/ITC-OVAD) | `a9cf5285` | Apache-2.0 |
| `qwen_vl_utils/` | PyPI `qwen-vl-utils` | 0.0.14 | Apache-2.0 |
| `xview2_first_place/` (only `tools.change_detection: live`) | [DIUx-xView/xView2_first_place](https://github.com/DIUx-xView/xView2_first_place) | `8c70776c` | MIT |
| `xview2_second_place/` (only `live`) | [selimsef/xview2_solution](https://github.com/selimsef/xview2_solution) | `5d0caba9` | Apache-2.0 |

Grounding DINO, SAM 2 and LAE-DINO get small fixes (`setup/third_party/patches/`) that avoid crashes at inference; on inputs
where the original does not crash they give identical outputs:

- Grounding DINO (`models/GroundingDINO/transformer.py`): the inference top-k is capped at the number of encoder
  proposals; `version.py` is the file its `setup.py` generates. Its compiled op is built for your torch/CUDA by
  `geotenet setup`.
- SAM 2 (`build_sam.py`): a config given as a file path is loaded with `OmegaConf.load`.
- LAE-DINO (`configs/lae_dino/lae_dino_swin-t_pretrain_LAE-1M.py`, `mmdet/apis/det_inferencer.py`,
  `mmdet/models/detectors/lae_dino.py`): the text encoder is named by its Hugging Face id, the inferencer falls back to
  `cfg.test_pipeline`, and the inference top-k is capped as in Grounding DINO.

The xView2 code runs unmodified; `geotenet/tools/cd_tables/compat/sitecustomize.py` loads its 2020 checkpoints on torch 2.11
(weights-only loading) and skips the ImageNet backbone downloads from a host that no longer exists (the checkpoints
overwrite those weights).

Also in this repository: `geotenet/agent/osm_tags/` holds the iD tagging-schema presets (ISC, `osm_tags/LICENSE`).
The drawing and map tools use the system fonts Noto Sans CJK (SIL Open Font License 1.1) and DejaVu Sans.

## Data and services

- Map-tool cache: OpenStreetMap data, ODbL 1.0, (c) OpenStreetMap contributors.
- Building tables: derived from xBD / xView2 imagery (CC BY-NC-SA 4.0). The xView2 models of `tools.change_detection:
  live` were trained on xBD, so its non-commercial, share-alike terms may also apply to their outputs.
- Live tools call external services under their own terms: serper.dev (GoogleSearch), Google Earth Engine (index
  tools), Overpass and Nominatim (OpenStreetMap), CartoDB basemap tiles (DisplayOnMap).

## OpenEarthAgent

GeoTENET builds on the **OpenEarthAgent** framework and benchmark ([code](https://github.com/mbzuai-oryx/OpenEarthAgent),
[dataset](https://huggingface.co/datasets/MBZUAI/OpenEarthAgent)): the tool server (controller / worker protocol and
the original tool workers), the evaluator and the benchmark task come from it and were extended here (the
planner / executor / reviewer pipeline, new and revised tools, the detector router, the map-tool cache). Its evaluator
layout in turn follows OpenThinkIMG.
