<p align="center"><a href="README.md">简体中文</a> · <strong>English</strong></p>

<p align="center">
  <img src="docs/assets/cover.svg" alt="Cutliner: long-video search and collaborative editing" width="100%">
</p>

<p align="center">
  <strong>Find the shot you want in hours of footage, then cut it in the same workbench.</strong><br>
  Describe a scene, a half-remembered line, or a sound. Let the agent search and assemble, or take over at any point.
</p>

<p align="center">
  <em>Munich</em> · <strong>2:43:50</strong> of footage · <strong>4:42</strong> cold full-film search · <strong>2:25</strong> for one indexed MP4 delivery
</p>

<p align="center">
  <a href="#munich-demo">Live demo</a> · <a href="#how-long-does-a-feature-film-take">Timings</a> · <a href="#backend-architecture">Backend</a> · <a href="#quick-start">Quick start</a>
</p>

## Munich demo

**The source runs 2 hours, 43 minutes, 50 seconds.** For “a group of men sitting around a table eating,” one whole-film run ranked **00:28:00–00:28:35** first. A separate search for “people eating at a long table in a garden” ranked **01:21:15–01:22:30** first. Candidates point to the source timeline; there is no need to split the entire film into files first.

<p align="center">
  <a href="docs/assets/munich-editor.jpg"><img src="docs/assets/munich-editor.jpg" alt="Munich in Cutliner with a linked storyboard, multitrack sequence, source ruler and candidate pool" width="100%"></a>
</p>

| Dinner table · whole-film search | Garden table · whole-film search |
| :---: | :---: |
| [![Dinner search results](docs/assets/munich-table-search.jpg)](docs/assets/munich-table-search.jpg) | [![Garden table search results](docs/assets/munich-garden-search.jpg)](docs/assets/munich-garden-search.jpg) |
| 00:28:00–00:28:35 | 01:21:15–01:22:30 |

### Build a sequence from the results

Using saved searches in the actual workbench: move a storyboard card, reconnect it to change playback order, and drag the source ruler to trim the clip. Canvas position and sequence order are separate. Changing a cut invalidates its previous review.

<img src="docs/assets/munich-edit-sequence.gif" alt="Screen recording: move a storyboard card, reconnect the order and trim the source in-point" width="100%">

<details>
<summary>View the exported sequence and a short dinner excerpt</summary>

The two-shot sequence was edited, checked and confirmed by hand, then rendered locally. It demonstrates the workbench, not an unattended benchmark run.

<a href="docs/assets/munich-delivery.jpg"><img src="docs/assets/munich-delivery.jpg" alt="The exported two-shot Munich sequence playing in Cutliner" width="100%"></a>

<img src="docs/assets/munich-dinner-excerpt.gif" alt="A 3.5-second excerpt from the dinner candidate" width="512">

</details>

> The repository shows a few frames and workbench recordings; it does not redistribute the movie or complete edits.

## How long does a feature film take?

| Measured on Munich, RTX 3060 Laptop · 6 GB | Time | What was timed |
| :--- | :--- | :--- |
| Full-film candidates from a cold cache | **4 min 42 sec** | Whole-film feature extraction, search and local boundary refinement. Returned 12 candidates; the later review did not deliver a clip. |
| Another search with the index cached | **20.5 sec** | A different query against the same film, including full-film local search and boundary refinement. No cloud review or export. |
| Actual MP4 delivery with the index cached | **2 min 25 sec** | Single-clip task: “a man speaking into a microphone on a television screen.” Includes search, agent review, rendering and output checks. The export is about 10 seconds. |

These are **three separate runs**, not phases of one task, an average latency, or a general hit rate. The delivery case reached about **0.89 temporal IoU** against its pre-annotated interval. The [measurement record](docs/evaluation/munich-speed.json) also accounts for pilot cases that did not deliver or did not pass the reference interval check.

The speed comes from **indexing the source once**. Cutliner uses sparse, aspect-ratio-preserving frames for the global index. New queries reuse those features, and only candidate neighborhoods are sampled more densely. Overlapping candidates share a slot so distinct intervals can fill the shortlist.

## What Cutliner does

- **Search by the evidence you need.** Find a visual scene, an audible and visible event such as a barking dog, or a half-remembered line. Dialogue search uses timed subtitles first and can fall back to local transcription.
- **Edit from the conversation.** The agent can plan shots, search and select footage, refine and review clips, change shot or track order, and stream the workbench state as it goes.
- **Take over by hand.** Drag and reconnect shots, edit on a multitrack sequence, preview selected clips in succession, and trim against the source ruler. Human edits and agent edits use the same project.
- **Deliver the revision you approved.** Candidate provenance, review state, actions and versions are kept together. When evidence is insufficient, the workflow can stop. The workbench renders after you confirm the current revision.

## Backend architecture

<img src="docs/assets/architecture.svg" alt="Backend architecture: local retrieval, typed MAF graph, revision database, AG-UI stream, confirmation and FFmpeg" width="100%">

| Layer | Responsibility |
| :--- | :--- |
| **Workbench and local service** | React + TypeScript for the storyboard, previews, multitrack timeline and chat. Python serves media, checks consent and runs cancellable background jobs. [Frontend](frontend/) · [Server](studio_server.py) · [Jobs](studio_jobs.py) |
| **Local retrieval and evidence** | CLIP + QD-DETR for coarse visual grounding, a text-conditioned temporal model for boundary refinement, and audiovisual fusion for 28 supported audible–visible events. Dialogue uses timestamped subtitles or faster-whisper. [Routing](mini_agent/video/neural_retriever.py) · [Boundary refiner](mini_agent/video/boundary_refiner.py) · [Dialogue](mini_agent/video/dialogue.py) |
| **Agent execution graph** | Microsoft Agent Framework (MAF) separates revision checks, model proposals, argument validation, tool branches and stop conditions. Empty drafts cannot skip planning; unselected shots cannot be refined; a rejected write batch cannot partially commit. Assembly checks state between shots. [Tool graph](mini_agent/video/edit_tools.py) · [Assembly graph](mini_agent/video/collab_edit.py) |
| **Revisions, events and delivery** | SQLite / PostgreSQL commits edits, review state and events transactionally. AG‑UI streams the committed events over SSE. Stale proposals cannot overwrite human edits. Export readiness ends the agent run; a separate confirmation starts FFmpeg. [Project store](studio_projects.py) · [AG‑UI](studio_agui.py) · [Timeline renderer](mini_agent/video/edit_timeline.py) |

Source media, features and outputs stay local. Cloud-assisted intent parsing and review require consent and send only the text or candidate evidence needed, not the source film. Similarity is not proof: long actions, small objects and occlusion can cause misses, and the audiovisual classifier does not support arbitrary sound conditions.

### Component evaluation

| Comparison | Result |
| :--- | :--- |
| [AVE-derived tasks](docs/evaluation/heldout-results.json): visual only → audiovisual temporal fusion | Macro F1 **73.3% → 81.0%**; R@1 (tIoU ≥ 0.5) **66.8% → 76.8%** |
| [Charades-STA](docs/evaluation/boundary-results.json): coarse Top-1 → local refinement and Top-3 reranking | Mean tIoU **0.202 → 0.336**; boundary MAE **8.94 sec → 6.63 sec** |

These are component comparisons, not end-to-end delivery rates. See the [training configuration](docs/evaluation/training-config.json).

## Quick start

Windows · Python 3.11 · Node.js 22. This example uses SQLite without Docker:

```powershell
git clone --recurse-submodules https://github.com/lansunny/cutliner.git
cd cutliner
conda create -n cutliner python=3.11 -y
conda activate cutliner
python -m pip install -r requirements.txt -r requirements-agent.txt
.\scripts\start-studio.ps1 -Database sqlite
```

Open [http://127.0.0.1:7861](http://127.0.0.1:7861). Import large files by local path. For PostgreSQL, run `.\scripts\start-studio.ps1` with Docker Desktop running.

**Prepare the local visual models** (for GPU wheels, see [PyTorch CUDA setup](https://pytorch.org/get-started/locally/)):

```powershell
python -m venv experiments/video_grounding_local/.venv
experiments/video_grounding_local/.venv/Scripts/python.exe -m pip install -r requirements-models.txt
experiments/video_grounding_local/.venv/Scripts/python.exe experiments/video_grounding_local/prepare_models.py
```

- **Agent chat and review:** Copy [`.env.example`](.env.example) to `.env`, configure DeepSeek and Qwen, then start the server. Provider charges may apply.
- **Dialogue transcription:** Use existing text subtitles, or install `requirements-dialogue.txt` and prepare faster-whisper weights where no subtitles are available.
- **Custom models:** Follow the [boundary](experiments/boundary_refiner_local/approved_boundary_model.json) and [audiovisual](experiments/av_grounding_local/approved_event_model.json) deployment manifests. Training data and checkpoints are not bundled. Set `LOCAL_BOUNDARY_MODEL=off` to start with upstream visual grounding alone.
- **Checks:** The [GitHub Actions workflow](.github/workflows/studio-ci.yml) builds the workbench and checks persistence, forbidden MAF paths, and real MP4 outputs.

<sub>Models and data: [Lighthouse](https://github.com/line/lighthouse) · [QD-DETR](https://github.com/wjun0830/QD-DETR) · [CLIP](https://github.com/openai/CLIP) · [PANNs](https://github.com/qiuqiangkong/audioset_tagging_cnn) · [AVE](https://github.com/YapengTian/AVE-ECCV18) · [Charades-STA](https://github.com/jiyanggao/TALL). Interface: [Vanta](https://github.com/tengbao/vanta) · [Ashi Liquid Glass](https://github.com/the-Ashkanian/ashi-liquid-glass).</sub>
