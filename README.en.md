<p align="center"><a href="README.md">简体中文</a> · <strong>English</strong></p>

<p align="center">
  <img src="docs/assets/cover.svg" alt="Cutliner: long-video search and agent editing" width="100%">
</p>

**Find shots in long videos, let the agent assemble the cut, and take over the timeline anytime.**

[Live demo](#live-demo) · [Features](#features) · [Architecture](#architecture) · [Quick start](#quick-start)

<img src="docs/assets/munich-editor.jpg" alt="Cutliner workbench editing Munich, with a source preview, storyboard, and multitrack timeline" width="100%">

## Live demo

**Munich · 2:43:50 of source footage**<br>
First whole-film search **4:42** · Follow-up search **20.5 sec** · One export from indexed footage **2:25**

| “Men sitting around a table eating” | “People eating at a long table in a garden” |
| :---: | :---: |
| ![Dinner search result](docs/assets/munich-table-search.jpg) | ![Garden table search result](docs/assets/munich-garden-search.jpg) |
| **00:28:00–00:28:35** | **01:21:15–01:22:30** |

**Find shots → Assemble the storyboard → Trim the in-point → Preview the cut**

<img src="docs/assets/munich-edit-sequence.gif" alt="Live workbench capture linking shots, reordering them, and dragging an in-point" width="100%">

| Two-shot cut | Dinner excerpt |
| :---: | :---: |
| ![Two-shot cut preview](docs/assets/munich-delivery.jpg) | ![Animated dinner excerpt](docs/assets/munich-dinner-excerpt.gif) |

### Face detection and tracking

<img src="docs/assets/munich-people-tracking.gif" alt="Face detection and tracking in Munich, showing multiple boxes, anonymous IDs, and shot changes" width="100%">

Find people by screen-time share across the video. Co-appearances are indexed for each person. Appearances shorter than three seconds are hidden in the details list but still count toward screen time.

## Features

| Feature | What you can do |
| :--- | :--- |
| **Projects** | Import footage, create a project, or resume a draft from Project Home. |
| **Long-video search** | Describe a scene, a half-remembered line, or a sound event and jump to the source. |
| **Browse by person** | Select a face in the People panel to find and preview its appearances. |
| **Agent assembly** | Plan shots, pick footage, and review selections in chat. Resume the same editing task across sessions. |
| **Manual editing and delivery** | Move clips across tracks, trim in and out points, preview the sequence, and confirm MP4 export. |

| Project home | People index |
| :---: | :---: |
| ![Camera artwork, recent projects, and the resume action](docs/assets/workspace-home.webp) | ![People panel, appearance ranges, and the multitrack timeline](docs/assets/workspace-people.webp) |

## Architecture

<a href="docs/assets/cutliner-media-flow.en.svg"><img src="docs/assets/cutliner-media-flow.en.svg" alt="Media pipeline: search routes produce timestamped candidates; the people index jumps to source; agent and manual edits share a versioned timeline, with FFmpeg rendering after confirmation" width="100%"></a>

### Text-based retrieval · Visual, dialogue, and audio

<img src="docs/assets/cutliner-text-retrieval.en.svg" alt="Text-based retrieval: CLIP encodes frames and query tokens, QD-DETR predicts spans, and a local model can refine boundaries; dialogue matches timestamped subtitles and the audiovisual model locates events" width="100%">

### Face lookup · People within a video

<img src="docs/assets/cutliner-face-retrieval.en.svg" alt="Face lookup: YuNet and SFace support within-shot tracking, cross-shot grouping, and an appearance index that links back to the footage" width="100%">

### Agent backend · Context, tools, and the execution graph

<img src="docs/assets/cutliner-agent-runtime.en.svg" alt="Agent backend: the prompt combines project chat, task state, archive evidence, and transient tool exchanges; MAF checks, proposes, validates, and routes tools, and AG-UI streams results back" width="100%">

| Module | Implementation and source |
| :--- | :--- |
| **Visual grounding** | CLIP ViT-B/32 encodes frames and text. QD-DETR produces scored spans, with optional local boundary refinement and reranking. <br>[Search router](mini_agent/video/neural_retriever.py) · [Model pipeline](experiments/neural_retrieval/retrieve_worker.py) · [Boundary refiner](mini_agent/video/boundary_refiner.py) |
| **Audiovisual and dialogue** | Fused features locate supported events; dialogue search fuzzy-matches subtitles, with optional faster-whisper transcription. <br>[Events](mini_agent/video/audio_visual_events.py) · [Dialogue index](mini_agent/video/dialogue.py) |
| **People index** | YuNet finds faces and SFace supplies matching features for within-shot tracking and cross-shot grouping. Local CPU by default, with an optional CUDA indexer. <br>[Indexer](mini_agent/video/person_index.py) · [Setup](docs/person-index.md) · [CUDA setup](docs/person-index-gpu.md) |
| **Agent and tools** | MAF presents tools by stage. The gateway checks the bound target, arguments, and project revision before committing a batch atomically. <br>[Tool graph](mini_agent/video/edit_tools.py) · [Write gateway](studio_tool_gateway.py) |
| **Project memory** | Chat turns, task state, and clip events are stored separately. The wiki summarizes and links back to primary records. Project storage supports SQLite and PostgreSQL. <br>[Sessions and context](studio_sessions.py) · [Tool window](studio_agent_state.py) · [Clip archive](studio_clip_archive.py) · [Wiki](studio_wiki.py) |
| **Collaboration and delivery** | AG-UI streams revisions and progress. Jobs are cancellable, old writes are not replayed on restart, and a circuit breaker handles chat model failures. <br>[Workbench](frontend/) · [Local server](studio_server.py) · [Event stream](studio_agui.py) · [Jobs](studio_jobs.py) · [Multitrack renderer](mini_agent/video/edit_timeline.py) |

## Quick start

Windows · Python 3.11 · Node.js 22

```powershell
git clone --recurse-submodules https://github.com/lansunny/cutliner.git
cd cutliner
python -m pip install -r requirements.txt -r requirements-agent.txt
.\scripts\start-studio.ps1 -Database sqlite
```

[Open the local workbench](http://127.0.0.1:7861) · [Agent configuration](.env.example) · [Visual models](experiments/video_grounding_local/prepare_models.py) · [Model dependencies](requirements-models.txt)
