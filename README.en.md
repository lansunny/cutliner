<p align="center"><a href="README.md">简体中文</a> · <strong>English</strong></p>

<p align="center">
  <img src="docs/assets/cover.svg" alt="Cutliner: long-video search and agent editing" width="100%">
</p>

<p align="center">
  <strong>Find the right shot in hours of footage and turn it into a cut.</strong><br>
  Search by scene, dialogue, or sound. Let the agent assemble the edit, or take over on the multitrack timeline.
</p>

<p align="center">
  <a href="#munich-demo">Demo</a> · <a href="#highlights">Highlights</a> · <a href="#architecture-and-source">Architecture &amp; source</a> · <a href="#quick-start">Quick start</a>
</p>

## Munich demo

<p align="center">
  <strong>2:43:50</strong> of footage　·　<strong>4:42</strong> first full-film search　·　<strong>20.5 sec</strong> follow-up search　·　<strong>2:25</strong> for one indexed MP4 delivery
</p>

<a href="docs/assets/munich-editor.jpg"><img src="docs/assets/munich-editor.jpg" alt="Munich in Cutliner with a preview, storyboard, and multitrack timeline" width="100%"></a>

| “Men sitting around a table eating” | “People eating at a long table in a garden” |
| :---: | :---: |
| [![Dinner search result](docs/assets/munich-table-search.jpg)](docs/assets/munich-table-search.jpg) | [![Garden table search result](docs/assets/munich-garden-search.jpg)](docs/assets/munich-garden-search.jpg) |
| **00:28:00–00:28:35** | **01:21:15–01:22:30** |

### From search results to a cut

**Link shots → Reorder → Trim the in-point → Preview the cut**

<img src="docs/assets/munich-edit-sequence.gif" alt="Reconnecting storyboard shots, changing their order, and trimming an in-point" width="100%">

| Finished cut | Dinner excerpt |
| :---: | :---: |
| [![Two-shot edit preview](docs/assets/munich-delivery.jpg)](docs/assets/munich-delivery.jpg) | [![Dinner excerpt GIF](docs/assets/munich-dinner-excerpt.gif)](docs/assets/munich-dinner-excerpt.gif) |

## Highlights

- **Search an entire film.** Describe a scene, a half-remembered line, or a sound to jump to the original footage.
- **Edit through chat.** Ask the agent to plan shots, find footage, refine cuts, and review the result, with live progress.
- **Take over anytime.** Move shots, reconnect the storyboard, edit across tracks, and trim in and out points. Preview the cut and confirm MP4 export.

## Architecture and source

<img src="docs/assets/architecture.svg" alt="Cutliner: local retrieval, Agent execution graph, project revisions, and rendering" width="100%">

### Long-video performance: sparse encoding, dense local refinement

FFmpeg samples the source and preserves its aspect ratio. On compatible CUDA decode paths, it samples on-device and transfers only the retained frames to the CPU for preprocessing before batched CLIP encoding. New queries reuse the full-film features. QD-DETR proposes intervals across temporal windows. For long films, the backend can combine different window lengths and remove near-duplicates to make room for distinct candidates. With Cutliner's trained boundary model deployed, only candidate neighborhoods are sampled more densely, using source timestamps to refine the cuts.

### Multimodal retrieval: choose the evidence the query needs

Visual queries use text-conditioned temporal grounding. Audiovisual search combines audio and image features to return timestamped evidence for supported events. Dialogue search uses sidecar or embedded subtitles first, with faster-whisper as a transcription fallback. The reusable dialogue index matches partially remembered lines using words and character fragments, then maps results back to subtitle timestamps.

### Agent orchestration: the model proposes, the graph routes

Microsoft Agent Framework (MAF) separates project checks, model proposals, typed argument validation, and execution into nodes connected by conditional edges. The backend checks shot references, source ranges, and revisions before running edit tools. A write batch commits as a unit, and automated assembly checks the latest project state between shots.

### Collaboration: revisioned timelines and live delivery

Manual and agent edits share one project. SQLite / PostgreSQL stores changes and events in the same transaction and rejects stale writes. AG‑UI streams committed events and state snapshots over SSE, resuming from an event cursor after a disconnect. The agent can check export readiness, but FFmpeg only renders the multitrack MP4 after the user confirms the current revision. A final revision and source check keeps obsolete renders out of delivery.

| Module | Source |
| :--- | :--- |
| Workbench | [React frontend](frontend/) · [Local service](studio_server.py) |
| Long-video search | [Visual and audiovisual routing](mini_agent/video/neural_retriever.py) · [Dialogue](mini_agent/video/dialogue.py) · [Boundary refinement](mini_agent/video/boundary_refiner.py) |
| Agent editing | [MAF tool graph](mini_agent/video/edit_tools.py) · [Storyboard and assembly](mini_agent/video/collab_edit.py) |
| Collaboration | [Project revisions](studio_projects.py) · [AG‑UI stream](studio_agui.py) · [Multitrack rendering](mini_agent/video/edit_timeline.py) |

## Quick start

<details>
<summary>Start the workbench on Windows</summary>

Requires Python 3.11 and Node.js 22.

```powershell
git clone --recurse-submodules https://github.com/lansunny/cutliner.git
cd cutliner
python -m pip install -r requirements.txt -r requirements-agent.txt
.\scripts\start-studio.ps1 -Database sqlite
```

Open the [local workbench](http://127.0.0.1:7861). For agent setup, see [`.env.example`](.env.example). For visual search, see the [model setup script](experiments/video_grounding_local/prepare_models.py) and [model requirements](requirements-models.txt).

</details>
