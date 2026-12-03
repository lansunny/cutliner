<p align="center"><a href="README.md">简体中文</a> · <strong>English</strong></p>

<p align="center">
  <img src="docs/assets/cover.svg" alt="Cutliner: long-video search and agent editing" width="100%">
</p>

<p align="center">
  <strong>Find the right shot in hours of footage and turn it into a cut.</strong><br>
  Search by scene, dialogue, or sound. Let the agent assemble the edit, or take over on the multitrack timeline.
</p>

<p align="center">
  <a href="#workspace-and-people-index">What's new</a> · <a href="#munich-demo">Demo</a> · <a href="#highlights">Highlights</a> · <a href="#architecture-and-source">Architecture &amp; source</a> · <a href="#quick-start">Quick start</a>
</p>

## Workspace and people index

<img src="docs/assets/workspace-home.webp" alt="The updated Cutliner camera homepage with create, import, and resume actions" width="100%">

<img src="docs/assets/workspace-people.webp" alt="The Cutliner editing workspace with people, preview, and a multitrack timeline" width="100%">

| Feature | How it works |
| :--- | :--- |
| **Find clips by person** | Open **People**, analyze the whole video, and select a face to find its appearances. People have anonymous IDs within each video, and the same moment can belong to more than one person. Clips under three seconds are hidden in the person view but still count toward screen time. |
| **Keep editing context** | Resume through project sessions and revisit reusable evidence and decisions in the clip archive and project wiki. |
| **Edit with the agent** | Agent tools and manual edits work on the same versioned timeline. Conflicting edits are not silently overwritten, and export still requires confirmation. |
| **Local UI and indexing** | Home and workspace share a bundled Chinese font and consistent controls. People indexing supports CPU and optional GPU modes. |

### Munich face detection and tracking

<img src="docs/assets/munich-people-tracking.gif" alt="Full Munich demo showing detected face boxes, anonymous IDs, and shot cuts" width="100%">

The full 26-second demo is shown inline as a GIF. Boxes come from the existing detection and tracking run; IDs are local to the video, not names. [People indexing](docs/person-index.md) · [GPU setup](docs/person-index-gpu.md)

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

### Long-video retrieval

<a href="docs/assets/retrieval-flow.en.svg"><img src="docs/assets/retrieval-flow.en.svg" alt="Long-video search: sparse FFmpeg sampling, cached CLIP features, QD-DETR candidates, and local boundary refinement" width="100%"></a>

| Search for | How it works | Result |
| :--- | :--- | :--- |
| 🖼️ **Visual** · people, objects, actions | CLIP features and QD-DETR; local refinement when the boundary model is deployed | Previewable candidate intervals |
| 🔊 **Audiovisual** · a dog you can see and hear | Fuse audio and visual features to locate supported events | Timestamped audiovisual evidence |
| 💬 **Dialogue** · a half-remembered line | Use sidecar or embedded subtitles first, then faster-whisper if needed; fuzzy-match a reusable text index | Matching lines with source timestamps |

### Agent and human collaboration

<a href="docs/assets/editing-flow.en.svg"><img src="docs/assets/editing-flow.en.svg" alt="MAF tool actions and manual edits commit to one versioned timeline; AG-UI streams updates and user approval gates FFmpeg rendering" width="100%"></a>

**A batch of edits commits as a unit or is rejected.** Automated assembly searches, selects, and checks one shot at a time against the latest project state. The agent can check export readiness; rendering starts after the user confirms the current revision.

### People indexing, project memory, and tool controls

<img src="docs/assets/new-systems.en.svg" alt="Three new Cutliner data flows: people indexing, project memory, and tool controls" width="100%">

| Module | Data flow and behavior | Source |
| :--- | :--- | :--- |
| **Whole-video people index** | Segment shots and sample frames. YuNet finds faces; SFace provides matching features. Tracks are built within shots and grouped across shots. Screen time uses the union of visible ranges; co-appearances can belong to multiple people. Sub-three-second ranges are hidden only in the details list. CPU is the default; CUDA is an optional separate entry point. | [Index and clustering](mini_agent/video/person_index.py) · [GPU path](mini_agent/video/person_index_gpu.py) · [People panel](frontend/src/PeoplePanel.tsx) |
| **Project sessions, clip archive, and wiki** | Project-scoped turns and tasks let editing resume with context. Committed edits and clip evidence are searchable by action or revision. The project wiki summarizes the history without replacing the source events. | [Sessions](studio_sessions.py) · [Clip archive](studio_clip_archive.py) · [Wiki](studio_wiki.py) |
| **Tool gateway and recovery** | The gateway binds requests to the active project, source, and candidates; writes check the expected revision. AG-UI sends events to the editor. Jobs support cancellation and restart recovery, a circuit breaker handles dependency failures, and export remains a confirmed action. | [Tool gateway](studio_tool_gateway.py) · [AG-UI events](studio_agui.py) · [Resilience](mini_agent/video/provider_resilience.py) |

### Source guide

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
