<p align="center"><strong>简体中文</strong> · <a href="README.en.md">English</a></p>

<p align="center">
  <img src="docs/assets/cover.svg" alt="Cutliner：长视频检索与 Agent 剪辑" width="100%">
</p>

**从长视频里找镜头，让 Agent 编排，随时接手时间线。**

[实机演示](#实机演示) · [功能一览](#功能一览) · [系统架构](#系统架构) · [快速开始](#快速开始)

<img src="docs/assets/munich-editor.jpg" alt="Cutliner 实机工作台：《慕尼黑》的原片预览、分镜和多轨时间线" width="100%">

## 实机演示

**《慕尼黑》 · 原片 2:43:50**

| 「一群男人围坐在桌边吃饭」 | 「一群人在花园里围着长桌吃饭」 |
| :---: | :---: |
| ![围桌晚餐候选](docs/assets/munich-table-search.jpg) | ![花园长桌候选](docs/assets/munich-garden-search.jpg) |
| **00:28:00–00:28:35** | **01:21:15–01:22:30** |

**找片 → 分镜编排 → 拖动切点 → 预览成片**

<img src="docs/assets/munich-edit-sequence.gif" alt="分镜连线、调整顺序和拖动入点的实机动图" width="100%">

| 两镜头成片 | 围桌晚餐片段 |
| :---: | :---: |
| ![两镜头成片预览](docs/assets/munich-delivery.jpg) | ![围桌晚餐成片动图](docs/assets/munich-dinner-excerpt.gif) |

### 人物检测与跟踪

<img src="docs/assets/munich-people-tracking.gif" alt="《慕尼黑》人物检测与跟踪：同框多人检测框、人物编号和镜头切换" width="100%">

按全片露脸占比找人物，同框的不同人物分别计时；少于 3 秒的单条露脸不在详情里显示，但仍参与统计。

## 功能一览

| 功能 | 在工作台里做什么 |
| :--- | :--- |
| **工程管理** | 从项目首页导入原片、新建项目或续编草稿。 |
| **长视频检索** | 用画面描述、模糊台词或声音事件找镜头，回到原片预览。 |
| **按人物浏览** | 打开人物栏，点头像看露脸片段，直接跳到原片位置。 |
| **Agent 编排** | 用对话安排分镜、选片与复核；跨会话继续已有剪辑任务。 |
| **手动精调与交付** | 拖动多轨片段、调整入出点、预览整条序列，确认后导出 MP4。 |

| 项目首页 | 人物索引 |
| :---: | :---: |
| ![项目首页的摄影机、最近项目和继续编辑入口](docs/assets/workspace-home.webp) | ![人物面板、露脸区间列表和多轨时间线](docs/assets/workspace-people.webp) |

## 系统架构

<a href="docs/assets/cutliner-media-flow.zh.svg"><img src="docs/assets/cutliner-media-flow.zh.svg" alt="媒体流水线：画面、声画和对白生成带时间的候选；人物索引独立定位原片；Agent 与人工共用版本时间线，确认后由 FFmpeg 渲染" width="100%"></a>

### 文字检索 · 画面、对白与声画

<img src="docs/assets/cutliner-text-retrieval.zh.svg" alt="文字检索架构：SlowFast 编码运动，CLIP 编码画面与查询，FlashVTG 定位原片区间；对白与声画事件分别走字幕索引和事件网络" width="100%">

### 人脸检索 · 片内人物索引

<img src="docs/assets/cutliner-face-retrieval.zh.svg" alt="人物检索架构：YuNet 检测与 SFace 特征驱动镜头内跟踪、跨镜归组和露脸区间统计，人物面板从索引定位原片" width="100%">

### Agent 后端 · 上下文、工具与图流程

<img src="docs/assets/cutliner-agent-runtime.zh.svg" alt="Agent 后端架构：项目会话、任务状态、片段档案和临时工具回执组装上下文；MAF 检查、提议、校验与分流，提交结果经 AG-UI 回到工作台" width="100%">

| 模块 | 实现与源码 |
| :--- | :--- |
| **视觉定位** | **FlashVTG**（QVHighlights）结合 SlowFast R-50 的运动特征与 CLIP ViT-B/32 的画面和文本特征，在重叠时间窗内定位片段。两路视频特征可复用，候选可进一步精修和重排。<br>[检索路由](mini_agent/video/neural_retriever.py) · [FlashVTG 推理](experiments/neural_retrieval/flashvtg_runtime.py) · [候选排序](experiments/neural_retrieval/retrieve_worker.py) · [边界精修](mini_agent/video/boundary_refiner.py) |
| **声画与对白** | 声画特征定位受支持的事件；对白优先用字幕，可用 faster-whisper 补转录，再做文本模糊匹配。<br>[声画事件](mini_agent/video/audio_visual_events.py) · [对白索引](mini_agent/video/dialogue.py) |
| **人物索引** | YuNet 检测、SFace 特征、镜头内跟踪和跨镜头归组；默认本地 CPU，可选 CUDA 索引。<br>[索引源码](mini_agent/video/person_index.py) · [使用配置](docs/person-index.md) · [CUDA 配置](docs/person-index-gpu.md) |
| **Agent 与工具** | MAF 按阶段提供工具；网关核对绑定对象、入参及项目版本，批量编辑原子提交。<br>[工具执行图](mini_agent/video/edit_tools.py) · [写入网关](studio_tool_gateway.py) |
| **项目记忆** | 会话原文、任务状态和片段事件独立保存；Wiki 提供摘要与原文索引。项目数据可用 SQLite 或 PostgreSQL。<br>[会话与上下文](studio_sessions.py) · [临时工具窗口](studio_agent_state.py) · [片段档案](studio_clip_archive.py) · [Wiki](studio_wiki.py) |
| **协同与交付** | AG-UI 推送版本和进度；任务可取消，重启不重放旧写入；对话模型故障有熔断保护。<br>[工作台](frontend/) · [本地服务](studio_server.py) · [事件流](studio_agui.py) · [任务](studio_jobs.py) · [多轨渲染](mini_agent/video/edit_timeline.py) |

## 快速开始

Windows · Python 3.11 · Node.js 22

```powershell
git clone --recurse-submodules https://github.com/lansunny/cutliner.git
cd cutliner
python -m pip install -r requirements.txt -r requirements-agent.txt
.\scripts\start-studio.ps1 -Database sqlite
```

[打开本地工作台](http://127.0.0.1:7861) · [Agent 配置](.env.example) · [安装 FlashVTG](docs/flashvtg.md) · [模型依赖](requirements-models.txt)
