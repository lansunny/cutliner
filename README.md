<p align="center"><strong>简体中文</strong> · <a href="README.en.md">English</a></p>

<p align="center">
  <img src="docs/assets/cover.svg" alt="Cutliner：长视频检索与 Agent 剪辑" width="100%">
</p>

<p align="center">
  <strong>从几小时的长视频里找出想要的镜头，直接剪成片。</strong><br>
  用画面、对白或声音找片；让 Agent 编排，也可以随时接手多轨时间线。
</p>

<p align="center">
  <a href="#新版工作台与人物索引">新版功能</a> · <a href="#慕尼黑实机演示">实机演示</a> · <a href="#功能亮点">功能亮点</a> · <a href="#架构与源码">架构与源码</a> · <a href="#快速开始">快速开始</a>
</p>

## 新版工作台与人物索引

<img src="docs/assets/workspace-home.webp" alt="新版 Cutliner 相机首页，提供新建、导入和继续编辑" width="100%">

<img src="docs/assets/workspace-people.webp" alt="剪辑工作台，显示人物面板、预览与多轨时间线" width="100%">

| 能力 | 怎么用 |
| :--- | :--- |
| **按人物找片段** | 在素材面板打开「人物」，分析整部影片，再点头像定位露脸片段。人物用片内匿名编号，同框可归多个人。默认按全片露脸占比筛选；少于 3 秒的片段不出现在详情里，但仍计入全片占比。 |
| **保留剪辑上下文** | 用项目会话接着之前的剪辑任务，片段档案和项目 Wiki 保留可回查的素材与决策。 |
| **人机协同** | Agent 工具和手动编辑写入同一条版本化时间线；有版本冲突时不静默覆盖，导出仍需确认。 |
| **本地与窄屏** | 首页和剪辑工作台采用同一套本地中文字体与按钮层级；人物索引支持 CPU 与可选 GPU 模式。 |

### 《慕尼黑》人脸检测与跟踪

<img src="docs/assets/munich-people-tracking.gif" alt="《慕尼黑》完整人脸检测演示：真实检测框、人物编号和镜头切换" width="100%">

直接展示原 26 秒演示的完整转码。人脸框来自已有检测与跟踪结果；片内编号不是人物姓名。 [人物索引](docs/person-index.md) · [GPU 配置](docs/person-index-gpu.md)

## 《慕尼黑》实机演示

<p align="center">
  <strong>2:43:50</strong> 原片　·　<strong>4:42</strong> 首次全片检索　·　<strong>20.5 秒</strong> 同片再搜　·　<strong>2:25</strong> 已建索引的成片案例
</p>

<a href="docs/assets/munich-editor.jpg"><img src="docs/assets/munich-editor.jpg" alt="《慕尼黑》在 Cutliner 剪辑工作台中的预览、分镜和多轨时间线" width="100%"></a>

| 「一群男人围坐在桌边吃饭」 | 「一群人在花园里围着长桌吃饭」 |
| :---: | :---: |
| [![围桌晚餐候选](docs/assets/munich-table-search.jpg)](docs/assets/munich-table-search.jpg) | [![花园长桌候选](docs/assets/munich-garden-search.jpg)](docs/assets/munich-garden-search.jpg) |
| **00:28:00–00:28:35** | **01:21:15–01:22:30** |

### 从候选到成片

**分镜连线 → 调整顺序 → 拖动入点 → 预览成片**

<img src="docs/assets/munich-edit-sequence.gif" alt="分镜连线、顺序调整和拖动入点" width="100%">

| 剪辑成片 | 围桌晚餐片段 |
| :---: | :---: |
| [![两镜头成片预览](docs/assets/munich-delivery.jpg)](docs/assets/munich-delivery.jpg) | [![围桌晚餐动图](docs/assets/munich-dinner-excerpt.gif)](docs/assets/munich-dinner-excerpt.gif) |

## 功能亮点

- **全片找片**：描述一个画面、一句模糊的台词或一种声音，直接定位到原片。
- **对话剪辑**：让 Agent 拆分需求、规划分镜、选片、精调和复核，进度实时更新。
- **人工接管**：拖动镜头、重连分镜、调整多轨顺序和入出点，随时预览并确认导出 MP4。

## 架构与源码

### 长视频检索

<a href="docs/assets/retrieval-flow.zh.svg"><img src="docs/assets/retrieval-flow.zh.svg" alt="长视频检索：FFmpeg 稀疏抽帧 → CLIP 特征缓存 → QD-DETR 候选定位 → 局部边界精修" width="100%"></a>

| 查找什么 | 技术路线 | 返回什么 |
| :--- | :--- | :--- |
| 🖼️ **画面** · 人、物、动作 | CLIP 特征 + QD-DETR；部署边界模型后局部精修 | 可预览的候选起止时间 |
| 🔊 **声画事件** · 看见狗并听见狗叫 | 融合音频与画面特征，定位受支持事件 | 带时间区间的声画证据 |
| 💬 **对白** · 只记得大概的台词 | 优先用外挂或内嵌字幕，缺失时可用 faster-whisper；在可复用的文本索引上模糊匹配 | 命中台词及原片时间戳 |

### Agent 与人工协同

<a href="docs/assets/editing-flow.zh.svg"><img src="docs/assets/editing-flow.zh.svg" alt="MAF 校验的工具操作与人工操作提交到同一条版本化时间线；AG-UI 实时回传，用户确认后由 FFmpeg 渲染" width="100%"></a>

**批量写入一起成功或一起拒绝。** 自动初剪逐镜检索、选片与复核，每处理一镜都重新检查项目。Agent 可以检查导出是否就绪，正式渲染由用户确认当前版本后启动。

### 人物索引、项目会话与工具护栏

<img src="docs/assets/new-systems.zh.svg" alt="Cutliner 新增架构：人物索引、项目会话与工具护栏三条数据流" width="100%">

| 模块 | 数据流与行为 | 源码 |
| :--- | :--- | :--- |
| **全片人物索引** | 对原片分镜并按时间采样。YuNet 找脸，SFace 提取用于匹配的特征；镜头内跟踪、镜头间按相似度合并。用露脸区间并集计算全片占比。UI 可把同一片段归给多人；少于 3 秒只从详情隐藏。默认 CPU，CUDA 索引是独立可选入口。 | [索引与聚类](mini_agent/video/person_index.py) · [GPU 路径](mini_agent/video/person_index_gpu.py) · [人物面板](frontend/src/PeoplePanel.tsx) |
| **项目级会话、片段档案和 Wiki** | 按项目保存交互与任务，可恢复编辑上下文。已提交的剪辑事件及片段证据进入档案，可按操作或版本回看；Wiki 用于摘要和回查，不替代原始事件。 | [会话](studio_sessions.py) · [档案](studio_clip_archive.py) · [Wiki](studio_wiki.py) |
| **工具网关与任务恢复** | 网关绑定当前项目、素材和候选，写入校验预期版本。事件通过 AG-UI 返回工作台；任务支持取消和重启恢复，模型服务异常由熔断控制，导出仍需人工确认。 | [工具网关](studio_tool_gateway.py) · [状态事件](studio_agui.py) · [容错](mini_agent/video/provider_resilience.py) |

### 源码导览

| 模块 | 源码入口 |
| :--- | :--- |
| 剪辑工作台 | [React 前端](frontend/) · [本地服务](studio_server.py) |
| 长视频检索 | [视觉与声画路由](mini_agent/video/neural_retriever.py) · [对白检索](mini_agent/video/dialogue.py) · [边界精修](mini_agent/video/boundary_refiner.py) |
| Agent 剪辑 | [MAF 工具执行图](mini_agent/video/edit_tools.py) · [分镜与初剪](mini_agent/video/collab_edit.py) |
| 人机协同 | [项目版本](studio_projects.py) · [AG‑UI 实时同步](studio_agui.py) · [多轨渲染](mini_agent/video/edit_timeline.py) |

## 快速开始

<details>
<summary>在 Windows 上启动工作台</summary>

需 Python 3.11 和 Node.js 22。

```powershell
git clone --recurse-submodules https://github.com/lansunny/cutliner.git
cd cutliner
python -m pip install -r requirements.txt -r requirements-agent.txt
.\scripts\start-studio.ps1 -Database sqlite
```

打开 [本地工作台](http://127.0.0.1:7861)。配置 Agent 请参考 [`.env.example`](.env.example)；准备视觉模型请参考 [模型脚本](experiments/video_grounding_local/prepare_models.py) 和 [模型依赖](requirements-models.txt)。

</details>
