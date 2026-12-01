<p align="center"><strong>简体中文</strong> · <a href="README.en.md">English</a></p>

<p align="center">
  <img src="docs/assets/cover.svg" alt="Cutliner：长视频检索与 Agent 剪辑" width="100%">
</p>

<p align="center">
  <strong>从几小时的长视频里找出想要的镜头，直接剪成片。</strong><br>
  用画面、对白或声音找片；让 Agent 编排，也可以随时接手多轨时间线。
</p>

<p align="center">
  <a href="#慕尼黑实机演示">实机演示</a> · <a href="#功能亮点">功能亮点</a> · <a href="#架构与源码">架构与源码</a> · <a href="#快速开始">快速开始</a>
</p>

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

<img src="docs/assets/architecture.svg" alt="Cutliner：本地检索、Agent 执行图、项目版本和成片导出" width="100%">

### 长视频提速：全片稀疏编码，候选局部精修

FFmpeg 按时间采样，缩放时保留原画幅。CUDA 解码路径先在显存中抽帧，只把保留的帧传回 CPU 做预处理，再批量交给 CLIP 编码。同一素材换词搜索时复用全片特征。QD-DETR 在时序窗口中预测候选区间，长片可合并长短窗口的结果，去掉高度重叠的候选，让不同区间补位。部署自训练的边界模型后，只在候选附近按原片时间戳加密取帧，修正起止时间。

### 多模态检索：根据需求选择证据

视觉任务走文本到时间区间的定位模型；声画任务融合音频与画面特征，对受支持事件返回带时间的证据。对白优先读取外挂或内嵌字幕，没有字幕时可用 faster-whisper 转写。对白索引可复用，结合词项和字符片段匹配模糊台词，并用字幕时间戳回到原片。

### Agent 编排：模型提议，执行图决策

Microsoft Agent Framework（MAF）把项目检查、模型提议、参数校验和工具执行拆成节点，以条件边分流。工具参数经过类型校验，后端再检查镜头、选段及版本是否仍有效；写操作按批提交，校验失败不留下半批修改。自动初剪逐镜检索、选片和复核，每处理一镜都重新检查项目状态。

### 人机协同：版本化时间线与实时交付

人工和 Agent 共用同一份项目。SQLite / PostgreSQL 在同一事务中保存剪辑变更和事件，拦截基于旧版本的写入；AG‑UI 通过 SSE 推送事件和状态快照，断线后按事件序号续接。Agent 的导出检查只报告是否就绪，用户确认当前版本后，FFmpeg 才按多轨时间线渲染 MP4。渲染完成时再核对项目版本和源文件，避免交付已经过期的结果。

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
