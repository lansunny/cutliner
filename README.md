<p align="center"><strong>简体中文</strong> · <a href="README.en.md">English</a></p>

<p align="center">
  <img src="docs/assets/cover.svg" alt="Cutliner：长视频检索与人机协同剪辑" width="100%">
</p>

<p align="center">
  <strong>在几小时的素材里找到想要的镜头，然后直接在同一个工作台剪出来。</strong><br>
  描述画面、模糊台词或声音；让 Agent 查找和编排，自己也能随时接手。
</p>

<p align="center">
  《慕尼黑》<strong>2:43:50</strong> 原片 · <strong>4:42</strong> 无缓存全片检索 · <strong>2:25</strong> 复用索引的实际交付案例
</p>

<p align="center">
  <a href="#慕尼黑实机演示">实机演示</a> · <a href="#几小时的电影要处理多久">实测耗时</a> · <a href="#后端架构">后端架构</a> · <a href="#快速开始">快速开始</a>
</p>

## 《慕尼黑》实机演示

**原片 2 小时 43 分 50 秒。** 输入「一群男人围坐在桌边吃饭」，一个实测查询的首位候选落在 **00:28:00–00:28:35**。换成「一群人在花园里坐在一个长桌子吃饭」，另一次查询将 **01:21:15–01:22:30** 排在首位。候选直接映射到原片时间线，不必把整部电影先切成小文件。

<p align="center">
  <a href="docs/assets/munich-editor.jpg"><img src="docs/assets/munich-editor.jpg" alt="《慕尼黑》在 Cutliner 工作台中的分镜连线、多轨序列、原片时间条和候选池" width="100%"></a>
</p>

| 围桌吃饭 · 全片检索 | 花园长桌 · 全片检索 |
| :---: | :---: |
| [![围桌吃饭候选](docs/assets/munich-table-search.jpg)](docs/assets/munich-table-search.jpg) | [![花园长桌候选](docs/assets/munich-garden-search.jpg)](docs/assets/munich-garden-search.jpg) |
| 00:28:00–00:28:35 | 01:21:15–01:22:30 |

### 把搜到的镜头编成一条片

用实际检索记录在工作台操作：移动分镜卡片、重连改变播放顺序、拖动原片时间条修改切点。画布位置和播放顺序分开；调整切点后，旧的复核结论不会沿用。

<img src="docs/assets/munich-edit-sequence.gif" alt="实机录屏：拖动分镜、通过端口更换顺序、在原片时间条调整入点" width="100%">

<details>
<summary>查看最终导出的序列，以及围桌吃饭片段</summary>

下面的序列由两个候选经过人工调整、核对和确认后在本地实际渲染。它展示工作台操作，不冒充一次全自动评测。

<a href="docs/assets/munich-delivery.jpg"><img src="docs/assets/munich-delivery.jpg" alt="《慕尼黑》双镜头序列已导出，工作台正在预览实际成片" width="100%"></a>

<img src="docs/assets/munich-dinner-excerpt.gif" alt="围桌吃饭候选内的 3.5 秒片段" width="512">

</details>

> 只展示少量画面和工作台录屏；仓库不分发电影原片或完整剪辑。

## 几小时的电影要处理多久？

| 《慕尼黑》实测，单机 RTX 3060 Laptop · 6 GB | 耗时 | 计时边界 |
| :--- | :--- | :--- |
| 从无缓存到全片候选 | **4 分 42 秒** | 包含全片特征提取、检索和局部精修，返回 12 个候选；这条任务后续未通过交付。 |
| 复用索引后再次搜索 | **20.5 秒** | 同一电影的另一条查询，包含全片本地检索与局部精修；不含云端复核或导出。 |
| 已建索引，实际交付 MP4 | **2 分 25 秒** | 「电视画面里有人对着麦克风说话」单段任务；含检索、Agent 复核、裁剪及成片检查，导出约 10 秒。 |

这是 **三条不同实测**，不是一次任务的分段计时，也不是平均耗时或普遍命中率。交付案例与预标区间的时间 IoU 约为 **0.89**；[计时和评测口径](docs/evaluation/munich-speed.json)记录了同批未交付和未通过时间区间检查的结果。

快的关键是**全片只建一次时间特征索引**：保留原始画幅比例，用稀疏帧建立全片索引；换查询时复用特征，只有候选附近才加密读帧。高度重叠的候选合并名额，再由后续不同区间补到候选池。

## Cutliner 能做什么

- **按证据检索长视频。** 画面走视觉定位；「画面有狗、能听到狗叫」走受支持的声画路径；记不清原话时可走对白检索，优先读取自带字幕，没有再按配置转写，返回时间戳和候选。
- **用对话操控剪辑。** Agent 可以规划分镜、检索和选片、精调与复核、调整镜头与轨道顺序，并把实际状态和进展同步给工作台。
- **随时手动接手。** 拖动分镜卡片、重新连线、编辑多轨序列、选段连续预览，并用原片时间条调切点。用户和 Agent 操作同一项目，不需要在两个剪辑器之间搬运结果。
- **只对确认的版本交付。** 工作台保留候选来源、核对状态、操作记录和版本；证据不足可以停下来。用户确认当前版本后才渲染成片。

## 后端架构

<img src="docs/assets/architecture.svg" alt="Cutliner 后端架构：本地检索、MAF 执行图、版本数据库、AG-UI 事件、人工确认与 FFmpeg" width="100%">

| 层 | 职责 |
| :--- | :--- |
| **工作台与本地服务** | React + TypeScript 承担分镜、预览、多轨和对话；Python 本地服务处理授权、素材、取消和后台任务。见 [前端](frontend/) · [服务入口](studio_server.py) · [任务运行器](studio_jobs.py)。 |
| **本地检索与证据** | CLIP + QD-DETR 做视觉粗定位，文本条件时序模型精修边界；声画融合模型支持 28 类有声可见事件；对白用有时间戳的字幕或 faster-whisper。见 [检索路由](mini_agent/video/neural_retriever.py) · [边界模型](mini_agent/video/boundary_refiner.py) · [对白检索](mini_agent/video/dialogue.py)。 |
| **Agent 执行图** | Microsoft Agent Framework（MAF）把版本检查、模型提议、参数校验、工具分支和终止拆成节点。空工程不能直接补齐，未选片不能精调，写批次失败不半提交；逐镜初剪每处理一镜都重新检查状态。见 [工具图](mini_agent/video/edit_tools.py) · [初剪子图](mini_agent/video/collab_edit.py)。 |
| **版本、事件与交付** | SQLite / PostgreSQL 事务提交时间线、复核状态和事件；AG‑UI 通过 SSE 回传到界面。旧提议不会覆盖人工更改；导出检查结束 Agent 本轮，只有独立的用户确认入口能启动 FFmpeg。见 [项目状态](studio_projects.py) · [AG‑UI](studio_agui.py) · [多轨渲染](mini_agent/video/edit_timeline.py)。 |

原片、特征和文件保存在本地。对话解析或候选复核使用云端模型时须授权；发出的是必要的文本或候选证据，不是整部电影。视觉相似度不等于语义核验：长事件、细小动作和遮挡可能漏检，固定类别声画模型也不覆盖任意声音条件。

### 组件评测

| 对照 | 结果 |
| :--- | :--- |
| [AVE 衍生任务](docs/evaluation/heldout-results.json)：纯视觉 → 声画时序融合 | Macro F1 **73.3% → 81.0%**；R@1（tIoU ≥ 0.5）**66.8% → 76.8%** |
| [Charades-STA](docs/evaluation/boundary-results.json)：粗定位 Top-1 → 局部精修与 Top-3 重排 | 平均 tIoU **0.202 → 0.336**；边界 MAE **8.94 秒 → 6.63 秒** |

这是分模块对照，不是成片成功率。查阅[训练配置](docs/evaluation/training-config.json)。

## 快速开始

Windows · Python 3.11 · Node.js 22。默认示例用 SQLite，不依赖 Docker：

```powershell
git clone --recurse-submodules https://github.com/lansunny/cutliner.git
cd cutliner
conda create -n cutliner python=3.11 -y
conda activate cutliner
python -m pip install -r requirements.txt -r requirements-agent.txt
.\scripts\start-studio.ps1 -Database sqlite
```

打开 [http://127.0.0.1:7861](http://127.0.0.1:7861)。大文件用本地路径导入；需要 PostgreSQL 时可用 Docker Desktop 并直接运行 `.\scripts\start-studio.ps1`。

**准备本地视觉模型**（使用 GPU 时先参考 [PyTorch CUDA 安装说明](https://pytorch.org/get-started/locally/)）：

```powershell
python -m venv experiments/video_grounding_local/.venv
experiments/video_grounding_local/.venv/Scripts/python.exe -m pip install -r requirements-models.txt
experiments/video_grounding_local/.venv/Scripts/python.exe experiments/video_grounding_local/prepare_models.py
```

- **Agent 对话与复核**：复制 [`.env.example`](.env.example) 为 `.env`，配置 DeepSeek 与通义千问，再启动。云端调用可能计费。
- **对白转写**：现有文本字幕可直接用；无字幕时可另装 `requirements-dialogue.txt` 并准备 faster-whisper 权重。
- **自训练模型**：按 [边界精修清单](experiments/boundary_refiner_local/approved_boundary_model.json) 和 [声画定位清单](experiments/av_grounding_local/approved_event_model.json) 部署。权重和数据不随仓库分发；只跑上游视觉定位时可设 `LOCAL_BOUNDARY_MODEL=off`。
- **本地检查**：见 [GitHub Actions 工作流](.github/workflows/studio-ci.yml)，包含工作台构建、持久化、MAF 非法路径和实际 MP4 输出检查。

<sub>模型与数据：[Lighthouse](https://github.com/line/lighthouse) · [QD-DETR](https://github.com/wjun0830/QD-DETR) · [CLIP](https://github.com/openai/CLIP) · [PANNs](https://github.com/qiuqiangkong/audioset_tagging_cnn) · [AVE](https://github.com/YapengTian/AVE-ECCV18) · [Charades-STA](https://github.com/jiyanggao/TALL)。界面：[Vanta](https://github.com/tengbao/vanta) · [Ashi Liquid Glass](https://github.com/the-Ashkanian/ashi-liquid-glass)。</sub>
