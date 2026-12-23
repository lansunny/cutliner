# FlashVTG · 画面检索

[English](#english) · [检索架构](assets/cutliner-text-retrieval.zh.svg) · [推理源码](../experiments/neural_retrieval/flashvtg_runtime.py)

纯视觉检索使用 [FlashVTG 的 QVHighlights / SlowFast + CLIP 权重](https://github.com/Zhuo-Cao/FlashVTG#-model-zoo)。第一次检索提取两路视频特征；同一素材、范围和预处理下，换查询只需重新编码文本、定位和排序。安装和启动工作台不会扫描影片。

### 安装与试跑

在仓库根目录执行。使用 Windows、Git、Python 3.11 和支持 CUDA 的显卡。以下以 PyTorch 2.6 / CUDA 12.4 为例；其他驱动请选用[匹配的 PyTorch 构建](https://pytorch.org/get-started/previous-versions/)。已有模型环境可跳过创建和 PyTorch 安装。

```powershell
git submodule update --init --recursive
py -3.11 -m venv experiments/video_grounding_local/.venv
$modelPython = ".\experiments\video_grounding_local\.venv\Scripts\python.exe"
& $modelPython -m pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
& $modelPython -m pip install -r requirements-models.txt
& $modelPython experiments/video_grounding_local/prepare_models.py
```

[安装器](../experiments/video_grounding_local/prepare_flashvtg.py)固定 FlashVTG 与 [HERO 提取器](https://github.com/linjieli222/HERO_Video_Feature_Extractor) 版本，校验模型和配置哈希。权重、上游代码及附加依赖保存在本地模型目录，不随仓库分发。

用[工作台的应用环境](../README.md#快速开始)运行下例，将 `sample.mp4` 换成本机短视频。指定英文查询后只做本地粗检索，不调用云端规划、复核或导出。

```powershell
python video_main.py --video sample.mp4 --request "A person opens a door" --visual-query-en "A person opens a door" --retrieve-only --no-boundary-refine --device cuda
```

| 步骤 | 输入与输出 |
| :--- | :--- |
| 运动 | SlowFast R-50（Kinetics-400，8×8）按 2 秒分段。30 fps 解码，Fast 取 32 帧，Slow 取 8 帧，得到 2,304 维特征。 |
| 画面与文本 | CLIP ViT-B/32 每 2 秒提取一个 512 维画面向量；查询使用最多 32 个 token 的隐藏状态。 |
| 定位 | 两路特征分别归一化，依次拼接运动、画面和窗内起止位置，合计 2,818 维。重叠窗口最长 150 秒；满足多尺度条件时另用 48 秒短窗。 |
| 候选 | 将预测起止秒数加上窗口的原片偏移，去重、排序；部署局部模型后可再精修。分数不是动作存在的保证。 |

工作台的 `/api/health` → `visual_retrieval` 检查配置和文件是否齐全。实际运行看输出目录的 `retrieval.json` → `details.visual`：`model` 应为 `flashvtg`，`clip_cache_hit` 与 `slowfast.hit` 分别记录缓存命中。自动模式要求 CUDA；资源不足或资产缺失会报错，不会静默换模型。

### English

[Architecture](assets/cutliner-text-retrieval.en.svg) · [Model zoo](https://github.com/Zhuo-Cao/FlashVTG#-model-zoo)

Visual search uses **FlashVTG on QVHighlights**. Run the first PowerShell block above from the repository root on Windows with Git, Python 3.11 and a CUDA GPU. Choose a [compatible PyTorch build](https://pytorch.org/get-started/previous-versions/) if needed. The installer pins FlashVTG and HERO, verifies the weights and configuration, and stores them locally. Installing the models does not index your videos.

Run the second block with the [application Python](../README.en.md#quick-start) and a short local video in place of `sample.mp4`. This runs coarse retrieval without cloud calls, review or export.

| Stage | Data flow |
| :--- | :--- |
| Motion | SlowFast R-50 (Kinetics-400, 8×8) encodes 32 fast and 8 slow frames per two-second unit into 2,304 features. |
| Image and text | CLIP ViT-B/32 encodes one 512-dimensional image vector per unit and up to 32 query tokens. |
| Grounding | Normalize each stream separately, then concatenate motion, image and two time coordinates. FlashVTG uses overlapping windows up to 150 seconds, plus 48-second windows when multi-scale search is active. |
| Output | Map start and end times to the source, deduplicate and rank. Local boundary refinement is optional. Scores are not proof of a match. |

`/api/health` checks configuration and asset presence only. To verify inference, inspect `details.visual.model` in the resulting `retrieval.json`. Repeat the query to check `clip_cache_hit` and `slowfast.hit`. Automatic device selection requires CUDA and never switches models on failure.

### 混合声画 · Hybrid queries

声画事件附加视觉条件时使用 QD-DETR 辅助定位，另需声画事件模型。下列命令仅准备该视觉依赖，不改变默认路由。

Hybrid event queries use QD-DETR for visual support and require a separate audiovisual model. This installs that visual dependency without changing the default.

```powershell
& $modelPython experiments/video_grounding_local/prepare_models.py --model qd_detr
```
