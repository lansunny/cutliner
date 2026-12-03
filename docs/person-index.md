# 全片人物索引

在项目 Python 环境运行一次：

```sh
python scripts/install_face_models.py
```

脚本从 OpenCV Zoo 下载 YuNet（MIT）和 SFace（Apache-2.0），并校验 SHA-256。不下载任何影片或人脸图库。离线安装可把两个校验过的 ONNX 文件放进 `studio_data/weights/faces/`。自定义服务器数据目录时，使用 `--directory` 安装到相应的 `weights/faces`，或者在启动工作台前设置 `CUTLINER_FACE_MODELS` 指向模型文件夹。正常执行工作台构建并更新本地服务即可看到新面板。

导入或选择一部完整影片，打开素材面板的 **人物** 标签，点 **分析整部影片**。完成后选择露脸占比阈值，点头像查看各次露脸的时间和片段。人物是片内匿名编号，不推断姓名；同框的不同人物各自都计时。

- 分镜头，本地最多每秒采样四次。跟踪和跨镜头人脸聚类使用 OpenCV；不跨镜头插值，不把未检测到的遮挡时间补成露脸时间。
- 占比是同一人全部可见区间并集的长度除以全片时长。默认显示严格超过 3% 的人物；无人超过则按露脸时长展示最多 5 位。手动调整占比可进一步筛选。
- 人物详情只列至少 3 秒的单条区间。较短记录仍完整保存在索引，继续参与累计露脸时间、排序和全片占比。
- 缓存按源素材版本保存在服务器数据目录的 `person_index/`。包含时间和头像，不保存人脸向量、不上传视频或人脸。删除该缓存可移除分析数据；不会删除原片。
- 分析使用已有后台任务槽，可停止，不影响浏览和播放。分析时不能同时开始其他使用同一任务槽的操作。
- 这是视觉露脸索引，漏检、侧脸、妆容变化、分饰多角都会影响结果。不会识别背影，尚未和文本动作搜索联动。

模型说明：[YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) / [SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface)。
