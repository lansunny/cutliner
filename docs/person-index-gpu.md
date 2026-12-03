# 后端 CUDA 人物索引

在已安装 CUDA 版 PyTorch、torchvision 和 OpenCV 的模型环境中，安装可选依赖 `requirements-person-index-gpu.txt`。沿用 `scripts/install_face_models.py` 安装的 YuNet 和 SFace 权重。该入口不修改工作台的默认 CPU 路径，也不需要启动服务。

```powershell
python -m scripts.run_person_index_gpu "D:\media\film.mkv" --start 60 --seconds 65 --report runs/face-pilot
python -m scripts.run_person_index_gpu "D:\media\film.mkv" --full --report runs/face-full
```

`--seconds` 只写评测目录，不能成为工作台的正式索引。`--full` 必须从 0 开始，并检查源文件版本、采样覆盖和 CUDA 证据，再向 `studio_data/person_index/<media_id>.json` 发布兼容索引。若有同名缓存则拒绝覆盖。自定义服务数据目录可指定 `--data-dir`，模型目录可用 `--models` 指定。

- FFmpeg 单遍 NVDEC、按时间采样和 `scale_cuda`；缩放后的 NV12 经进程管道回到主机，再送入 PyTorch。没有宣称跨进程零拷贝。
- PyTorch CUDA 计算 BGR、镜头直方图/画面变化、YuNet 解码与 NMS、脸部对齐以及轨迹和跨镜头相似度。ONNX Runtime 两个模型用 CUDA 设备指针收发 batch，禁止 CPU 算子回退，以实际模型 profile 检查执行提供方。
- CPU 作镜头峰值决策、匹配分配、区间合并、JPEG 缩略图编码和写入。镜头时间使用同一套低帧率采样网格，不运行原 CPU 路径的逐候选切点精修，不能保证完全相同的边界。
- `status.json` 给出进度和失败原因，`gpu_details.json` 给出阶段时间及显存采样，`nvdec.log` 和 ONNX Runtime profile 记录执行证据。CUDA 事件时间与扫描墙钟时间有包含关系，不应相加。整卡显存包含其他应用，PyTorch 显存不包含 NVDEC/ONNX Runtime。
- 索引只保存片内匿名编号、时间区间和小头像，不保存脸部向量，不发送视频和人脸。
