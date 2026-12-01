# 模型、样图与第三方来源

本地推理使用上游发布的权重，项目实现检索和验证逻辑。完整交付包将三份权重放在源码目录的 models 下，Git 仓库通过下载脚本恢复同一组字节。脚本核验的 SHA-256 在 config/model-sha256.json 中。来源为 [Ultralytics v8.3.0 发行资产](https://github.com/ultralytics/assets/releases/tag/v8.3.0)。

|文件|运行作用|上游实现|
|---|---|---|
|yolo11n.pt|通用物体类别与框|[Ultralytics](https://github.com/ultralytics/ultralytics/tree/v8.3.240)|
|mobile_sam.pt|按实例框获得像素掩码|[MobileSAM](https://github.com/ChaoningZhang/MobileSAM)|
|yoloe-11s-seg-pf.pt|限制词表补充检测与分割|[Ultralytics YOLOE](https://github.com/ultralytics/ultralytics/tree/v8.3.240/ultralytics/models/yolo/yoloe)|

Ultralytics 提供 AGPL-3.0 及商业许可路径，MobileSAM 上游列有 Apache-2.0。包内附许可文本；使用和分发应按相应上游发布条件处理。参考 [Ultralytics 许可](https://github.com/ultralytics/ultralytics/blob/v8.3.240/LICENSE) 和 [MobileSAM 许可](https://github.com/ChaoningZhang/MobileSAM/blob/master/LICENSE)。

dataset/lost_found/coffee.png 来自 scikit-image 的 coffee 样图，摄影者 Rachel Michetti，CC0。此图可用于本地测试及公开展示。[图片来源与授权说明](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.coffee)

方案 B 使用账户配置的智谱视觉托管服务。交付实验记录的模型为 glm-4.6v，每次使用的服务模型、提示摘要和返回用量见评测 JSON。账户凭证由本机环境读取。
