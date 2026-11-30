# 实现解析

当前主考题为瓶装物资收货复核。见[新版技术方案、两路识别与逐项实测](03-project.md)及[现场录屏流程](04-demo.md)。以下保留原全品类盘点阶段的设计和记录。

## 配置与数据

`desklens/config.py::load_config` 解析 YAML，合并 .env 与进程级覆盖，通过 Pydantic 校验。`desklens/schema.py::Instance` 是算法对象，框为归一化 xyxy。`RunOutput` 是发布对象，序列化时提供明确的分支状态和置信度来源。业务保留原字段以兼容旧报告。

```python
branches[kind] = BranchOutput(
    status='failed' if failure else 'skipped', error_code=failure
)
```

当分支缺席时根据错误码区分失败和跳过。不要根据实例数量判断成功与否，空图上成功清点也可以返回空列表。

## 感知与鲁棒性

`perception.normalize` 校验字节、像素、真实格式和方向，生成同一份标准化 JPEG。A 使用 YOLO 输出框，SAM 对应输出掩码。B 单独读取该 JPEG。B 的整数 ID 转为字符串，0–1000 标准网格转为 0–1，非法框进入解析失败重试。每阶段耗时来自单调时钟。

`runtime.Runtime.run` 提供本地子进程超时和分支级熔断。`perception.retry_after` 解析秒数或 HTTP 日期，获知退避会超出剩余时间时返回失败。服务端 429、鉴权错误、解析重试和模型缺失均有具体错误语义。结构化日志输出阶段、模型、错误码，避免异常正文携带凭证。

## 工位平面算法

`geometry.solve(calibration)` 接收同长度图像点和平面点，返回 3×3 矩阵与标定点 RMS。核心源码：

```python
_, _, vectors = np.linalg.svd(rows, full_matrices=True)
matrix = np.linalg.inv(dst_transform) @ vectors[-1].reshape(3, 3) @ src_transform
```

前一步已将输入平移并缩放。末列奇异向量给齐次方程解，再反变换到原坐标系。至少四组非退化点才可求解。将 bounds 内的框底边中心作为工位位置估计。相机移动时保存新标定或回退到相同的图像视角，旧点位 RMS 不能代替实时漂移检查。

## 对齐与核验

新增 `multiview.inventory`：`regions` 生成有界视图，`project` 还原全图坐标，`merge_observations` 关联跨视图同类实例、标记残片与标签冲突。`service.attach_envelope` 添加 `open_inventory` 并保留待复核项，CLI/API 均可显式启用。公式、配置、Schema 补充和失败边界见 [多视图解析](07-recognition-upgrade.md)。

`algorithms.align(left,right,config)` 输入两列实例，输出候选矩阵、语义子矩阵、匹配与拒配。从已满足门槛的边中最大化全局收益。使用零收益拒配列，让弱边无需占用一个真实实例。别名解决诸如 cup/马克杯的领域词汇对应，bigram 的未知同义词能力有限。

`verification.verify(evidence,generated,config,image,reviews)` 输出 accepted 和带原因的 decisions。全图证据不足时交给 `perception.local_evidence` 执行真实裁剪推理。只有标签、区域和置信度条件同时满足且局部证据未被占用才予以支持。全黑区域可能提高暗部比例，弱光样本要报告真实召回并检查曝光阈值。反光、遮挡、重复物体仍可能造成争议。

## 时序与业务

`temporal.audit` 输入同站点的两个 Frame 和可选坐标记录。两次空间单位一致时使用同一平面坐标，否则在两幅图统一用图像相对距离。移动阈值按对角线归一。关联置信不足、位置缺失和未匹配实例进入人工复核。显式确认的变化用 POST /api/audit 持久化。graph 查询按 edge_type 过滤，associated 只为已接受的实例关联提供边。

## 评测

`metrics.evaluation_assignment(matrix, threshold)` 输入 `[0,1]` 的二维 IoU 矩阵和 `(0,1]` 的阈值，返回配对索引及原始 IoU。有效边收益为 `min(rows, cols)+1+IoU`，虚拟拒配列为 0，无效边为 -1；使用 SciPy 一对一分配，保证先最大化匹配数。函数拒绝 NaN、越界和非法维度。`tests/test_evaluation_matching.py` 用穷举解验证该目标；`scripts/verify_evaluation_matching.py` 输出可检查的反例 JSON。此处不复用业务关联分数，以防统计少计 TP。

`benchmark.load_manifest` 验证图片哈希、相对路径、实例 ID、时间顺序和工位划分。infer 逐条保存分支输出。replay 从同一批 predictions.jsonl 计算标签和几何指标，比较共有成功样本。temporal 把预测事件先映射到人工实例 ID，再计算混淆与关联 F1。mask_scores 仅评价像素真值、预测掩码和尺寸均有效的条目，其余通过覆盖率追踪。

调试时先检查 result.branches 和 warnings，再检查分支日志或 record.json。报告缺像素标注时不填掩码 IoU。需重做实验时使用原始清单、记录版本、相同预测行及报告配置。
# 框选即时识别增量实现

`static/manual-boxes.js` 在 `pointerup` 中计算归一化选区并立即调用 `/api/regions`，而不是要求用户提供名称。选区左上角与右下角按坐标排序，鼠标越界被裁剪到图像范围；UI 显示等待、失败、空结果和成功四类状态。请求期间禁止重复提交。序号检查避免取消后的旧请求更新当前选区，AbortController 仅中断浏览器等待，不能保证撤销已开始的模型计算。

`desklens/regions.py` 的 `RegionRequest` 校验 `0≤x1<x2≤1`、`0≤y1<y2≤1`，拒绝 NaN 和无穷值。服务对上传原图做格式、体积和像素限制，并验证可选 SHA-256。归一化坐标乘图像尺寸后，左上角向下取整、右下角向上取整，得到真实裁剪像素区域；边长小于 6 像素拒绝调用模型。

`recognize_region(path, request, runtime, root)` 返回 `desklens.region.v1` 记录。本地调用 runtime 的 A 分支；云端调用新增 region 分支，复用现有 SDK 解析重试、超时终止与熔断，使用面向选区主体的提示词。只有裁剪 JPEG 进入云端请求，不会附带完整原图。选区内有多个候选时全部保留；显示顺序先按是否覆盖中心，再按框中心到裁剪中心距离，最后按分数排序。这是启发式显示策略，不是经训练的目标选择算法。

将裁剪内模型框映射回原图时，横坐标使用 `x_original=(crop_left+x_crop*crop_width)/image_width`，纵坐标同理。保留 `selection_bbox_xyxy_norm` 作为人工选区，`instances[].bbox_xyxy_norm` 作为模型定位结果，二者不能混同。每次记录包含裁剪哈希、模型元数据、耗时和原始输出，并独立于历史全图报告保存。空候选返回 `no_detection`，异常返回 `failed` 和错误码，均不回填用户标签。模块测试见 `tests/test_regions.py`，真实调用证据见验收文档。

`region_mask.foreground_view` 是第二条局部视图：先按 `context_padding` 扩展用户框，再用该框相对扩展图的坐标提示 MobileSAM。掩码仅决定彩色前景与灰色背景，不能产生类别。若掩码面积落在 `[min_mask_fraction,max_mask_fraction]` 之外，直接记为 `MASK_AREA_OUT_OF_RANGE`，不会调用第二次云端识别。

`region_consensus.decide` 用 `S_ij = 0.5·semantic(label_i,label_j) + 0.5·IoU(box_i,box_j)` 构建两视图矩阵，仅保留同时超过语义和空间门槛的边，再使用带虚拟拒配列的一对一全局分配。原始候选还必须满足 `target_score = 0.5·IoU(candidate,selection) + 0.5·intersection(candidate,selection)/area(candidate)`。无匹配、标签冲突、掩码异常或最佳候选相关度间隔小于 `ambiguity_margin` 都返回 `needs_review`。这是一种拒答策略，减少无证据的肯定展示，不是准确率校准器。

`region_verification.verify_region` 将紧裁剪、前景裁剪的 bbox 映射至同一原图坐标系，保存矩阵、匹配、原因和两路原始元数据。它使用总预算 `region.budget_seconds`：每个子调用只获得剩余时间，预算耗尽时记录 `REGION_BUDGET_EXHAUSTED`。构造单测覆盖一致、标签冲突、掩码失败、回投与预算参数；真实 MobileSAM 测试只证明当前机器可生成前景掩码，不证明类别精度。
