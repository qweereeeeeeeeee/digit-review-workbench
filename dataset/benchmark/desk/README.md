# 固定工位评测集协议

当前已接收 3 张用户照片，本地保存为 `images/desk-photo-001.jpg` 至 `images/desk-photo-003.jpg`。首张接收信息见 `intake-001.json`，新增两张见本地 `data/recognition-upgrade/intake.json`。图片、接收记录及私人推理产物被 Git 忽略，克隆仓库不会包含这些数据。尚无人工真值和冻结的 manifest.jsonl，因此未纳入正式 benchmark。历史缺口见 results/v3-acceptance/benchmark-status.json；新增两张对照见本地 `data/recognition-upgrade/comparison-002/`、`comparison-003/`。实际拍摄时间未知，记录时间只表示处理时间；不同视角照片不能直接当作时序变化真值。

## 清单字段

每行一个 JSON 对象，定义见 manifest.schema.json 及 desklens.benchmark.Sample。

|字段|约束|
|---|---|
|sample_id|全局唯一，稳定不复用|
|image / image_sha256|相对于清单目录的图片路径及原文件 SHA-256|
|station_id / captured_at|工位稳定标识及带时区的采集时间|
|subset|normal、occlusion、low_light、reflection、small_object、similar_objects、empty 或 hallucination_induction|
|truth_version|冻结的人工作业版本|
|split|tune 或 test，同一工位只属于一个集合|
|truth|实例数组，每项含 id、label 及标准化图像归一化 xyxy bbox；空图为 []|
|observed_reference_points|可选，按原标定顺序填写本帧参考点的归一化 xy 坐标，供漂移检查|
|plane_truth / plane_truth_unit|可选，按真值 ID 提供平面坐标和实测单位，用于定位误差与覆盖率|
|previous_sample_id|可选，指向同工位更早的快照|
|events|可选，逐项记录 before_id、after_id、event；新增只写 after_id，移除只写 before_id|

人工真值掩码用 truth 实例的 mask_path，路径相对于清单目录。掩码 PNG 的宽高须与标准化后的输入一致，前景像素值大于 127。未提供时只计算框指标。人工标注无法确认身份时单列复核状态，避免把其当作确定链接。

## 固定预测和人工复核

先用 benchmark infer 写出 predictions.jsonl。获得图像云端处理授权后才指定 --allow-cloud。对该次 B 的输出逐项核查，把虚构物品的生成 ID 填入对应预测行的 hallucinated_ids，可为空数组。缺字段代表未完成幻觉标注，不能等同于「没有幻觉」。保持原图、配置、任务目录与记录不变；预测因网络或模型失败时保存失败原因。

案例构造脚本和公开图运行记录可以用来理解格式和排查链路。正式报告只引用经过上述冻结和人工审核的工位样本。
