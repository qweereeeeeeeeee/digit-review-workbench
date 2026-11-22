# 固定工位评测数据入口

当前目录预留给用户采集的工位图像。2026-11-21 用户确认尚无图片集和 API 配置，因此没有真实视觉效果统计。

真实评测采用六类样本，normal、occlusion、small_object、similar_objects、empty、hallucination_induction。每张图分配不可复用的 id，标注 truth 实例列表，每个实例有 id、label、归一化 xyxy bbox。记录 station 和采集时间。空背景的 truth 为 []。

manifest.jsonl 每行一个对象，字段包括 id、category、image、station、truth。image 相对于 manifest 文件目录。推理后的 A、B 各包含 instances 与 metadata。人工检查 B 的每个生成实例，将明确不存在的实例 id 写入 hallucinated_ids。真实存在但标签不同需要复核标注，不能简单以 A 未检出作为幻觉真值。

时序案例增加 temporal 对象，其中 before、after 为包含 station、timestamp、instances 的 Frame，links 为人工确认的 [before_id,after_id] 列表。相机固定，时间戳含时区；跨视角配准属于后续扩展。

构造样例的完整可解析格式位于 ../../contracts/cases.jsonl。构造样例用于验证算法，不计入真实工位评测集。建议在训练/调参集冻结阈值后使用独立工位测试集。以工位为单位划分，避免同一工位相邻帧进入不同划分而造成泄漏。
