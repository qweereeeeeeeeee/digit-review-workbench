# 标签关联与裁剪重复治理实测（2026-11-24）

## 算法改动

全局框直接和裁剪残片比较 IoU，可能因面积差而错失同一物品。新增可见区域规则：对于触及裁剪边缘的同类预测，将已有框与当前裁剪区域求交，再计算可见框 IoU；达到 `multiview.duplicate_iou` 才参与一对一分配。此规则由 `multiview.crop_visible_matching` 控制。原来的包含率关联仍保留，因此这不是对所有重复问题的通用保证；嵌套、遮挡与模型框错误仍需人工审查。

`label_relations` 增加两条可配置关系：毛绒玩具/玩偶、brush/hairbrush。只有两框 IoU≥0.75 才提供 0.85 的关联分数。它表达“当前几何证据下可以是同一实例”，不宣称两个词在所有语境中严格同义，更不能证明材质或用途。关系不进行传递闭包，同一视图的实例不合并。原始标签与观察框保留在 observations，非普通 IoU 合并继续标记需复核。0.85 是策略分数，不是校准概率。

规则由这两张开发照片暴露的问题驱动，不能在同一数据上宣称泛化创新增益。测试包括高重合关联、空间分离拒绝、同视图不合并、关闭关系的消融以及边缘残片关联。58 项自动化测试通过。

## 冻结响应消融

使用 `scripts.replay_matching_trial`，所有组读取同一份源响应，记录 SHA256，`inference_executed=false`。

|冻结数据|旧规则|仅标签关系|仅可见区域|两项同时开启|
|---|---:|---:|---:|---:|
|上一轮杂乱图响应|19|18|18|17|
|上一轮置物架响应|5|5|5|5|
|本轮杂乱图新响应|21|20|20|19|
|本轮置物架新响应|6|6|6|6|

表中数值是候选数，不是 TP 或正确资产数量。上一轮玩具 ROI 在旧规则和仅可见区域组中为 needs_review，开启标签关系后为 consistent；原始框 IoU 0.862165，未修改原始模型输出。

## 新的真实推理

仍使用已授权的两张照片及裁剪，返回模型 glm-4.6v。两个全图运行分别完成 5/5、3/3 视图。原始响应、掩码、输入哈希和元数据保存在 Git 忽略目录 `data/recognition-upgrade/matching-20261124/`。

|项目|002 杂乱桌面|003 置物架|
|---|---:|---:|
|上一轮实际融合候选数|19|5|
|本轮实际融合候选数|19|6|
|本轮全图端到端耗时（秒）|62.7237|41.5795|
|局部核验耗时（秒）|20.2946|18.0079|
|局部紧裁剪识别|梳子（自报 0.95）|毛绒玩具（自报 0.90）|
|两视图预测框 IoU|0.973538|0.869758|
|关联语义分数|1.0|0.85|
|局部决策|consistent|consistent|

玩具前景返回“玩偶”，由新规则关联成功。梳子两视图均返回“梳子”。上述 IoU 衡量预测间一致性，不是相对人工真值的定位准确率。ROI 为本轮重新指定的归一化选区，与上一轮鼠标拖拽有微小差异，严格因果比较应使用冻结响应表。

杂乱图仍有 laptop 重复及 sieve/container/basket 等疑似误识别，置物架多出 package 候选。真实新推理的生成随机性可能抵消规则改善，因此不能由跨运行候选数计算准确率提升。本轮出现 API_CONNECTION 重试及玩具 ROI 的一次 API_PARSE_FAILED 重试，最终成功；耗时不是稳定吞吐或分位数指标。

全图运行 ID：002 `de0230bad83e47a2a51744b09435e20c`，003 `8efcee0d79b54085bf58694a58c7f187`。ROI ID：002 `0bc047f0fa3548c8ae233561ab7599c0`，003 `befc9a113675479085696ba24bfae885`。各 `photo-*/trial.json` 关联配置、Git SHA 与全图/ROI 证据；两份 comparison 目录展示上一轮与本轮实际响应。该页面复用对照渲染器：此处“原版 B”代表上一轮多视图结果，而非最早的单视图基线，应按 JSON 的运行 ID 和本节口径解释。

## 复现

```bash
# 明确取得照片与裁剪的云端授权后执行；不包含人工答案。
python -m scripts.run_recognition_trial dataset/benchmark/desk/images/desk-photo-002.jpg --cloud --roi .196 .468 .44 .832 --output data/new-trial/photo-002
python -m scripts.run_recognition_trial dataset/benchmark/desk/images/desk-photo-003.jpg --cloud --roi .44 .235 .62 .86 --output data/new-trial/photo-003
# 无网络重放：参数也可指向带 verification 的 ROI record.json。
python -m scripts.replay_matching_trial data/recognition-upgrade/acceptance-20261124/full-002/d66b5b11bdce44d2a853472fb80f93fa/record.json --output data/replay/ablation.json
```

正式 Precision、Recall、F1 仍未测量：缺少冻结的人工逐实例标注与独立留出集。下一步应标注重复对与相邻物品负例，量化重复合并召回率、错误合并率和语义过度拒绝率；不应仅继续降低 IoU 阈值来追求更少候选。
