# 多视图识图增强验收记录

## 实现和边界

本轮改进推理流程，没有训练或更换模型权重。YOLO11n 类别不能覆盖所有日用品；SAM 掩码不能证明类别；同模型多视图或 A/B 一致均可能共同出错。用户明确授权了新增两张图及裁剪的智谱调用。全部图片、原始响应和带框报告在 Git 忽略目录，属于开发样本 `private_desk_smoke`，不能用作独立留出测试集。

`multiview.inventory` 独立执行全图 B，再执行局部视图，不接收 A 的标签、框或人工答案。长宽比达到 2 时沿长边切两块，否则四块；局部边长默认占原图 65%，最多 5 个视图。全图和局部使用同一增强提示，要求逐实例观察、避免猜测遮挡内容，未写入本次图像答案。

投影公式为 `x_global=(crop_x+x_local*crop_width)/image_width`，y 同理，保留原始局部框。跨视图同类框按 IoU≥0.55 一对一关联，不合并同视图里的两个实例。若 IoU 不够但 `IoS=intersection/min(area_a,area_b)` 达到 0.9、面积比小于 0.8，则允许残片关联，标为 `fragment_association_review`。嵌套同类物品仍可能误关联，需复核。

跨类别框 IoU≥0.65 时保留 `label_conflict_review`，不得继续作为无争议支持项。其他状态为 `multi_view_consistent`、`single_view_review`，都不是正确概率。`open_inventory` 中全图来源为 `global_candidate`，纯局部新增为 `supplemental_review`，不因 YOLO 无支持而丢失；`verification.accepted` 仍只是本地证据门控后的子集。

切片思路参考 [SAHI 官方说明](https://github.com/obss/sahi/blob/main/docs/guides/sliced-inference.md)，IoS 参考 [官方后处理](https://github.com/obss/sahi/blob/main/sahi/postprocess/combine.py)。本仓库独立实现投影、关联和审计状态，未复制其源码，不把通用切片方法宣称为原创模型架构。

## 鲁棒性与来源

`multiview.budget_seconds` 默认为 180 秒，增强 CLI/API 将进程上限至少设为预算加 30 秒。单次 API 请求受剩余预算约束，复用解析校验和重试。鉴权、配置错误终止后续请求。部分失败保留成功视图并设置 `partial=true`、`MULTIVIEW_PARTIAL`；全失败抛出真实错误码。

每次成功立即保存 `view-N-response.json`，包括裁剪范围、哈希、原始响应、请求/返回模型、usage 和耗时；失败写 `view-failures.json` 及脱敏日志。后续超时也不会删除已完成响应。原版与增强版对照必须具有相同标准化输入 SHA。

## 使用与重放

从仓库根目录，在已配置依赖、凭证和图片授权的环境执行：

```bash
python -m desklens.cli dataset/benchmark/desk/images/desk-photo-002.jpg --station desk-user-view2 --cloud --enhanced --output data/recognition-upgrade/new-run
python -m uvicorn desklens.api:app --host 127.0.0.1 --port 8002
curl -X POST http://127.0.0.1:8002/api/scans -F 'file=@dataset/benchmark/desk/images/desk-photo-002.jpg' -F 'allow_cloud=true' -F 'enhanced=true' -F 'station=desk-user-view2'
```

CLI 成功退出 0，推理失败 1，无效参数 2。API 未授权云端却开启 enhanced 时返回 400 / CLOUD_AUTHORIZATION_REQUIRED。默认保留原版单图作为基线；增强每张图最多 5 次视觉请求，各次可能重试。既有 YOLO 局部复核仍在本地。

冻结响应后可离线重放，无额外 API 调用：

```bash
python -m scripts.compare_inventory_runs --baseline data/baseline/RUN_ID/record.json --enhanced data/enhanced/RUN_ID/record.json --remerge --output data/comparison
```

RUN_ID 替换成对应真实运行标识，record.json 旁需有 input.jpg。工具校验相同输入及成功分支，输出 comparison.json、merge-replay.json、report.html。重放保存源记录哈希、Git SHA、配置、实例及关联，不覆盖原始响应，不沿用旧实例 ID 的局部核验证据，报告明确标示未重算本地证据。

## 实测结果

请求和实际返回均为 `glm-4.6v`，本地模型权重不变。增强版同时改变提示与视图，故单列增强全图阶段，不能将总变化全部归因于切片。

|项目|新图一|新图二|
|---|---:|---:|
|原版 A 候选数|8|2|
|原版 B 候选数|14|4|
|增强全图 B 候选数|13|5|
|成功视图/计划视图|5/5|3/3|
|仅 IoU 合并候选数|24|6|
|冻结响应后残片关联重放候选数|18|5|
|重放后全图来源/局部新增|13 / 5|5 / 0|
|跨类别冲突对|1|0|
|原版端到端秒数|34.3000|27.0270|
|增强端到端秒数|76.6072|39.5808|
|增强 B 总 tokens|10441|3857|
|正式 Precision/Recall/F1|null|null|

耗时为各一次运行，不是 p50/p95，含加载、API 和局部复核。后处理重放为毫秒级计算，不是重新推理。tokens 是服务返回用量，不等于账单金额。证据保存在本地 `data/recognition-upgrade/comparison-002/`、`comparison-003/` 及同级 baseline/enhanced 目录，不随 Git 发布。

## 结果讨论

新图二新增第三件瓶装物候选，维持玩偶和风扇状设备，并归并裁剪切出的半个瓶子；边缘遮挡物仍需复核，不能断言整图只有 5 件物品。

新图一补出线缆候选，也出现 container/basket 这类局部误认或歧义，并残留电脑、瓶子重复候选。24 降为 18 不表示 18 是正确数量；13 项全图来源与 5 项局部新增明确分开。裁剪丢失上下文会损害类别判断，同模型重复一致不能排除共同错误。

数量增加不证明召回提升，数量减少不证明去重正确。须人工冻结框、类别层级、可见范围，再计算 TP/FP/FN，并在未参与调参的新图上验证。开放词汇检测或领域训练仍是改善类别覆盖的方向，本轮策略不能代替这些工作。

## 验证和提交

40 项自动化测试通过，其中 9 项多视图用例覆盖投影/长图切片、同视图实例独立、跨视图合并与冲突、残片与相邻目标、部分失败、鉴权终止、API 授权及结果保留。它们是构造测试，不是模型性能。

`d50c7e2` 引入多视图推理与接口；`d572e19` 加入残片关联、候选分层、冻结响应重放。原版推理、增强推理和后处理回放分别保留，无重新训练、无虚构准确率、无私人图像上传仓库。
