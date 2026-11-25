# DeskLens 录屏脚本

先打开服务根路径 `/`。读出题目与问题，展示同一输入哈希。先看左侧分类计数、框和单件掩码，再看右侧独立生成的框、数量差及复查记录。切换到第二张照片，说明各自漏检或重复的具体案例，比较各阶段候选数和两路耗时。打开原始 JSON 核对来源，随后按 README 的主考题命令实际运行一次。下面各节用于扩展演示。

## 可选：增强识图与失败案例对照

报告中增加单物品查看演示：点击照片里的杯体/玩偶，确认仅一个橙色框可见；在重叠区域用候选按钮切换；按“显示全部”恢复所有框。再演示“隐藏全部”、物品下拉选择和 Esc 恢复。此交互用于减少拥挤场景的视觉干扰，不修改原始预测或物品数量。

框选识别演示：按 README 启动 `desklens.report_app`，通过 `/reports/` 地址打开报告，选择本地模型或经授权的云端模型。点“框选并识别”，拖拽物品边界后直接松开，不输入名称。展示“模型正在识别”提示和自动返回的物品名、分数、耗时及模型；确认只显示该局部结果框。导出 JSON，检查 `source: roi_model`、人工选择区域与模型预测框是两个不同字段。展示后台 `data/v2/regions/<request_id>/record.json` 的裁剪哈希和原始响应。若返回空结果或失败，展示对应提示并重试，不预设所有框选都成功。

双视图核验演示：仅对已获得该照片及裁剪上传授权的情况，选择“云端多模态”，勾选“本图裁剪可发送至云端”和默认开启的“前景分割双视图核验”。系统先识别紧裁剪，再以同一人工框作为 MobileSAM 的 box prompt 生成前景图；第二次视觉模型只观察前景和灰色上下文。展示返回 JSON 中 `verification.mask` 的掩码面积比例、模型与哈希，以及 `consensus` 的双视图关联矩阵、选中候选或待复核原因。若出现标签冲突、无交叉视图匹配、掩码面积异常、近似候选或预算耗尽，展示“待复核”状态：它保留原始候选而不把它伪装成已验证结果。该步骤额外产生一次云端调用，因此录屏时应明确其延迟与授权边界；没有授权或未配置 API 时，改演示本地框选识别和离线掩码证据，不伪造云端结论。

在获授权图片上执行 `python -m desklens.cli <图片相对路径> --cloud --enhanced --output data/enhanced-demo`，展示 open_inventory 的全图候选、局部补充、跨视图冲突和原始响应。用 `scripts.compare_inventory_runs` 读取已保存的原版/增强 record.json，生成对照页面；具体完整命令见 [增强报告](07-recognition-upgrade.md)。本机已有 `data/recognition-upgrade/comparison-002/report.html` 和 `comparison-003/report.html`，为私人数据，不随仓库提供。录屏应同时展示新增观察和残余重复，说明 18/5 是候选数而非准确率，保留正式指标为 null。

## 准备

按 README 安装依赖、下载 YOLO11n 和 MobileSAM。需要演示智谱时配置本机 .env，画面只展示模型 ID 和 Base URL。公开样图可从 Ultralytics 仓库的 ultralytics/assets/bus.jpg 下载，用其验证推理链路；拍摄真实工位图则先确认图像使用授权。

## 一　技术方案和历史

运行 `git log --reverse --oneline`，展示配置、几何、核验、审计、接口和评测的增量记录。打开 docs/01-plan.md，解释 PDF 要求与本轮新增模块的区别。

## 二　执行一次清点

打开 `http://127.0.0.1:8000/docs`，在 POST /api/scans 提交图片和工位名。先关闭 allow_cloud 展示 A 成功、B 跳过，确认掩码对应实例。随后明确开启 allow_cloud，展示两份独立清单、核验分差、坐标模式和错误码。公开样图实测示例见 results/v3-acceptance/public-smoke.json，上一回合的实例数不应预设为后续模型固定结果。

## 三　解释证据复核

打开真实请求的 verification.decisions。说明 supported、ambiguous、unsupported 和 low_quality 各自代表的证据状态。若当次所有实例均有支持，直接展示已保存的公开样图裁剪探针。其检测结果只验证裁剪模型确有执行。另用构造用例展示有意引入的虚构项、误过滤和重复目标歧义。

## 四　展示时序审计

按同一工位名上传两张不同时间的照片，先记录各自 run_id。调用 GET /api/audit，展示同一实例的位移、单位和 review_required。需要确认真实移除时使用 POST /api/audit，明确说明此决策来自人工复核。打开 GET /api/audits/{key}/graph，展示工位、快照、实例、事件及关联边。使用相同公开图验证时，预期只会得出相同观测结果。

## 五　展示评测与范围

运行 README 中构造集命令，展示 summary.csv，解释融合 F1 为 0.50 的召回成本。打开 benchmark-status.json，说明当前工位清单缺失。若拍摄与真值齐全，执行 benchmark 的 infer、replay、temporal 三条命令，展示报告的分组计数、可用率和错误案例。完成本地录制后将视频与仓库历史一同提交。
