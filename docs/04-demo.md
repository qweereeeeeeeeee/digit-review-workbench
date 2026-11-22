# 标准化演示脚本

## 准备

从 README 创建虚拟环境，安装依赖，复制 .env.example 为 .env，下载可信权重。真实图片放入 dataset/benchmark/desk。API 配置检查只展示模型名称与 Base URL。使用 desklens.api:app 启动 V2，浏览器打开 /docs。

## 一、工程与基础盘点

展示 git log --reverse --oneline，解释原始阶段及迭代提交。上传图像，设置 station，运行 A 清点。展示返回实例的 bbox、confidence、shape、mask_path，以及保存目录里的掩码 PNG。预期为 completed；若权重缺失则展示 failed 与标准错误码，按日志修复后重试。

## 二、双范式量化核验

同图启用 allow_cloud，展示 A 与 B 的独立实例列表和各自元数据。展示 verification.alignment.matrix 与 semantic_matrix、匹配分数、分差和 unmatched 列表。指出模型间一致性与人工标注准确率各自的含义。

## 三、生成幻觉过滤

在有人工标注的真实图上展示 B 原始清单、后校验 decisions、accepted。展示样本幻觉检出率与 false_filter_rate。真实样本尚缺时，使用 dataset/contracts/cases.jsonl 的 hallucination_induction 展示算法行为，画面明确说明构造案例。预期 keyboard 被排除，杯子保留。

## 四、时序审计

同一工位上传两个时刻的照片，用两个 record ID 调用 /api/audit。展示 before_id、after_id、事件、distance、association_score 和 margin。移动、遮挡及相似物体可能产生 uncertain 或候选事件，说明复核依据。

## 五、批量评测与负结果

运行 `python -m desklens.evaluate dataset/contracts/cases.jsonl --output results/contracts`，再运行绘图脚本。展示 summary.csv、threshold_curve.png、temporal.json 和 provenance.json。构造集完整过滤方案的 F1 为 0.5，B 为约 0.9231，重点解释召回损失。演示关闭别名等消融，不承诺单调提升。

## 六、代码讲解与验收

打开 algorithms.py 的 assign、temporal.py 的 audit、verification.py 的 verify，分别讲解拒配、特征融合和证据过滤。运行 pytest 展示测试通过。最后展示 docs/05-validation.md 中真实照片评测缺口和已验证边界。将录制视频与仓库链接一起提交。
