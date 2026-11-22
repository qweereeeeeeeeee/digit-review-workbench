# GitHub 对口项目研究与本轮落地记录

## 范围和现状

本轮从本地 `fd495f7` 继续，保留原有历史。GitHub 连接器已确认当前账号对 `qweereeeeeeeeee/digit-review-workbench` 有 push/admin 权限；连接器授权不等于本机 Git 已获得凭证。原仓库 main 是另一项目，不能用 DeskLens 覆盖它。

研究目标是补强双范式核验和可复现评测。当前没有固定工位图像和人工标注，本轮不运行新模型、不调用云端图像 API，不产生正式工位性能指标。结果类型为 `contract_fixture`。

## 对口项目与采用决定

|项目|已阅读内容|与 DeskLens 的关系|本轮决定|
|---|---|---|---|
|[Grounded-SAM-2](https://github.com/IDEA-Research/Grounded-SAM-2)|README 的检测、分割、跟踪流程及安装条件，根 LICENSE|开放词汇检测可为固定类别 YOLO 的盲区提供独立类别证据|保留为未来可选局部复核后端；本机 Intel macOS 的已验收环境不直接替换为推荐 CUDA 环境|
|[TrackEval](https://github.com/JonathonLuiten/TrackEval)|`trackeval/metrics/clear.py` 与 MIT LICENSE|分别处理候选相似度、有效匹配、TP/FP/FN、身份切换，提示应显式定义每种指标的分配目标|借鉴评分器职责分离；不声称本项目实现 CLEAR、MOTA、IDF1 或 HOTA|
|[Supervision](https://github.com/roboflow/supervision)|官方 benchmark 文档、mAP 说明和 MIT LICENSE|提供标准检测数据结构、mAP 和混淆分析|作为未来独立评测交叉检查工具；本轮不新增运行依赖，不把固定阈值 F1 称为 COCO mAP|
|[Hugging Face Skills](https://github.com/huggingface/skills)|技能目录、papers 技能全文、datasets 技能全文|论文与项目来源查证、公开数据集元数据探索|安装 papers；datasets 未安装，私人数据和会话上传不属于本项目研究范围|

Grounded-SAM-2 根目录采用 Apache-2.0；模型、子模块和下载权重的许可需要分别检查。TrackEval 和 Supervision 根许可为 MIT。本轮没有复制这些项目的实现源码，没有引入它们作为依赖，因此不把它们标为本轮已集成能力。第三方基础模型和 SciPy 仍按原项目来源使用。

## 来源固定与技能检查

以下是研究时记录的 Git 对象，blob SHA 是文件对象标识，不是模型权重哈希：

|来源|对象|
|---|---|
|TrackEval 阅读版本|commit `12c8791b303e0a0b50f753af204249e622d0281a`|
|TrackEval `trackeval/metrics/clear.py`|blob `8b5e291fc0c5375efa8b548c3ad81bad73865b1c`|
|Grounded-SAM-2 README|blob `8e00ae6bc29a68ee27cce7900e5bce0959011dc0`|
|Supervision LICENSE.md|blob `ab7110e8f2f73a80097d40f3b6ba6da6ce3d942f`|
|Hugging Face 技能固定版本|commit `5291c2b9365e06b175dc04817610c778623f4836`|
|`skills/huggingface-papers/SKILL.md`|blob `e65fc90acabc30208883238ec89a27c4cdc1b57e`|

技能经官方 skill-installer 下载到非发现目录，再按 check-skills 检查。该包仅含一份 SKILL.md，完整阅读并验证本地 Git blob 哈希与连接器返回值一致。结论 PASS：无脚本、无自动执行、无本地数据上传指令；公开读取指向 Hugging Face/arXiv。文档有需要凭证的作者认领、索引、链接修改示例，这些写操作须另有明确任务授权，本轮未执行。检查不构成对未来版本或外部页面的保证。技能已安装到用户 Codex 技能目录，下轮对话可用。

可用官方安装器复现下载，固定上述 ref，目标名为 huggingface-papers；若已安装则不要覆盖不同版本。默认安装位置由 Codex 环境管理，不属于项目运行依赖，也不需要第三方部署者安装。

## 发现并修正的评测问题

旧 `metrics.detection` 调用业务函数 `algorithms.assign`。后者以总关联分数最大为目标，适合证据关联，却不能保证统计最大数量的合格 TP。一个由真实数值框构造的链式重叠案例中，3 个合格配对的 IoU 约各为 0.538，但 2 个完全重叠配对之和为 2，旧算法选后者，产生 TP=2、FP=1、FN=1。

新 `metrics.evaluation_assignment` 定义冻结的评分协议：先最大化同类别且 IoU≥0.5 的匹配数量，在数量相同的情况下最大化总 IoU。设 `K=min(N_pred,N_truth)`，有效边收益为 `K+1+IoU`，无效边为 -1，每个预测另有零收益拒配列。IoU 总和最大差不超过 K，因此多一个合格匹配的收益严格高于任何 IoU 总和差。每个真值和预测最多使用一次。

该规则是 DeskLens 的固定阈值一对一评分定义，不是 TrackEval CLEAR 的移植，也不等同于按置信度排序的 COCO AP。对应协议 ID 为 `class_iou_max_cardinality_then_iou_v1`，写入评测 provenance。业务 `align` 和时序 `audit` 的阈值、拒配和歧义逻辑不变；时序评测中预测框到人工真值的映射会使用新的评分规则。

`analysis.confusion` 同步使用最大配对数规则，但它故意不先限制同类别，以便显示类别混淆；其对角元素不能在拥挤跨类别场景下代替检测 TP。必须从 detection 输出读取正式 TP/FP/FN。

## 验证及可复现命令

从仓库根目录、已安装开发依赖的环境执行：

```bash
python -m pytest -q
python -m scripts.verify_evaluation_matching --output data/github-study/matching-regression.json
python -m desklens.evaluate dataset/contracts/cases.jsonl --output data/github-study/contracts
```

三条命令成功均退出 0。回归脚本输出包含完整框、IoU 矩阵、构造输入 SHA-256、Git SHA、旧 TP 和新评分结果，且显式记录 `inference_executed=false`。没有模型加载、联网或图片输入。评测输出 `summary.csv`、逐变体 JSON、混淆、阈值曲线、时序结果和 provenance。

本轮自动化测试为 31 项通过。新增 5 项覆盖：三目标拥挤反例、100 个固定随机矩阵与穷举最优解比较、阈值边界及缺框/异类、空集合、非法数值。反例修正为 TP=3、FP=0、FN=0。原 6 个构造样本的汇总不变：A F1=0.9091，B F1=0.9231，融合 F1=0.5000。融合召回不足仍被保留，没有借评分修正包装算法增益。

已保存的本轮证据位于 `results/github-study/`。历史 `results/v3-acceptance/` 原样保留；比较历史报告时应使用同一协议重放原始预测，不能混合评分版本。

## 下一阶段条件

1. 收集固定机位工位照片、人工实例框/类别和时序身份标注，按既有 manifest 协议封存后再运行正式对比。
2. 在具备合适算力和权重许可的独立环境验证开放词汇检测，把候选类别、裁剪输入和原始响应纳入局部复核 provenance；保持 B 原始清点独立于 A。
3. 如增加 COCO mAP 或 TrackEval 指标，写独立格式适配器、固定依赖版本并用官方测试验证；报告名称和分母必须与所用实现一致。

以上为后续工作条件和设计，不表示相应模型已接入或相关性能已验证。
