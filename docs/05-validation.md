# 验证与验收记录

验证日期为 2026-11-21，时区 Asia/Shanghai。

## 实际执行

Python 3.9 虚拟环境安装 requirements-dev.txt 和 matplotlib 成功。`python -m pytest -q` 最近结果为 18 passed，耗时 2.86 秒。构造样例生成脚本、批量评测和曲线绘图脚本均已执行，结果保存在 results/contracts。

|验证范围|用例与结果|
|---|---|
|基础 API|上传、记录重开、图片、导出、数量差值，均通过|
|输入错误|损坏图像、超长文件、非法阈值、缺失记录，均通过|
|问答契约|system 角色注入拒绝、SDK 请求证据、无配置本地清单，均通过|
|多模态契约|图片 Base64、结构校验、负数拒绝、记录持久化，均通过|
|跨范式算法|别名匹配、无关项拒配、重复实例歧义，均通过|
|后校验|低置信证据被过滤、空输入指标为 null，均通过|
|时序|稳定实例关联及逆序时间拒绝，通过|
|鲁棒性|进程超时后终止、下一请求命中熔断，通过|
|V2 API|健康、标准不存在错误、非法图片 400，通过|
|消融口径|算法别名消融不改变评分词表，通过|

## 算法构造集

固定清单位于 dataset/contracts/cases.jsonl，六类各一个案例。数据是人为构造的实例与真值，包含 normal、occlusion、small_object、similar_objects、empty、hallucination_induction。没有经过 YOLO/SAM 或大模型推理，metadata.source 明确记录 constructed_algorithm_fixture，推理时延为 null。

|变体|方案|TP|FP|FN|P|R|F1|
|---|---|---:|---:|---:|---:|---:|---:|
|full|A|5|0|1|1|0.8333|0.9091|
|full|B|6|1|0|0.8571|1|0.9231|
|full|fusion|2|0|4|1|0.3333|0.5|
|no_aliases|fusion|0|0|6|null|0|0|
|no_spatial|fusion|2|0|4|1|0.3333|0.5|
|no_rejection|fusion|2|0|4|1|0.3333|0.5|

消融中的 A/B 评分保持一致。时序五个简化 ID 对全部匹配正确，各特征消融均为 1，样本缺少复杂变化，无法支持融合增益结论。完整过滤中单个虚构实例被识别，但真实实例被过滤的现象也存在。逐样本原始指标、混淆对和匹配矩阵见 full.json 与 confusion.json，完整微平均附表见 summary.csv。

## 智谱接入

用户已提供智谱 BigModel 密钥，保存于被 Git 忽略的 .env。配置模型 glm-4.6v-flash，官方 Base URL 为 https://open.bigmodel.cn/api/paas/v4 。对程序生成空白 JPEG 的请求连续收到 HTTP 429，服务端错误码 1305，消息为“该模型当前访问量过大，请您稍后再试”。最近记录耗时为 8.551151775 秒，包含失败重试，不属于成功推理时延。

完整安全诊断结果保存于 results/api-smoke/result.json，仅保存模型错误码、来源和耗时，不包含密钥。尚未获得成功的图片推理响应。该问题由服务端当前负载造成，连接已到达官方端点。

## 真实视觉评测缺口

用户确认暂无固定工位照片集，已预留 dataset/benchmark/desk。当前真实图像数为 0，人工实例框与掩码标注数为 0。因此尚无可报告的真实视觉 Precision、Recall、F1、框/掩码 IoU、幻觉检出率或时序准确率。

YOLO/SAM 权重实际运行、GPU 显存策略、Windows/Linux 部署和浏览器完整录屏尚未验证。API 限流与解析失败重试已实现，完整错误注入覆盖仍需扩大。掩码 IoU、动态 batch 调度及跨视角配准尚未实现。现有掩码描述和字符语义策略需要真实数据检验。

## 人工复核要求

收集照片后，人工确认实例类别、框、遮挡与是否真实存在；对 B 输出逐 ID 标记幻觉；跨时间确认身份对应，保留无法确认的情况。检查标注与预测的坐标均属于同一标准化图像。以工位划分调参集与测试集，固定阈值后运行测试集。录屏必须准确标注真实推理、构造样例和失败请求的来源。

## 增量提交与验证方式

|提交信息|范围|阶段验证|
|---|---|---|
|feat(config): add validated YAML environment settings and instance schema|配置/schema|加载配置输出合法阈值|
|feat(alignment): add semantic spatial assignment and ambiguity rejection|对齐|空集与关联用例|
|feat(temporal): associate station instances with shape semantic and position cues|时序|时间顺序与稳定关联|
|feat(verification): gate generated inventory with independent evidence and metrics|门控/指标|低置信、歧义、空集|
|feat(perception): add isolated YOLO SAM and multimodal workers with deadlines|感知/runtime|导入与 CPU 策略|
|feat(evaluation): add reproducible fixture ablations metrics and provenance|评测|六案例执行与原始结果|
|feat(api): expose persistent dual inventory and temporal audit workflows|业务/API|端到端输入和错误契约|
|fix(evaluation): freeze scoring ontology across ablations and configure model selection|消融评分/选模|重新评测与测试|
|fix(integration): preserve batch inference evidence and support provider JSON configuration|输出与集成|18项测试、批量和绘图|

原有 7 个提交仍存在，新提交按功能实现与验证持续追加。原始 Git 远端推送仍需要本机 GitHub 登录凭据，命令在 README 中给出。

## 2026-11-22 补充验证

在 Intel macOS 13.7.8 机器下载并实际加载 YOLO11n 和 MobileSAM 权重。使用已可用的 Python 3.12.14 视觉环境（torch 2.2.2、Ultralytics 8.3.40），在 Ultralytics 的公开 bus.jpg 上验证了 5 个检测实例及 5 张掩码。V2 上传返回 201，报告下载返回 200。

使用该次传统推理保存的同一标准化 JPEG 调用智谱 glm-4.6v-flash。修复了生成实例整数 ID 和 0–1000 相对坐标的解析兼容性后，智谱返回 5 个实例，均获得传统视觉分支的证据支持。核验原始数据见 results/public-smoke/result.json。此次在两套已可用的运行环境中验证各分支及融合结果。该图片没有此次采集的工位标签，无法据此计算真实工位效果指标。项目独立虚拟环境的锁定依赖仍在下载验证。

空白图连通性测试也已成功，耗时 4.65 秒。旧记录中的 429 为当时的限流记录。当前自动化测试为 20 项通过。
