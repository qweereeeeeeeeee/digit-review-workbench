# DeskLens：面向固定工位的双范式结构化清点与时序核验系统

## 自主选题 · 工位交班复点

评审入口：[项目说明与学习体会](docs/03-project.md) · [原件逐项验收](docs/13-rubric.md) · [运行演示](docs/04-demo.md)。

同一张照片中有哪些独立物品、在哪里、每类多少件？A 在本机用 YOLO、工位词表候选框和实例掩码完成清点。B 独立看图，按全图与分区的分类数量差选择区域重新观察。两条路线的框、分类计数、耗时、中间阶段和失败记录在服务首页并排展示。

```bash
python -m scripts.dual_inventory dataset/benchmark/desk/images/desk-photo-002.jpg --branch both --cloud
python -m scripts.dual_inventory dataset/benchmark/desk/images/desk-photo-003.jpg --branch both --cloud
python -m scripts.serve_reports --port 8769
# 浏览器打开 http://127.0.0.1:8769/
```

单独运行 A 用 `--branch A`，单独运行 B 用 `--branch B --cloud`。B 会发送该图片和局部裁剪，仅对已授权图片启用。每次运行生成唯一目录，包含规范化 JPEG、分支输出、原始观察及像素归属。首页“提交新照片”接受 JPEG、PNG、WebP，单图上限 10 MiB、1600 万像素。默认只运行本地 A；选择 B 或双分支需逐张勾选云端处理。完成后自动打开有框的结果页、分类计数和原始记录。上传记录存于 `data/recognition-upgrade/uploads`。首页的开发样本前后对比固定使用 `results/exam-run-index.json` 指定的运行。私人照片需自行准备；任何符合输入规范的工位照片均可替换。详见 [双方案现场验收](docs/11-dual-exam.md)。

DeskLens 通过同一张标准化照片运行两条独立的视觉路线。A 使用本地 YOLO11n 和 MobileSAM，B 调用具备图片输入能力的视觉 API。核验模块逐实例匹配并标记证据不足项，审计模块比较同一工位的前后快照。本项目自研的是几何归一化、证据门控和审计规则。YOLO 与 SAM 使用上游预训练权重。

### 复现逐实例对比

在安装 `requirements-ai.txt` 后运行 `python -m scripts.download_models`。A 用 YOLO11n、MobileSAM 和 YOLOE 本地权重清点，词表位于 `config/default.yaml` 的 `vocabulary`。对孔阵列可见的气垫梳，附加按梳头和长柄形状筛选的 SAM 掩码。使用 `python -m scripts.score_exam` 根据冻结的逐实例参考框重算两版 P/R/F1、匹配 ID 和 FP/FN 清单。需要索引中对应的本机私有运行目录。新提交的照片可以直接清点，计算该图有监督指标需要单独标注。

## 目录

```text
config/default.yaml      配置、阈值、类别别名与工位标定
desklens/               推理、几何、核验、业务、接口和评测
app/ static/            历史基线服务和展示页面
dataset/benchmark/desk/ 正式工位清单与图像协议
dataset/contracts/      确定性算法构造输入
results/                版本化验证产物
scripts/                下载权重、绘图和联通性测试
tests/                  自动化验证
docs/                   方案、开发解析、总结、录屏与验收
```

## 环境与权重

从仓库根目录执行。推荐 Python 3.11，使用 3.9 的项目环境执行自动化测试，公开样图真实推理使用 Intel macOS 上的 Python 3.12 环境。平台专用配置应在部署机器验证。

```bash
python -m venv .venv
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements-ai.txt -r requirements-eval.txt
python scripts/download_models.py
cp .env.example .env
# Windows PowerShell: Copy-Item .env.example .env
```

Intel macOS 若遇 OpenCV 源码编译，可安装预编译兼容依赖：

```bash
python -m pip install --only-binary=:all: -c constraints-macos-intel.txt -r requirements-ai.txt -r requirements-eval.txt
```

权重下载自 Ultralytics 上游发行资产，存入 models/。CPU 为默认可用路径。CUDA 用户根据设备与驱动安装匹配的 PyTorch，在 YAML 指定大模型权重和显存下限。显存足够时选择 GPU 策略；大权重缺失时记录小模型回退。当前每个子进程处理单张图片，批量命令对清单逐条执行。

## 配置

进程环境变量覆盖 .env，.env 覆盖 YAML 默认项。用 `DESKLENS__SECTION__FIELD` 覆盖 YAML 字段，用 `DESKLENS_CONFIG` 选择服务的 YAML 文件。密钥只填写到被 Git 忽略的 .env。

|项|含义|
|---|---|
|OPENAI_API_KEY / OPENAI_BASE_URL / OPENAI_MODEL|兼容 Chat Completions 的服务凭证、地址、模型|
|runtime.timeout_seconds / api_retries|每路工作进程截止时间及 API 尝试次数|
|alignment.min_semantic / min_box_iou / threshold|语义门槛、可用框的最低交集和关联门槛|
|verification.evidence_threshold / max_local_reviews|视觉证据门槛和单图复核预算|
|region.context_padding / semantic_threshold / spatial_threshold|局部前景上下文范围与双视图关联门槛|
|region.budget_seconds|框选局部核验的总时间预算；耗尽时保留原始候选并标记待复核|
|calibrations|以 station_id 为键的工位标定表，字段说明见技术方案|

已验证智谱 `glm-4.6v-flash` 接入。切换时同时指定兼容端点和可用的图片模型，再执行 `python -m scripts.smoke_api`。DeepSeek-V2 的可用视觉端点尚未提供或验收。调用本地 A 时无需 API 配置。启用云端选项表示允许把本次输入图片发送给已配置服务。

## 单图、接口与报告

```bash
python -m desklens.cli dataset/benchmark/desk/frame.jpg --station desk-01 --captured-at 2026-01-01T09:00:00+08:00 --output data/demo
python -m uvicorn desklens.api:app --host 127.0.0.1 --port 8000
```

单图命令追加 `--cloud` 才运行 B。已标定工位可用 `--observed-references frame-points.json` 传入与原标定点同顺序的归一化坐标，用于本帧漂移检查。退出码 0 表示得到成功或标识清楚的云端降级结果，1 表示推理失败且保留记录，2 表示输入无效。标准输出为 JSON，任务持久化到 `data/demo/<run_id>/record.json`，掩码与复核裁剪图位于同一目录。

服务交互入口为 `http://127.0.0.1:8000/docs`。在 `POST /api/scans` 上传 JPEG、PNG 或 WebP，填写 station、可选 captured_at 和 allow_cloud。成功任务返回 201；失败任务保留已完成分支并返回 503。用 `GET /api/scans/{key}/report` 导出原始记录。用 `GET /api/audit?before=...&after=...` 计算两次快照差异；人工确认未关联物品时提交 `POST /api/audit`，字段为 before、after、confirmed_added、confirmed_removed。用 `GET /api/audits/{key}/graph?edge_type=associated` 查询确定关联。

输出包含 `schema_version: "3.0"`、`run_id`、`branches.A.status`、`branches.B.status`、证据决策、坐标与警告。未开启 B 时其状态为 `skipped`。历史 `id`、`A`、`B` 字段仍兼容现有调用者。

无效图像检查 error.code 和 error.reason。模型不可用请核对权重路径与解释器中的 AI 依赖。429 会在剩余截止时间内遵循 Retry-After 或退避，持续限流时返回 `API_RATE_LIMIT`；超时与熔断分别返回 `API_TIMEOUT`、`INFERENCE_TIMEOUT` 或 `CIRCUIT_OPEN`。未获授权时保持云端关闭。

## 可复现评测

识别对照报告支持单物品查看：点击照片中的物品只显示其框，隐藏其他框；重叠处默认选较小框，并列出可切换候选。也可从下拉框或表格编号选择。点击空白处、按 Esc 或“显示全部”恢复，“隐藏全部”可查看干净照片。交互随 HTML 内嵌导出，离线可用，不重新调用模型。

报告支持**框选后立即识别**：点击“框选并识别”，在照片上拖出矩形，松开鼠标即提交局部推理，无需填写物品名或保存草稿。模型返回后自动显示名称、分数、耗时与模型来源，并只显示选中的局部预测框。默认本地 YOLO + SAM；选择“云端多模态”并勾选本图裁剪授权后，服务器只把框内裁剪送到已配置 API。局部结果不会重写原始全图预测或评测指标。

云端选项默认勾选“前景分割双视图核验”，它会额外运行一次 MobileSAM 框提示分割，并将带灰色背景的**扩展裁剪**再次交给同一视觉模型。两次候选先统一映射回原图坐标，再以语义相似度、IoU、选区相关度和一对一分配关联。标签冲突、无匹配、掩码面积异常、候选间隔不足或超出预算时状态为“待复核”；该状态不删除原始模型候选，也不宣称识别错误。关闭此项可降低耗时和云端调用次数。

框选识别需要后端，不能通过纯静态 http.server 或双击 HTML 运行。启动同源报告服务：

```bash
python -m scripts.serve_reports --port 8769
# 打开 http://127.0.0.1:8769/reports/comparison-003/report.html
```

`DESKLENS_REPORT_ROOT` 可更换报告目录，默认 `data/recognition-upgrade`；目录中的私人报告和图片不会随 Git 发布。需要先按下文对照命令生成对应报告。该服务仅供本机使用，保持绑定 127.0.0.1。

运行时保持启动终端打开，Ctrl+C 或关闭进程后页面将无法连接。`ERR_CONNECTION_REFUSED` 表示服务未监听对应端口，重新运行上面的命令；`404` 表示服务可达但报告路径不存在，先生成报告并核对 `DESKLENS_REPORT_ROOT`。可访问 `/api/health` 检查服务。启动脚本将工作目录切换至项目根，避免相对配置和报告目录随启动位置变化。

识别失败保留选区，点击“重试识别”或切换模型再重试；空结果明确提示未识别，不产生伪造名称。一个选区有多个候选时保留全部，优先显示覆盖裁剪中心、中心更近的实例，可从物品下拉框切换。这是显示排序规则，不保证选中的一定是目标。取消仅停止本页等待，已发出的服务端任务仍可能完成。

`POST /api/regions` 接收 multipart：`file` 为原图，`selection` 为 JSON 字符串，例如 `{"bbox":[0.25,0.2,0.75,0.8],"backend":"cloud","allow_cloud":true,"verify":true}`；可选 `image_sha256` 校验原图。bbox 为左上原点的归一化 xyxy。返回 `recognized`、`no_detection` 或 `failed`；字段包含人工选区、裁剪像素框及哈希、映射回原图的模型框、模型元数据、双视图 `consensus` 和耗时。配置复用现有 runtime 超时、重试和熔断；核验在 `region.budget_seconds` 内执行。

后端原始裁剪与记录保存在 `data/v2/regions/<request_id>/`。浏览器显示结果按图片哈希与运行面板隔离保存在 localStorage，可导出 `desklens-region-predictions.json`；换浏览器、端口或清理数据不会自动同步。`source: roi_model` 表示模型预测，`selection_source: human` 表示人工选区，`ground_truth_verified: false` 表示未经真值核验。旧版仅人工命名的标注不会迁移为模型预测。移除结果只改变当前浏览器视图，不删除后端推理证据。

可选多视图识别：CLI 同时传 `--cloud --enhanced`；`POST /api/scans` 同时传 `allow_cloud=true`、`enhanced=true`。会增加 API 调用次数。开放类别观察保存在 `open_inventory`，包括待复核及冲突项，候选数不是正确资产数。实现、真实对照和离线重放命令见 [识图增强报告](docs/07-recognition-upgrade.md)。

近义/上下位标签通过 `label_relations` 配置，仅在满足该关系的 `min_iou` 时参与实例关联；原始标签保留。`multiview.crop_visible_matching` 控制裁剪可见区域匹配。实测及四组冻结响应消融命令见 [匹配改进报告](docs/10-matching-improvement.md)。修改配置后须重启服务。

GitHub 对口项目、技能来源及本轮评分修正见 [研究与落地记录](docs/06-github-study.md)。检测评分协议为 `class_iou_max_cardinality_then_iou_v1`：同类别、IoU≥0.5，先最大化合格配对数，再最大化 IoU。它不是 COCO mAP。可用 `python -m scripts.verify_evaluation_matching --output data/matching-regression.json` 重现拥挤框反例。

```bash
python -m pytest -q
python -m desklens.evaluate dataset/contracts/cases.jsonl --output data/acceptance/contracts
python scripts/plot_metrics.py data/acceptance/contracts
python -m desklens.benchmark infer dataset/benchmark/desk/manifest.jsonl --output data/benchmark
python -m desklens.benchmark replay dataset/benchmark/desk/manifest.jsonl --predictions data/benchmark/predictions.jsonl --output data/benchmark-report
python -m desklens.benchmark temporal dataset/benchmark/desk/manifest.jsonl --predictions data/benchmark/predictions.jsonl --output data/benchmark-audit
```

双方案评测需明确授权后在 infer 加 `--allow-cloud`。推理冻结产生 predictions.jsonl，人工可针对该次 B 输出标注 hallucinated_ids 再回放。按 schema 准备真实清单见 dataset/benchmark/desk/README.md。报告包含 inventory.json、summary.csv、errors.json、temporal.json 和 provenance.json。缺少清单时退出 2，并写入 status.json，其中正式指标为 null。构造用例值和公开样图结果不进入工位指标。

沙盒中本机绑定端口、联网安装模型、调用 API 或推送远端可能需要授权。本地记录保留原始输出与脱敏配置，避免将私人图片、凭证和模型权重提交 Git。测试服务适用于已信任的本机操作。

## 提交

阶段提交保留在本地历史。若终端 GitHub 登录可用，保留完整提交图推送到独立分支：

```bash
git log --reverse --oneline
git push origin HEAD:refs/heads/desklens-stage2
```

docs/05-validation.md 汇总实际验收和缺口，docs/04-demo.md 提供录屏步骤。
