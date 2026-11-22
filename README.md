# DeskLens：面向工位资产时序盘点的跨模态双范式核验系统

FastAPI 服务提供双范式清点、证据后校验与时序审计。算法模块可以离线执行。当前完成算法构造样例评测，真实工位照片和多模态 API 配置由用户后续提供，真实视觉性能尚无结论。

## 目录

```text
config/default.yaml       参数与别名字典
.env.example              API 与环境变量配置模板
desklens/config.py        配置层
desklens/schema.py        实例与帧 schema
desklens/perception.py    YOLO/SAM、多模态封装与算力选择
desklens/runtime.py       子进程超时与熔断
desklens/algorithms.py    跨范式关联
desklens/temporal.py      时序关联
desklens/verification.py  生成清单证据门控
desklens/service.py       盘点与审计业务
desklens/api.py           V2 HTTP 服务
desklens/cli.py           单图离线推理
desklens/evaluate.py      固定集评测与消融
desklens/analysis.py      曲线、混淆与时序统计
desklens/metrics.py       指标公式实现
dataset/benchmark/desk/   真实图片预留目录
dataset/contracts/       明确标识的算法构造样例
results/contracts/       实际运行的构造样例结果
scripts/                  下载、构造样例与绘图
tests/                    接口、算法、超时测试
app/ static/              第一版基础演示服务
docs/                     六份交付文档
```

## CPU 安装

推荐 Python 3.11。本次算法与接口实际验证环境为 Python 3.9。项目根目录运行以下命令。

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell 使用 .venv\Scripts\Activate.ps1
python -m pip install -r requirements-ai.txt -r requirements-eval.txt
cp .env.example .env
# Windows 使用 Copy-Item .env.example .env
python scripts/download_models.py
```

Intel macOS 如果遇到 OpenCV 源码构建，可使用预编译依赖：

```bash
python -m pip install --only-binary=:all: -c constraints-macos-intel.txt -r requirements-ai.txt
```

脚本从 Ultralytics 官方 assets release 下载 yolo11n.pt 和 mobile_sam.pt 到 models/。模型权重不纳入 Git。CPU 路径使用小模型和配置的 cpu_resolution。若只验证算法，安装 requirements-eval.txt 即可。

## GPU 安装

先根据 PyTorch 官方安装选择器安装与本机 CUDA 匹配的 torch，再安装上述依赖。配置 runtime.gpu_yolo_model 可指向已下载的可信 YOLO11s 权重。检测到 CUDA 且空闲显存达到 gpu_memory_gb 时使用 GPU 分辨率，若大模型权重缺失则使用小模型并在元数据中记录。SAM 单图逐实例分割，批大小固定为 1。

## 配置

YAML 管理权重、阈值、超时、分辨率、显存门槛、重试次数。环境变量覆盖格式为 DESKLENS__SECTION__FIELD，数值以 JSON 解析。API 凭证从 ./.env 读取 OPENAI_API_KEY、OPENAI_BASE_URL、OPENAI_MODEL。模型需支持 Chat Completions 图片输入。密钥不会写入配置快照或结果文件。

别名字典适用于固定领域。增加词汇后重新执行消融，避免把测试集答案用于调参。所有 bbox 使用相对图像宽高归一化的 xyxy，输入为标准化的同一张 JPEG。

## 服务与接口

```bash
python -m uvicorn desklens.api:app --host 127.0.0.1 --port 8000
```

使用浏览器访问服务的 /docs 交互页面。保持单 worker。基础网页演示仍可通过 `python -m uvicorn app.main:app --port 8001` 启动，V2 算法演示使用端口 8000 的 OpenAPI。

```bash
curl -X POST http://127.0.0.1:8000/api/scans -F "file=@dataset/benchmark/desk/frame.jpg" -F "station=desk-01" -F "allow_cloud=true"
curl http://127.0.0.1:8000/api/scans/RECORD_ID/report
curl "http://127.0.0.1:8000/api/audit?before=BEFORE_ID&after=AFTER_ID"
```

allow_cloud=true 允许将标准化图片发送到配置的 API。默认 false 仅运行 A。失败任务保留错误码和已有分支结果，云端降级输出标记 cloud_fallback。当前服务定位于本机考核，尚无多租户鉴权。

独立推理命令如下。

```bash
python -m desklens.cli dataset/benchmark/desk/frame.jpg --station desk-01 --cloud
```

## 批量评测

```bash
python -m pytest -q
python scripts/build_contract_cases.py
python -m desklens.evaluate dataset/contracts/cases.jsonl --output results/contracts
python scripts/plot_metrics.py results/contracts
```

构造样例实际运行结果仅验证算法链路。真实照片和人工标注的协议见 dataset/benchmark/desk/README.md。准备 manifest 后执行以下命令。

```bash
python -m desklens.evaluate dataset/benchmark/desk/manifest.jsonl --infer --output results/real
```

首次推理会保存 inferred.jsonl 和各任务记录。人工针对 B 输出实例标注 hallucinated_ids 后，使用回放命令计算指标。

```bash
python -m desklens.evaluate results/real/inferred.jsonl --output results/real-reviewed
python scripts/plot_metrics.py results/real-reviewed
```

曲线图标题根据原始数据来源区分构造样例与标注预测评测。summary.csv 为微平均结果，full.json 保存逐样本矩阵与证据判断，temporal.json 保存时序消融，confusion.json 保存标签混淆，provenance.json 保存输入哈希、代码提交和完整配置。无定义的指标为 null。真实 API 即使输入固定也可能具有随机性，需保留原始响应以进行确定性回放。

## Git 版本与推送

已有提交保留，迭代提交遵循配置→对齐→时序→核验→感知→评测→API→修正与文档顺序。每次对应命令验证后提交，使用 git log --reverse --oneline 查看实际历史。配置本人的 user.name 和 user.email 用于后续提交。

远端已配置为指定 GitHub 仓库，普通推送需要终端 GitHub 登录。仓库中已有另一项目，使用独立分支推送全部原始历史。

```bash
git remote -v
git log --reverse --oneline
git push origin HEAD:refs/heads/desklens-stage2
```

保留 .git，不执行历史重建、压缩或改写日期。当前连接器无法上传原始 Git 对象，本机尚缺可用 Git 登录，因此尚未完成上述原样推送。

## 阅读顺序

docs/01-plan.md 给出形式化方案；docs/02-walkthrough.md 包含逐层源码及解释；docs/03-project.md 分析实际结果；docs/04-demo.md 给出演示步骤；docs/05-validation.md 给出验收记录与未验证项。
