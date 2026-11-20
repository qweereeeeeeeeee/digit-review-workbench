# DeskLens · 桌面物品清点与证据问答

自主组织实现的后端 + AI 学习项目：YOLO 检测、SAM 框提示分割、SQLite 历史记录、大模型证据问答、清点对比与 JSON 导出。不包含参考项目源码。使用上游库和预训练权重，不宣称模型为自主训练。

## 环境与安装

推荐 Python 3.11，CPU 可运行，SAM 在 CPU 上较慢。建议至少 8GB 内存，实际用量取决于图像和设备。终端进入本仓库根目录：

```bash
python3.11 -m venv .venv
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements-ai.txt
cp .env.example .env
# Windows: Copy-Item .env.example .env
python scripts/download_models.py
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

打开 http://127.0.0.1:8000；接口文档 http://127.0.0.1:8000/docs 。仅启动一个 worker，避免模型重复占用内存。命令需在仓库根目录执行。

下载脚本从 Ultralytics 官方 assets v8.3.0 release 下载 `yolo11n.pt` 和 `mobile_sam.pt` 到 models/。失败可从该 release 手动下载同名文件；只加载可信权重。GPU 用户按 PyTorch 官方指引安装匹配设备的 torch，然后配置 DEVICE；默认 cpu 最易复现。YOLO 模型支持 COCO 类别，不保证识别所有文具。

## 大模型配置

编辑 .env：

```dotenv
VISION_MODE=real
OPENAI_API_KEY=你的密钥
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_MODEL=你的账号可用的聊天模型名称
```

模型必须支持图片输入和 Chat Completions。多模态分支要求模型返回合法 JSON，否则明确报错；不支持图片的纯文本模型只能做证据问答。兼容服务需自行填写提供商的 base URL 和模型 ID。配置后重启。证据问答只发送检测证据和对话文字。独立多模态清点则在点击按钮后发送标准化输入 JPEG，同一 JPEG 也用于 YOLO，保证两种方案输入一致。问答基于结构化检测结果，不能回答未检测到的细节。未配置时返回明确标识的 local-summary，不算大模型演示。调用可能产生提供商费用。

## 不下载模型的接口验证

```bash
python -m pip install -r requirements-dev.txt
VISION_MODE=fixture python -m uvicorn app.main:app --port 8000
python -m pytest -q
```

Windows 可先执行 `$env:VISION_MODE="fixture"`，再启动服务。fixture 对任何有效图片返回固定杯子框，并标注测试模式；不是实际推理，不能用于证明 AI 效果。正式录屏必须使用 real 和有效大模型配置。

## 目录

```text
app/                 main.py 接口，vision.py 视觉，chat.py 问答，store.py 存储
static/index.html    完整演示页面
scripts/             模型下载
models/              本地权重，不入 Git
data/                本地记录与结果图片，不入 Git
tests/               无模型接口与 SDK 契约测试
docs/                方案、分步教程、项目说明、录屏与交付核对
requirements*.txt    基础、AI、测试依赖
.env.example         可公开的配置模板
```

## 接口

|方法|路径|用途|
|---|---|---|
|GET|/api/health|当前模式与配置状态|
|POST|/api/scans|multipart：file、segment、confidence|
|GET|/api/scans|最近 50 条记录|
|GET|/api/scans/{id}/image|检测/分割结果图|
|GET|/api/scans/{id}/report|下载 JSON|
|POST|/api/scans/{id}/chat|question、history（最多 10 条）|
|POST|/api/scans/{id}/multimodal|发送同图给多模态模型并持久化对比结果|
|GET|/api/compare?before=ID&after=ID|类别数量差值|

上传限制：10MB、1600 万像素，推理前最长边缩小到 1600。所有框与面积相对缩放后的图片。接口没有用户鉴权，定位为本机考核演示，不应直接暴露公网。数据默认保存在 data/，请自行清理私人图片。

## 排错

- 503：查看终端 traceback，检查 AI 依赖、模型权重路径；不会自动改用假数据。
- 502：检查 API key、模型 ID、base URL、网络和额度。
- 检测不到：换清晰照片，使用杯子、瓶子、书、鼠标、键盘等 COCO 类别，调整阈值；不要承诺任意物品可识别。
- SAM 慢：先只检测，再启用分割；CPU 上等待。首次加载较慢。
- torch 安装失败：确认 Python/CPU 架构，按官方安装指南选择包。
- 端口占用：修改 --port；不需要修改网页接口路径。

## Git 与远端仓库

本目录已在实现过程中按阶段真实提交。查看 `git log --oneline --reverse`，保留 .git，不要重新初始化或合并成一次提交。当前使用系统默认提交身份；后续开发前配置你自己的 `git config user.name` 和 `git config user.email`，不要伪造过去的作者或日期。

在 GitHub/Gitee 创建空仓库，然后：

```bash
git remote add origin <你的远端仓库URL>
git push -u origin main
```

这会上传已有的多个提交，历史仍然真实；若考核要求开发期间持续推送，后续每完成一个实际改动就测试、commit、push，不能追溯伪造推送时间。

```bash
python -m pytest -q
git diff
git add app/vision.py docs/03-project.md
git commit -m "feat: describe your actual change"
git push
```

不要执行空提交来凑数，不上传 .env、密钥、私人图片和大权重。完整分步讲解见 docs/02-walkthrough.md，项目说明见 docs/03-project.md，录屏见 docs/04-demo.md。

## 参考与使用边界

- https://docs.ultralytics.com/models/yolo11/
- https://docs.ultralytics.com/models/sam/（SAM 只分割，不自行识别类别）
- https://github.com/openai/openai-python
- https://fastapi.tiangolo.com/

引用的是库 API 文档。Ultralytics 库与模型有自己的许可要求，发布时遵循其许可；本仓库不重新授权上游模型。
