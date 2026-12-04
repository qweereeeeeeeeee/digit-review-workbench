# 拾物台 · 校园失物招领照片检索

失主说“我丢了一把粉色、有手柄的梳子”。值班员上传一组招领照片，系统给出候选物品所在的照片、位置框和可见依据。模糊描述可能对应多件物品，最后由值班员看图核实。方案 A 用本地检测、分割和颜色筛选，方案 B 让智谱视觉模型直接读同一张照片和同一条描述。两路独立排名。

## 评审入口

启动下方服务后，在首页选择照片，点击“提交并识别”。可选 A 与 B 同图对照，也可展开“按失物描述查找”。包内的「双方案实测.html」用于离线查看历史结果。源码内的正式文档依次为[技术方案](docs/01-plan.md)、[实现解析](docs/02-walkthrough.md)、[项目说明与学习总结](docs/03-project.md)、[演示操作](docs/04-demo.md)、[验收记录](docs/05-validation.md)。[逐次推理元数据与标注](results/lost-found-audit.json)支持离线复算。

## 环境与启动

在源码根目录执行以下命令。已实测 Intel macOS、Python 3.9.6、PyTorch 2.2.2 CPU。Windows 和 Linux 提供同一 Python 入口，本轮未做这两种系统的整机验收。

~~~bash
python -m venv .venv
source .venv/bin/activate
# Windows PowerShell 使用 .venv\Scripts\Activate.ps1
python -m pip install -r requirements-ai.txt -r requirements-eval.txt
python scripts/download_models.py
python -m scripts.serve_reports --port 8769
~~~

Intel Mac / Python 3.9 安装依赖时可替换为以下实测版本约束。CUDA 设备先安装与驱动匹配的 PyTorch 和 torchvision，再安装项目依赖。YOLO 和 SAM 在剩余显存达到配置门槛时走 GPU，补充词表检测当前走 CPU。

~~~bash
python -m pip install --only-binary=:all: -c constraints-macos-intel.txt -r requirements-ai.txt -r requirements-eval.txt
~~~

浏览器打开 http://127.0.0.1:8769/ 。选择 1–6 张 JPEG、PNG 或 WebP，再输入描述，每张最大 10 MiB、1600 万像素。公开样图在 dataset/lost_found/coffee.png 。首页的“查看已运行的公开样例”显示本地真实输出，点击框可单独查看候选。服务文档在 /docs ，冻结的双方案实验在 /evaluation 。

## 接入视觉 API

本地方案 A 可独立使用。启用 B 时将 .env.template 复制为 .env 并填写 OPENAI_API_KEY。模板给出智谱兼容端点；OPENAI_MODEL 选择账户已开通的视觉模型。要对齐交付实测，使用 glm-4.6v。修改模型后重新启动服务。页面逐次确认发送本批照片与描述。

~~~bash
cp .env.template .env
# Windows PowerShell 使用 Copy-Item .env.template .env
~~~

config/default.yaml 管理权重、分辨率、超时和重试次数。DESKLENS__RUNTIME__TIMEOUT_SECONDS 等环境变量可以覆盖运行参数。config/lost-found.yaml 定义本地类别、颜色别名及颜色像素比例门槛。 models/ 存放本地三份权重，交付 ZIP 已附，Git 克隆版运行下载脚本从上游获取并校验。模型来源与摘要见 [模型清单](docs/model-sources.md)。

## 三种操作

~~~bash
# 单张新图，本地实时推理
python -m scripts.lost_found 咖啡杯 dataset/lost_found/coffee.png
# 同一张公开样图上传到运行中的本地服务，返回含框的 HTML
curl -F "files=@dataset/lost_found/coffee.png" -F "query=咖啡杯" -F "mode=A" http://127.0.0.1:8769/api/lost-found
# 无需图片、模型或密钥，按归档的候选框再次计算指标
python -m scripts.audit_lost_found --replay
python -m pytest -q
~~~

多图检索在 CLI 的描述后依次传入照片路径。用 --branch both --cloud 启用双路。成功后在 data/recognition-upgrade/search 下生成独立运行目录。record.json 是排名与框，各照片子目录的 A/raw.json 或 B/raw.json 是分支输出。损坏图片先查看输入错误码；API_CONNECTION 检查网络，API_AUTH_FAILED 检查账户配置，API_RATE_LIMIT 等待退避，API_PARSE_FAILED 表示响应未通过 schema。任何一张处理失败都会影响整组结论。

两张已授权的原图保存在原开发机。需要重新跑整组真实推理时，把匹配固定哈希的原图放回 dataset/benchmark/desk/images/desk-photo-002.jpg 和 desk-photo-003.jpg。先后执行以下命令，独立保存新实验。

~~~bash
python -m scripts.eval_lost_found --cloud --output results/retest.json
python -m scripts.audit_lost_found --source results/retest.json --output results/retest-audit.json
~~~

## 目录与历史

~~~text
desklens/                  本地感知、API 调用、检索、页面
config/                    模型调度与描述词表
dataset/lost_found/        固定查询、公开试用照片与来源
dataset/benchmark/desk/    固定实例标注与原图存放约定
results/                   模型预测、评测和消融结果
scripts/                   服务、推理、评测与权重下载入口
tests/                     模块与接口回归测试
docs/                      考核文档与早期实验记录
~~~

交付包的 history.bundle 保存当前主干及其祖先提交。在解压目录运行以下命令可恢复仓库。直接解压源码也可以启动。早期全品类盘点、时序审计及瓶装物资实验保留在历史和旧服务中，当前选题的成绩都来自失物检索任务。

~~~bash
git clone -b main history.bundle restored
git -C restored log --oneline
git -C restored remote set-url origin https://github.com/qweereeeeeeeeee/digit-review-workbench.git
git -C restored push origin HEAD:refs/heads/desklens-stage2
git -C restored ls-remote origin refs/heads/desklens-stage2
~~~
