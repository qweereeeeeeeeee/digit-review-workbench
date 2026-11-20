# 验证记录与剩余验收

验证日期：2026-11-20（用户时区 Asia/Shanghai）。

## 已执行

- 独立虚拟环境安装 requirements-dev.txt 成功。测试宿主 Python 3.9，README 推荐新环境 Python 3.11；尚未在 3.11 重新验证。
- `python -m pytest -q`：8 passed，最近一次 1.74 秒。
- 覆盖上传、JSON 报告、图片返回、SQLite 重开读取、类别差值、输入拒绝、推理失败不产生假结果、SDK 参数、多模态图片请求和输出结构验证、结果持久化。
- Python compileall 通过；因系统默认缓存目录不可写，验证时使用临时 PYTHONPYCACHEPREFIX，不涉及源码语法错误。
- Node VM 编译内嵌浏览器 JavaScript 通过，未执行实际浏览器交互或视觉截图验收。
- git diff --check 通过。

## 未执行，不应宣称已通过

- requirements-ai.txt 中大型推理依赖安装与真实权重下载。
- YOLO 与 MobileSAM 真正推理、设备兼容性、耗时及准确性。
- 真实 API 密钥下的文本与图片模型请求。测试以 mock 检查契约，不能证明提供商兼容。
- 用户环境中的浏览器端到端录屏。
- 远端 GitHub/Gitee 仓库创建与推送：未提供目标仓库 URL。

## 最终验收方法

按 README 安装完整 AI 依赖并下载权重；用自己的照片启动 real 模式。分别检查检测框、SAM 掩码、同图多模态清单、证据问答、两次清点差异、下载 JSON。用 docs/04-demo.md 录制视频，在 docs/03-project.md 填写亲身观察和学习感悟；最后推送并核对远端多次提交历史。

注意：fixture 是固定测试数据，绝不能当作真实检测效果交付。多模态类别匹配只使用相同的英文标签，词汇差异和模型误差需人工解释。
