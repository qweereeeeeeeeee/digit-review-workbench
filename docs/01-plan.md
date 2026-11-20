# DeskLens 实施方案

方向：桌面物品清点，拓展证据问答、分割展示和前后清点对比。

数据流：浏览器 → FastAPI 上传校验 → YOLO 检测 → 可选 SAM 框提示分割 → SQLite 保存 → 清单/对比/问答 API → 页面。

模块：vision.py 封装本地推理；store.py 保存记录；chat.py 封装 SDK；main.py 处理 HTTP；static/index.html 演示全部接口。

技术：Python 3.11 推荐，FastAPI、Pillow、SQLite、Ultralytics、OpenAI 兼容 SDK、原生 HTML/JS。

创新：以检测物品编号为问答证据；计数由后端确定；同类别数量变化由确定性算法计算；每条记录保留真实/测试模式，防止混淆；SAM 输出像素掩码覆盖率。

边界：COCO 类别不覆盖所有桌面物品；遮挡会漏检；同类数量对比不是物体跟踪；面积占比不是物理面积；问答只理解检测证据，不把未识别物体编造成事实。

开发顺序与真实提交：骨架 → 存储与视觉 → 接口与问答 → 页面 → 测试修正 → 文档。
