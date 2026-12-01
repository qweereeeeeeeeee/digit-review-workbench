# 实现解析 · 从一条失物描述到候选框

1. **配置与输入。** desklens/config.py 的 load_config 加载 YAML、.env 与环境覆盖项；desklens/perception.py 的 normalize 检查文件实际格式、字节数、像素面积，应用 EXIF 方向并按最长边 1600 像素缩放。search 为每张图只写入一个标准 JPEG，两个工作进程共用这个路径。record 的 sha256 针对标准 JPEG。
2. **本地提议。** runtime.worker 的 A_pixels 调用 traditional，随后调用 vocabulary_detector.supplement、brush_geometry.recover 与 pixel_inventory.allocate。输入为图像，输出实例带 id、label、confidence、bbox 和 mask_path。合并依据可在 raw.json 的 ownership.edges 查看。可见像素分配使用模型分数乘以一加归一化边界距离。掩码边界容易受反光影响，过强的去重可能压掉同类相邻物体。
3. **属性筛选。** lost_found.rank_local 接收 PIL 图像、A 的结构化输出、描述和词表。先找类别，再在候选掩码内计算颜色比例，返回降序候选和说明。例如“黑色宽盖、透明瓶身、带提手的水瓶”触发瓶类及黑色顶部像素，透明度和提手仍需人工复核。调大 color_min_fraction 会排除小色块，也可能漏掉被遮挡的目标。调整后应重算五个查询，查看新增漏报。
4. **直接视觉检索。** B_find 将同图与 query_prompt 的结构化任务说明交给 generative。响应顶层含 instances 和 description，框采用 0–1000 的 xyxy 整数；解析后统一为 0–1。重复 ID、非法矩形等触发校验。API 连接、限流、解析异常按预算退避，Runtime 负责截止时间及熔断。B 的调用参数、输出及排序均独立于 A。
5. **业务和接口。** search 的输入是文件名/路径对列表、query、mode、cloud、输出目录。输出为运行目录和记录。每张图每个分支独立保存状态；ranks 的 photo 是从零开始的照片序号，score 用于同一分支内排序。lost_found_web.router_for 接受 multipart 的 files、query、mode 和 cloud，默认本地。页面复用同一结果生成框、列表与 JSON 下载。
6. **复核与计分。** scripts/eval_lost_found.py 构建预测与标注的 IoU 矩阵，跨照片单元取零。evaluation_assignment 作一对一分配，重复预测只能匹配一个标注。scripts/audit_lost_found.py 保存分支状态、模型返回名、成功调用耗时、摘要与错误，再按候选框复算指标。想定位质量问题，可由查询 ID 找到预测与目标的 photo 和 bbox，比较其区域或对照评测页的框图。

## 修改与排查示例

支持“发刷”时，在 config/lost-found.yaml 的 hairbrush 别名里添加该词，重新输入“粉色发刷”。这只扩大描述覆盖范围。若已有正确类别却找不到目标，先检查 raw.json 的 instances，确认候选是否进入排序，再查看颜色证据。若原始实例缺失，调整语言别名无助于补检，应检查检测词表或图像质量。

~~~bash
python -m pytest -q tests/test_lost_found.py
python -m scripts.attention_lesson dataset/lost_found/coffee.png
python -m scripts.audit_lost_found --replay
~~~

attention_lesson 把图像变成四个 patch token，加位置编码并计算 softmax(QKᵀ/√d)V，可检查每行注意力权重之和。它用于理解 Transformer 的输入和注意力，服务端视觉模型的内部注意力未对外暴露。
