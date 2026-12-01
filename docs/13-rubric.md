# 灵境二阶段验收对照

|原版考核项|本次可检查的证据|
|---|---|
|自主选题、同一问题与同组输入|在多物品招领照片中按失主描述定位候选。五条查询固定，A、B 的标准化照片摘要相同。见技术方案及 results/lost-found-audit.json。|
|传统深度学习方案|YOLO、YOLOE 和 MobileSAM 生成候选，掩码像素支持属性筛选。公开样图可以现场离线运行。|
|视觉或多模态大模型方案|glm-4.6v 直接接收照片与描述。结果记录含实际返回模型、耗时和提示摘要。|
|并排展示与方案对比|首页上传后显示两组排名；/evaluation 显示同图框、消融、错误数和时延。|
|仓库与真实历史|包内 history.bundle 可还原连续提交。README 给出恢复、推送与远端核验方法。|
|项目介绍、个人感悟、理解和排错|03-project.md 总结实验与学习；02-walkthrough.md 解释主要函数并给出可现场修改的别名示例。|
|参考与创新|上游模型与样图的来源见 model-sources.md。自研部分及可复算的颜色消融见 01-plan.md 与 05-validation.md。|
|演示|04-demo.md 提供操作、预期输出和离线展示路径，按本次委托交付非视频材料。|

学习内容对应四块可检查的代码：scripts/attention_lesson.py 演示 patch token、自注意力与位置编码；desklens/perception.py 处理图像、检测框、SAM 框提示及 SDK 响应；desklens/lost_found.py 组织检索与提示；scripts/audit_lost_found.py 量化输出。历史阶段的全品类盘点、时序比较和瓶装收货各自保留独立记录。
