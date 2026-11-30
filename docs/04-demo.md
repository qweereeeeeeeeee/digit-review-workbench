# 录屏与现场验收

1. 启动 `python -m scripts.serve_reports --port 8769`，介绍“瓶装物资收货复核”。展示交接单应交数和现场照片两个输入。
2. 以置物架照片演示应交 5 瓶。选择双路、为本图确认云端调用，提交。框选结果左侧为本地 A，右侧为独立 B。讲解实际返回的数量、耗时和各自差额。
3. 对照冻结报告中的四个参考瓶体：A 数到 4，B 数到 3，转现场复点。只有现场点数完成后，才填写并保存实数。在模拟演示中应明确使用示例单据与参考数。
4. 打开桌面图的同图对照，说明符合示例单据的 8 瓶为何仍会因多模态多报一瓶而进入人工复点。并排说明离线掩码与多视图生成各自适用的场景。
5. 展示陌生公开样本上的退步、测试和 Git 开发历史。解释本次基线、IoU 与误检漏检口径。

本机视频 `data/deliverables/DeskLens-receiving.mp4` 来自一次新的真实双路推理。重录命令为 `python -m scripts.film_demo dataset/benchmark/desk/images/desk-photo-003.jpg --cloud --expected 5 --output data/deliverables/DeskLens-receiving.mp4`。视频中的时间为实际经过的时间，等待片段按四倍速播放。
