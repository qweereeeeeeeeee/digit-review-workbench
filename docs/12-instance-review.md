# 两张开发照片的逐实例复测

桌面图包含 15 个参考实例，置物架图包含 7 个。Codex 对原图进行单人视觉标注并冻结边框、类别和计数口径。评测以相同类别和 IoU ≥ 0.50 做一对一匹配。两张照片都参与了调试，尚缺独立人工复核与留出集。置物架上带格栅设备的类别暂按风扇计。

|照片|版本|分支|TP / FP / FN|Precision|Recall|F1|端到端秒数|
|---|---|---|---|---:|---:|---:|---:|
|desk-photo-002|before|A|7 / 1 / 8|0.875|0.467|0.609|14.75|
|desk-photo-002|before|B|14 / 6 / 1|0.700|0.933|0.800|101.29|
|desk-photo-002|after|A|10 / 1 / 5|0.909|0.667|0.769|19.83|
|desk-photo-002|after|B|14 / 3 / 1|0.824|0.933|0.875|68.89|
|desk-photo-003|before|A|2 / 0 / 5|1.000|0.286|0.444|10.90|
|desk-photo-003|before|B|5 / 1 / 2|0.833|0.714|0.769|48.02|
|desk-photo-003|after|A|5 / 2 / 2|0.714|0.714|0.714|15.02|
|desk-photo-003|after|B|4 / 0 / 3|1.000|0.571|0.727|32.84|

## 检测与复查

桌面图 A 的截边笔记本由两框降至一框。气垫梳补检在原图查找尺度相近的孔阵列，用 SAM 检查梳头两端延伸的候选区域，并按掩码覆盖与柄宽筛选。两端假设中有一个通过筛选，最终框与梳子参考实例匹配。该方法针对可见孔阵列，细齿梳、严重遮挡和规则打孔的其他物体仍需单独验证。置物架图通过本地 YOLOE 词表检出毛绒玩具，在完整玩具框内抑制较弱的局部候选。

B 在规范化刷具名称后用空间证据关联同一实例。桌面图只保留一个梳子框，复查区域数量差由 4 降至 2。置物架图复查提议将区域差从 1 增至 2，系统保留初判。此图的精确率升至 1.000，同时泵瓶等漏检使 F1 从 0.769 降至 0.727。两版 B 的原始 API 响应分别来自独立调用，前后分差也包含生成波动。

## 改进后仍未匹配的实例

- desk-photo-002 / A。未匹配预测为 papers (vocab-8)。未匹配参考实例为 wrapped-loaf、snack-bag、papers-left、soft-pack-left、cable-loop。
- desk-photo-002 / B。未匹配预测为 laptop (mv-11)、bottle (mv-14)、container (mv-15)。未匹配参考实例为 papers-left。
- desk-photo-003 / A。未匹配预测为 bottle (vocab-4)、bottle (vocab-6)。未匹配参考实例为 vented-appliance、right-cord。
- desk-photo-003 / B。未匹配预测为 无。未匹配参考实例为 narrow-container、pump-container、right-cord。

## 复核入口

首页可查看每件参考物的框、改进前后框和匹配结果。运行 `python -m scripts.score_exam` 可使用本机原始记录复算。私有运行路径由 [固定运行索引](../results/exam-run-index.json) 给出。每版输入摘要需与 [参考标注](../dataset/benchmark/desk/annotations/instance-review.json) 一致。[逐实例评分](../results/exam-instance-scores.json) 保留匹配 ID 和未匹配框。
