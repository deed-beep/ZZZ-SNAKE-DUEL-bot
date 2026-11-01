# -*- coding: utf-8 -*-
"""Update review explanations without changing frozen evidence or live strategy."""
from pathlib import Path
ROOT=Path(r'C:\Users\Administrator\Desktop\shex\实机记录\堵蛇续测_20261027')
generator=Path(__file__).parent/'build_recognition_review.py'
text=generator.read_text(encoding='utf8')
text=text.replace("sample['note']='重点核实：日志把红蛇头报在(600.95,168.22)，眼睛状态buffer；图中该点在钻石高光附近。请对照实际两只白眼的位置。'",
    "sample['note']='复核：f=472确有红头高光误读，但没有破坏本段围堵；f=475实际碰到紫身并转出，随后紫蛇消失并复活。此帧清方向约一轮，不能据此认定堵蛇失败。'")
text=text.replace("elif number==267 and 463<=frame<=478:",
    "elif number==267 and frame==475:\n            sample['note']='成功封口样本：红蛇头(16,6)接触前方(16,7)紫蛇身体后向左转出；按当帧身体占格，紫头只能在4格小区域内移动。'\n        elif number==267 and 463<=frame<=478:")
text=text.replace('最终身体占格','时序后身体占格')
text=text.replace('圈出算法采用的像素位置。','圈出时序处理后的像素位置；Belief可能再修正，不能据此直接等同规划头位。')
text=text.replace('当前没有人工真值标注集，无法给出可信的识别准确率百分比。身体分割可以提供大体位置，但贴近、连续转弯、闪光和钻石高光附近的头部定位仍有足以影响封口的错误。',
    '当前没有人工真值标注集，无法给出可信的识别准确率百分比。用户核实大多数采样帧未见明显误识别；已知f=472局部高光误读未破坏本段实际围堵。不能据此断定整体识别不可靠或将未达到9次归因于识别。')
text=text.replace('3. 连续转弯时策略朝向确认有延迟，会使下一次拐点偏一格；第268局已尝试使用眼睛轴及位移共同确认，尚需人工逐帧核对。',
    '3. 实际转弯与原计划有位置差异，但第267局f=475实际碰身且闭合小区域，随后紫蛇死亡。因此不能把偏离原计划或接触计数为0直接判为封口失败；后续以这段实际成功动作为回归对照。')
generator.write_text(text,encoding='utf8')
progress=ROOT/'工作进展.md'
text=progress.read_text(encoding='utf8')
correction='\n最新复核更正：用户指出第267局f=472高光误识别未破坏实际堵蛇。复核确认f=475红蛇在(16,6)接触(16,7)紫蛇身体并转出，紫头当帧仅能在4格内移动；f=499紫蛇消失，f=568紧凑复活，确认一次围堵死亡。此前把计划偏一格和接触计数未记上当成失败，结论撤回。第267局冻结代码及此成功片段保留为后续回归样本。\n'
if '最新复核更正：用户指出第267局'not in text:text=text.replace('\n\n', '\n'+correction+'\n',1)
progress.write_text(text,encoding='utf8')
print('Review corrected; frozen code and game strategy left intact; live testing stays paused.')
