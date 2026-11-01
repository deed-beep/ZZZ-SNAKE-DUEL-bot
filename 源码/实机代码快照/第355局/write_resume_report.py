"""Write a factual continuation ledger from completed, numbered evidence."""
from pathlib import Path
import json,collections
from datetime import datetime
from zoneinfo import ZoneInfo
HERE=Path(__file__).resolve().parent
RECORDS=Path(r'C:\Users\Administrator\Desktop\shex\实机记录\堵蛇续测_20261027')
lines=['# 堵蛇续测进展（2026-10-27）','',
    '目标：自动单局蓝蛇、紫蛇合计至少9次死亡。只有完整结算和录像核对后才能验收。',
    '本次续测从第238局归档复制为独立研究目录。没有继承旧的截止、关闭游戏或休眠任务。',
    '当前用户修正：后续固定DXGI；贴着绕过敌头，末端主动接触目标蛇身体一次，补严最后的出口。','',
    '|局号|蓝蛇|紫蛇|合计|完整结算|截图|', '|---|---:|---:|---:|---|---|']
for folder in sorted(RECORDS.glob('round_*')):
    p=folder/'opponent_deaths.json'
    if not p.exists():continue
    s=json.loads(p.read_text(encoding='utf8'));counts=s['enemy_counts']
    lines.append(f"|{s['round']}|{counts['blu']}|{counts['pur']}|{s['enemy_total']}|{'是'if s['complete']else'否'}|{s.get('capture','gdi')}|")
lines+=['','上述死亡为严格消失后紧凑复活证据，不等于全部由红蛇主动击杀。',
    '计数继续要求缺失至少3.2秒、紧凑复活稳定0.30秒；泛白还需总缺失4秒与正常画面缺失1秒，超过8.5秒不猜测。','',
    '## 已确认的改进与限制','',
    '- 策略专用旧颜色范围漏掉H126–128的紫蛇头部，同时与蓝蛇范围重叠。新策略根据可见端点向身体外部运动来区分头尾，不再用闪光渐变替代头尾证据。原始感知与转向模块未改。',
    '- 第264局敌头短时大跳变从第263局蓝10/紫15次，下降到蓝4/紫1次；不同局不能据此直接断言击杀提升。',
    '- DXGI相同区域截图及缩放对照：GDI两轮23.73、22.58ms；DXGI两轮13.07、10.08ms。第265局BGRA路径实机平均截图8.92ms，长度>10时图像至决策76.89ms，全局处理13.44次/秒。原GDI第264局约92.04ms、10.83次/秒。',
    '- 后续全部实机默认DXGI，RGB尺寸仍为928×800。黑屏或无新帧超过25ms时有GDI回退；具体回退数需查看各局capture_stats。',
    '- 后续封口选定拐点后固定该位置，避免每一帧都将目标拐点向前移动。',
    '- 补口规划只允许最后一格为目标敌蛇身体；前段仍避开实际身体和刺球。用移动后保留的红蛇身体计算包围区域，并核对前方交叉处先后到达时间。',
    '- 计划中碰身不算实际接触。只有红蛇在接触点附近出现碰撞缓冲，才记录一次接触；之后使用缓冲转出，并冷却同一目标，避免连续撞。',
    '- 第266局只有一次补口候选，敌头提前穿过未完成墙段，候选中止，未确认计划中的接触。第267局开始检查该前墙的到达时间。','',
    '## 续接入口','',f'研究代码：{HERE}',f'记录：{RECORDS}',
    '运行环境：D:/ProgramData/miniconda3/envs/she/python.exe -X utf8。',
    '单局入口：run_round.py --number <下一个未用局号> --attack --release 60 --capture dxgi --tag <变更说明>。',
    '每局冻结code_before、截图接口、逐帧记录、实际输入、录像和结算；先看上一局失败点再变更，未达9不宣称完成。','',
    '更新时间：'+datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')]
(RECORDS/'工作进展.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
print(RECORDS/'工作进展.md')
