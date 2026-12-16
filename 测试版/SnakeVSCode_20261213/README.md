# 蛇对蛇 · VS Code 三版本复现包

## 在这台电脑上运行

1. 将压缩包完整解压到可写目录，在 VS Code 打开 **SnakeVSCode** 文件夹或双击 `SnakeVSCode.code-workspace`。不要只打开单个版本的子目录。
2. 按 **Ctrl+Shift+P**，选择 **任务: 运行任务**（Tasks: Run Task）。先选对应版本的 **离线验证5轮**，用包内原局录像检查模型、推理和跨局清空，不会发手柄指令。
3. 实机时进入绝区零的蛇对蛇匹配大厅，确认 X 匹配提示可见。主屏保持 **2560×1440**，游戏在主屏完整显示。再选 **连续5局** 或 **单局**，允许管理员提示并保持游戏在前台。每个版本也可以双击同名 CMD 启动。
4. 实机期间按 **Esc** 停止。失焦、开局或结算未确认、录制异常和物理核心隔离失效都会停止续局。正常退出后会恢复脚本调整的 CPU 亲和性。不要并行运行多个版本。

本机启动脚本依次检查环境变量 `SNAKE_PYTHON`、包内 `.venv`、本机 `C:\Hearth\models\.venv\Scripts\python.exe` 和 PATH 中的 python。推荐使用 VS Code 任务，已装 Python 调试扩展时也可选择“运行和调试”中的同名配置。需要断点时以管理员身份打开 VS Code，选择本机已有解释器，以便调试器附着到实际运行进程。

## 选哪个版本

|任务前缀|代码目录|蛇头识别|资源选择|
|---|---|---|---|
|01 114格原局复现|[base114](versions/base114/)|六局全量 CNN，原时序跟踪及蛇眼纠正|原 CfC 选择|
|02 四倍距离优先采钻|[diamond4](versions/diamond4/)|全量 CNN 加短时和长时运动分支|钻石可达距离严格小于黄豆距离四倍时优先走最短采钻方向|
|03 长时运动CNN|[context](versions/context/)|全量 CNN 加短时和长时运动分支|原 CfC 选择|

三版均使用 v3 CfC、timed 转向时序、原敌蛇预测及原加速逻辑。02 对应实测 `diamond4`，没有启用后来的 `food4` 和侧切预测实验。距离从预计转向格算起，考虑障碍和近期敌蛇占位，等于四倍不触发。仍保留可行性、空间、压力、近处绿色道具和已经下发的待确认转向限制。

01 的原局编号为 `全局CfC_v3_20261213_171457_703537`。[结算画面](reference/结算.png)左侧红蛇 114 格。[原局录像](reference/对局.mkv)、[决策日志](reference/GPU决策实机.jsonl)、实机评估和复核数据已附在 reference。历史没有整仓快照，按当局日志和前后备份还原当时的识别、CfC 和转向余量。三个版本共用本次封装的五局流程、终场停控及统计，后两版按各自记录固定开关。实际对手、资源及延迟会变，运行同一版本不能保证获得同一长度。

## 命令行

在包根目录的 PowerShell 中选择一条执行。单局把 5 改成 1。离线检查将 `--live` 换成 `--check`。

```powershell
.\start.cmd base114 --live --rounds 5
.\start.cmd diamond4 --live --rounds 5
.\start.cmd context --live --rounds 5
```

## 权重与源代码

每个版本的 `交付` 目录都实际包含自己的模型副本，无需从原工程复制、联网下载或重新训练。[权重 SHA-256 清单](weights.sha256.json)和[版本配置](profiles.json)位于包根目录。

|各版本下的相对路径|用途|
|---|---|
|`交付/grid18_gpu.torchscript.pt`|18 类棋盘识别，含资源、障碍和基础棋盘|
|`交付/三轮蛇头CNN/all6_aligned.pt`|六局训练的四蛇头 CNN，含对齐层|
|`交付/三轮蛇头CNN/all6_aligned_presence.pt`|黄、蓝、紫蛇在场判断|
|`交付/三轮蛇头CNN/motion_full.pt`|短时运动分支，02 和 03 使用|
|`交付/三轮蛇头CNN/context_full.pt`|长时空间分支，02 和 03 使用|
|`交付/GPU决策闭环/global_cfc_v3.pt`|全局 CfC 决策网络，含方向及加速输出|

三个版本各有独立的识别、决策、控制源码。修改 CNN 看 `reviewed_stream.py`、`heads_cnn.py` 及对应的 `head_*.py`。修改选路看 `global_policy.py` 和 `global_cfc.py`。每局由 `global_match.py` 创建新策略并重置视觉历史，实机回路在 `run_decision.py`。平台运行库、匹配模板、DXGI 抓屏和 FFmpeg 共用包内的 platform 文件夹。请保留整个目录结构。

## 日志与验收

每次运行生成 `runs/版本_时间戳/`，其中 `run.log` 和 `汇总.json` 可查看进度。实机的 `round_01` 到 `round_05` 分别保存对局录像、决策 JSONL、结算截图及评估。按开局前 60 秒统计，拾取是估计值，实时泛白事件可能重复或漏报，死亡请以录像为准。离线验证每轮抽取不同的 90 帧，检查首次输入和方向输出，01 额外重算原局前 60 秒记录的 CfC 特征。离线结果不代表实机自动续局或新的比赛成绩。

## 环境

面向 Windows x64、NVIDIA CUDA 与 NVENC，需可用的 ViGEmBus 驱动及 vgamepad。已附 [本机环境实测版本](environment.json)。已有可用环境时无需安装。包内不含 Python、显卡驱动、虚拟手柄系统驱动或游戏本体。异机可参考 requirements.txt 创建独立 Python 3.9 环境，OpenCV 4.13 的 pip 元数据要求 NumPy 2，因此新装清单与这台机器实际加载的 NumPy 1.23.5 有区别。异机环境未实测。
