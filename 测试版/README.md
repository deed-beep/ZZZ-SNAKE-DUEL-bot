# 测试版本

本目录收录独立于桌面稳定版（v1.1.0）的测试版本，保留原样代码与模型权重，不改动桌面版的 `源码/`。

## 最新测试版本

**SnakeVSCode 三版本复现包 · 2026-12-13** → [SnakeVSCode_20261213/](SnakeVSCode_20261213/)

完整可运行压缩包（含 `ffmpeg.exe`、对局录像与决策日志）见 GitHub Release：
[test-20261213](https://github.com/deed-beep/ZZZ-SNAKE-DUEL-bot/releases/tag/test-20261213)

| 标记 | 日期 | 目录 | 说明 |
| --- | --- | --- | --- |
| **最新测试版本** | 2026-12-13 | [SnakeVSCode_20261213](SnakeVSCode_20261213/) | VS Code 三版本复现包：base114（114 格原局复现）、diamond4（四倍距离优先采钻）、context（长时运动 CNN） |

仓库内目录只放代码、权重与文档；`platform/bin/ffmpeg.exe`、`reference/对局.mkv`、`reference/GPU决策实机.jsonl` 体积较大或属于运行记录，只随 Release 压缩包提供。直接克隆仓库无法运行，请从 Release 下载完整 zip 并完整解压。
