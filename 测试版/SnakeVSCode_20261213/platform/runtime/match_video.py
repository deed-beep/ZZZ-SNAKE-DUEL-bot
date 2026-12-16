"""Record a compact game crop while the controller plays a single match."""
from contextlib import closing, contextmanager
from pathlib import Path
import subprocess
import time

from app_capture import BOARD, fit_viewport, transform_box
from app_windows import Job, client_rect, foreground


@contextmanager
def match_video(folder, hwnd, cores, *, max_seconds, sampling_hz=30):
    bundled = Path(__file__).resolve().parents[1] / 'bin' / 'ffmpeg.exe'
    if not bundled.is_file():
        raise RuntimeError(f'找不到标定录制所用的 FFmpeg：{bundled}')
    rect = client_rect(hwnd)
    if not rect or not foreground(hwnd):
        raise RuntimeError('游戏窗口未在前台，无法开始录屏。')
    x, y, right, bottom = transform_box(fit_viewport(rect), BOARD)
    width, height = (right - x) // 2 * 2, (bottom - y) // 2 * 2
    if x < 0 or y < 0 or min(width, height) <= 0:
        raise RuntimeError(f'游戏棋盘没有完整显示在主屏：{rect}')
    cores.verify()
    capture = (f'ddagrab=output_idx=0:framerate={sampling_hz}:draw_mouse=0:dup_frames=0:'
               f'video_size={width}x{height}:offset_x={x}:offset_y={y}')
    progress = folder / '编码进度.txt'
    video = folder / '对局.mkv'
    command = [str(bundled), '-hide_banner', '-loglevel', 'warning', '-stats_period', '0.25',
               '-progress', str(progress), '-f', 'lavfi', '-i', capture, '-t', str(max_seconds), '-an',
               '-c:v', 'h264_nvenc', '-preset', 'p2', '-rc', 'constqp', '-qp', '23',
               '-bf', '0', '-enc_time_base', '1:1000', '-fps_mode', 'passthrough', str(video)]
    with closing(Job()) as job, (folder / '编码.log').open('wb') as errors:
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                              stderr=errors, creationflags=subprocess.CREATE_NO_WINDOW) as encoder:
            next_check = 0.

            def verify():
                nonlocal next_check
                cores.verify()
                now = time.monotonic()
                if now >= next_check:
                    if encoder.poll() is not None:
                        raise RuntimeError(f'录屏进程提前退出，请查看 {folder / "编码.log"}。')
                    cores.verify(encoder)
                    next_check = now + .25

            try:
                # Windows closes the encoder with the controller even after a
                # native crash, when Python cannot run the finally block.
                job.assign(encoder)
                stop_at = time.monotonic() + 8
                while not progress.exists() or progress.stat().st_size == 0:
                    verify()
                    if time.monotonic() >= stop_at:
                        raise RuntimeError('编码器未写入画面。未开始匹配。')
                    time.sleep(.05)
                if not video.exists():
                    raise RuntimeError('编码器未创建录像。未开始匹配。')
                yield verify
            finally:
                if encoder.poll() is None:
                    try:
                        encoder.communicate(input=b'q\n', timeout=5)
                    except subprocess.TimeoutExpired:
                        encoder.kill()
                        encoder.communicate()
            if encoder.returncode or not video.stat().st_size:
                raise RuntimeError(f'本局录像未完整写入，请查看 {folder / "编码.log"}。')
