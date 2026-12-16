"""Windows physical CPU core isolation for live game workloads."""
import ctypes
import sys
from ctypes import wintypes


class SeparateCpus:
    """Reserve whole physical cores, including their SMT siblings."""
    def __init__(self, pid, requested=0, share=False):
        self.kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        k = self.kernel
        k.GetCurrentProcess.restype = wintypes.HANDLE
        k.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k.OpenProcess.restype = wintypes.HANDLE
        k.GetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
        k.GetProcessAffinityMask.restype = wintypes.BOOL
        k.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
        k.SetProcessAffinityMask.restype = wintypes.BOOL
        k.CloseHandle.argtypes = [wintypes.HANDLE]
        self.pid = pid
        self.own = k.GetCurrentProcess()
        self.share = share
        self.game = k.OpenProcess(0x1000, False, pid)
        if not self.game:
            raise RuntimeError(f'无法访问游戏进程（Windows 错误 {ctypes.get_last_error()}）。'
                               '请用管理员 VS Code 或管理员启动.ps1 运行。')
        self.game_changed = self.own_changed = False
        try:
            self.old_game = self.get_mask(self.game)
            self.old_own = self.get_mask(self.own)
            self.core_masks = physical_cores(k)
            available = [mask for mask in self.core_masks if mask & self.old_own]
            count = requested or min(4, max(1, len(available)//4))
            if count > len(available):
                raise RuntimeError(f'录制需要 {count} 个物理核心，但当前仅有 {len(available)} 个可用。')
            # Prefer cores the game already avoids, then higher-numbered cores.
            available.sort(key=lambda mask: (bool(mask & self.old_game), -mask))
            self.reserved_mask = sum(available[:count])
            self.own_mask = self.old_own & self.reserved_mask
            self.game_mask = self.old_game if share else self.old_game & ~self.reserved_mask
            if not self.game_mask:
                raise RuntimeError('无法为游戏保留独立物理核心，请减小 --cores。')
            self.cpus = [i for i in range(self.own_mask.bit_length()) if self.own_mask & (1 << i)]
            if self.game_mask != self.old_game:
                writable = k.OpenProcess(0x1000 | 0x0200, False, pid)
                if not writable:
                    raise RuntimeError(f'游戏占用了脚本需要的物理核心，无法调整游戏核心（Windows 错误 {ctypes.get_last_error()}）。')
                k.CloseHandle(self.game)
                self.game = writable
                if self.get_mask(self.game) != self.old_game:
                    raise RuntimeError('游戏 CPU 掩码已变化，请重新验证。')
                if not k.SetProcessAffinityMask(self.game, self.game_mask):
                    raise ctypes.WinError(ctypes.get_last_error())
                self.game_changed = True
            if not k.SetProcessAffinityMask(self.own, self.own_mask):
                raise RuntimeError('设置录制程序 CPU 亲和性失败，未开始录制。')
            self.own_changed = True
            self.verify()
        except BaseException:
            self.close()
            raise

    def get_mask(self, handle):
        process_mask, system_mask = ctypes.c_size_t(), ctypes.c_size_t()
        if not self.kernel.GetProcessAffinityMask(handle, ctypes.byref(process_mask), ctypes.byref(system_mask)):
            raise ctypes.WinError(ctypes.get_last_error())
        return process_mask.value

    def verify(self, encoder=None):
        game_mask = self.get_mask(self.game)
        if (not self.share and game_mask & self.reserved_mask) or self.get_mask(self.own) != self.own_mask:
            raise RuntimeError('游戏和录制的 CPU 隔离已失效，停止录制。')
        if encoder is not None and self.get_mask(int(encoder._handle)) != self.own_mask:
            raise RuntimeError('编码器未使用录制专用 CPU，停止录制。')

    def close(self):
        if self.own_changed:
            if not self.kernel.SetProcessAffinityMask(self.own, self.old_own):
                print('警告：无法恢复录制程序的 CPU 亲和性。', file=sys.stderr)
            self.own_changed = False
        if self.game_changed:
            try:
                if self.get_mask(self.game) == self.game_mask:
                    if not self.kernel.SetProcessAffinityMask(self.game, self.old_game):
                        print('警告：无法恢复游戏的 CPU 亲和性。', file=sys.stderr)
                else:
                    print('游戏 CPU 亲和性已被其他程序更改，保留其新设置。', file=sys.stderr)
            except OSError:
                print('游戏进程已退出或无法读取，未恢复其 CPU 亲和性。', file=sys.stderr)
            self.game_changed = False
        if self.game:
            self.kernel.CloseHandle(self.game)
            self.game = None


def physical_cores(kernel):
    """Get one logical-processor mask per physical core on a single-group PC."""
    if kernel.GetActiveProcessorGroupCount() != 1:
        raise RuntimeError('当前有多个处理器组，无法使用此脚本验证物理核心隔离。')
    kernel.GetLogicalProcessorInformationEx.argtypes = [
        wintypes.DWORD, ctypes.c_void_p, ctypes.POINTER(wintypes.DWORD)]
    kernel.GetLogicalProcessorInformationEx.restype = wintypes.BOOL
    size = wintypes.DWORD()
    kernel.GetLogicalProcessorInformationEx(0, None, ctypes.byref(size))
    if not size.value:
        raise ctypes.WinError(ctypes.get_last_error())
    buffer = ctypes.create_string_buffer(size.value)
    if not kernel.GetLogicalProcessorInformationEx(0, buffer, ctypes.byref(size)):
        raise ctypes.WinError(ctypes.get_last_error())
    masks = []
    offset = 0
    while offset < size.value:
        length = wintypes.DWORD.from_buffer(buffer, offset + 4).value
        if length < 32 + ctypes.sizeof(ctypes.c_size_t) or offset + length > size.value:
            raise RuntimeError('Windows 返回了无法识别的 CPU 拓扑。')
        masks.append(ctypes.c_size_t.from_buffer(buffer, offset + 32).value)
        offset += length
    if len(masks) < 2 or any(not mask for mask in masks):
        raise RuntimeError('无法识别足够的独立物理核心。')
    return masks


