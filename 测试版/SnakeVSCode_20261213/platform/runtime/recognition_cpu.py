"""One physical-core lease for the match, its launcher and inherited workers."""
import ctypes
import os
import time
from ctypes import wintypes

from cpu_isolation import SeparateCpus, physical_cores


class ProcessEntry(ctypes.Structure):
    _fields_ = [('size', wintypes.DWORD), ('usage', wintypes.DWORD), ('pid', wintypes.DWORD),
                ('heap', ctypes.c_size_t), ('module', wintypes.DWORD), ('threads', wintypes.DWORD),
                ('parent', wintypes.DWORD), ('priority', wintypes.LONG), ('flags', wintypes.DWORD),
                ('name', wintypes.WCHAR * 260)]


def game_pid():
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    kernel.Process32FirstW.argtypes = kernel.Process32NextW.argtypes = [
        wintypes.HANDLE, ctypes.POINTER(ProcessEntry)]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.CreateToolhelp32Snapshot(2, 0)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        entry = ProcessEntry()
        entry.size = ctypes.sizeof(entry)
        found = []
        more = kernel.Process32FirstW(handle, ctypes.byref(entry))
        while more:
            if entry.name.casefold() == 'zenlesszonezero.exe':
                found.append(entry.pid)
            more = kernel.Process32NextW(handle, ctypes.byref(entry))
        if ctypes.get_last_error() != 18:
            raise ctypes.WinError(ctypes.get_last_error())
        if len(found) > 1:
            raise RuntimeError('检测到多个绝区零进程，无法确定隔离对象。')
        return found[0] if found else None
    finally:
        kernel.CloseHandle(handle)


def physical_budget():
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.GetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_size_t),
                                             ctypes.POINTER(ctypes.c_size_t)]
    mask, system = ctypes.c_size_t(), ctypes.c_size_t()
    if not kernel.GetProcessAffinityMask(kernel.GetCurrentProcess(), ctypes.byref(mask), ctypes.byref(system)):
        raise ctypes.WinError(ctypes.get_last_error())
    return sum(bool(group & mask.value) for group in physical_cores(kernel))


class CoreSession:
    def __init__(self, requested_cores=None):
        self.requested_cores = requested_cores

    def __enter__(self):
        self.lease = None
        self.next_check = 0.
        try:
            self.pid = game_pid()
            inherited = os.environ.get('SNAKE_MATCH_AFFINITY')
            available = physical_budget()
            self.cores = min(4, max(1, available // 4)) if self.pid else min(4, available)
            if self.requested_cores is not None:
                if not 1 <= self.requested_cores <= available:
                    raise RuntimeError(f'要求 {self.requested_cores} 个物理核，当前可用 {available} 个。')
                self.cores = self.requested_cores
            if inherited:
                pid, mask = map(int, inherited.split(','))
                if pid != self.pid:
                    raise RuntimeError('游戏进程与五局启动器验证的进程不一致。')
                self.cores = available
            if self.pid:
                self.lease = SeparateCpus(self.pid, self.cores)
                if inherited and (
                        self.lease.old_own != mask or self.lease.own_mask != mask):
                    raise RuntimeError('子进程未继承已验证的物理核心分配。')
                self.cores = physical_budget()
                print(f'[cpu] 游戏 {self.lease.game_mask:#x}，脚本 {self.lease.own_mask:#x}，'
                      f'逻辑处理器 {self.lease.cpus}。', flush=True)
            self.verify()
            return self
        except (OSError, RuntimeError) as error:
            self.__exit__(None, None, None)
            raise RuntimeError(f'CPU 隔离检查失败，请通过管理员 VS Code 重试。{error}') from error

    def verify(self, child=None):
        if self.lease:
            try:
                self.lease.verify(child)
            except (OSError, RuntimeError) as error:
                raise RuntimeError('CPU 隔离已失效，请通过管理员 VS Code 重试。') from error
        now = time.monotonic()
        if now >= self.next_check:
            if game_pid() != self.pid:
                raise RuntimeError('游戏进程已变化，请通过管理员 VS Code 重新启动。')
            self.next_check = now + .25

    def child_env(self, env):
        if self.lease:
            env['SNAKE_MATCH_AFFINITY'] = f'{self.pid},{self.lease.own_mask}'
        return env

    def __exit__(self, *exc):
        if self.lease:
            self.lease.close()

