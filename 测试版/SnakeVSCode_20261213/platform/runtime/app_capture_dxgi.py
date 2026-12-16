"""Optional synchronous DXGI capture, preserving canonical perception pixels."""
import sys,time
from pathlib import Path
import cv2,numpy as np
from app_capture import AdaptiveVision

class DXGIVision(AdaptiveVision):
    def __init__(self,locator):
        super().__init__(locator)
        import ctypes
        counter = ctypes.c_longlong()
        frequency = ctypes.c_longlong()
        before = time.perf_counter()
        if not ctypes.windll.kernel32.QueryPerformanceCounter(ctypes.byref(counter)):
            raise OSError('无法读取 DXGI 呈现时钟')
        after = time.perf_counter()
        if not ctypes.windll.kernel32.QueryPerformanceFrequency(ctypes.byref(frequency)) or frequency.value<=0:
            raise OSError('无法读取 DXGI 呈现时钟频率')
        self.qpc_anchor = (counter.value, (before+after)/2, frequency.value)
        deps=Path(__file__).resolve().parent.parent/'capture_deps'
        sys.path.insert(0,str(deps))
        import dxcam
        self.camera=dxcam.create(device_idx=0,output_idx=0,output_color='BGRA',max_buffer_len=2)
        self.dxgi_fallbacks=0
        assert (self.camera.width,self.camera.height)==(2560,1440),'Display changed; use GDI or remap DXGI output first'

    def grab(self):
        self.source_pixels = None
        self.frame_time = None
        self.frame_clock = 'unavailable'
        box=self.locator.board_box(self.sct);self.last_box=box
        if box is None:return np.zeros((800,928,3),np.uint8)
        # The selected primary DXGI output starts at desktop (0,0).
        # Refuse to crop the other monitor under a moved game window.
        l,t,r,b=box
        if not (0<=l<r<=self.camera.width and 0<=t<b<=self.camera.height):
            self.dxgi_fallbacks+=1
            return super().grab()
        started=time.perf_counter();raw=None
        while raw is None and time.perf_counter()-started<.025:
            raw=self.camera.grab(region=box)
            if raw is None:time.sleep(.001)
        if raw is None:
            self.dxgi_fallbacks+=1
            return super().grab()
        ticks = self.camera._duplicator.last_present_ticks
        first_ticks, first_seconds, hz = self.qpc_anchor
        stamp = first_seconds + (ticks-first_ticks)/hz
        if not ticks or stamp > time.perf_counter()+.001:
            self.dxgi_fallbacks+=1
            return super().grab()
        self.frame_time, self.frame_clock = stamp, 'dxgi_present'
        if self.keep_source:self.source_pixels=raw
        if raw.shape[:2]!=(800,928):raw=cv2.resize(raw,(928,800),interpolation=cv2.INTER_AREA)
        # 颜色转换本身就会返回新的连续数组，再套一次 ascontiguousarray 等于把
        # 2.2 MB 的整帧又搬一遍（实测约 2~3 ms）。只在必要时才拷贝。
        converted=cv2.cvtColor(raw,cv2.COLOR_BGRA2RGB)
        if converted.flags.c_contiguous:
            return converted
        return np.ascontiguousarray(converted)

    def close(self):
        self.camera.release()
        super().close()
