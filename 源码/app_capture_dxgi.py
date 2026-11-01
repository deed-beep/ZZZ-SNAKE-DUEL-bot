"""The research capture path, with an explicit safe fallback when unavailable."""
import sys,time
import cv2,numpy as np
from app_paths import BASE
from app_capture import AdaptiveVision

class DXGIVision(AdaptiveVision):
    def __init__(self,locator):
        super().__init__(locator);self.camera=None;self.dxgi_fallbacks=0
        try:
            deps=BASE/'capture_deps'
            if str(deps) not in sys.path:sys.path.insert(0,str(deps))
            import dxcam
            camera=dxcam.create(device_idx=0,output_idx=0,output_color='BGRA',max_buffer_len=2)
            if (camera.width,camera.height)!=(2560,1440):
                camera.release();raise RuntimeError('主显示器尺寸与实测映射不同')
            self.camera=camera
            print('[画面] 使用DXGI采集（主屏）。',flush=True)
        except Exception as exc:
            print('[画面] DXGI不可用，改用窗口截图：'+str(exc),flush=True)

    def grab(self):
        if self.camera is None:
            self.dxgi_fallbacks+=1;return super().grab()
        box=self.locator.board_box(self.sct);self.last_box=box
        if box is None:return np.zeros((800,928,3),np.uint8)
        l,t,r,b=box
        if not (0<=l<r<=self.camera.width and 0<=t<b<=self.camera.height):
            self.dxgi_fallbacks+=1;return super().grab()
        started=time.perf_counter();raw=None
        while raw is None and time.perf_counter()-started<.025:
            raw=self.camera.grab(region=box)
            if raw is None:time.sleep(.001)
        if raw is None:
            self.dxgi_fallbacks+=1;return super().grab()
        if raw.shape[:2]!=(800,928):raw=cv2.resize(raw,(928,800),interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(cv2.cvtColor(raw,cv2.COLOR_BGRA2RGB))

    def close(self):
        if self.camera is not None:self.camera.release()
        super().close()
