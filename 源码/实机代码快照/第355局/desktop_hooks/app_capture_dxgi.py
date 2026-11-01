"""Optional synchronous DXGI capture, preserving canonical perception pixels."""
import sys,time
from pathlib import Path
import cv2,numpy as np
from app_capture import AdaptiveVision

class DXGIVision(AdaptiveVision):
    def __init__(self,locator):
        super().__init__(locator)
        deps=Path(__file__).resolve().parent.parent/'capture_deps'
        if not deps.exists():
            # Frozen evidence has hooks one level below the engine snapshot.
            deps=Path(r'C:\Users\Administrator\Desktop\sheduishe\attack_resume_20261027\capture_deps')
        sys.path.insert(0,str(deps))
        import dxcam
        self.camera=dxcam.create(device_idx=0,output_idx=0,output_color='BGRA',max_buffer_len=2)
        self.dxgi_fallbacks=0
        assert (self.camera.width,self.camera.height)==(2560,1440),'Display changed; use GDI or remap DXGI output first'

    def grab(self):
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
        if raw.shape[:2]!=(800,928):raw=cv2.resize(raw,(928,800),interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(cv2.cvtColor(raw,cv2.COLOR_BGRA2RGB))

    def close(self):
        self.camera.release()
        super().close()
