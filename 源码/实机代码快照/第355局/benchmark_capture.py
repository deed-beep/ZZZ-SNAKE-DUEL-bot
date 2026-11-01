"""Read-only GDI versus DXGI benchmark of the same game board region."""
import sys,time,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'desktop_hooks'))
from app_windows import enable_dpi,find_target,activate
enable_dpi()
sys.path.insert(0,str(HERE/'capture_deps'))
import cv2,numpy as np,mss,dxcam
cv2.setNumThreads(4)
from app_capture import Locator,normalize
from app_settings import defaults

def stats(values):
    return dict(n=len(values),mean_ms=round(float(np.mean(values)),3),median_ms=round(float(np.median(values)),3),
                p95_ms=round(float(np.percentile(values,95)),3))

activate(find_target({'target_title':'绝区零'}))
locator=Locator(defaults()['capture']);sct=mss.mss();box=locator.board_box(sct)
print('DXGI outputs:',dxcam.output_info(),flush=True)
print('BOARD:',box,flush=True)
camera=dxcam.create(device_idx=0,output_idx=0,output_color='BGR',max_buffer_len=2)
assert (camera.width,camera.height)==(2560,1440),(camera.width,camera.height)
l,t,r,b=box;region=dict(left=l,top=t,width=r-l,height=b-t)
report=dict(board=box,dxcam_version='0.0.5',outputs=dxcam.output_info(),blocks=[])
last={}
for method in('gdi','dxgi','gdi','dxgi'):
    raw_times=[];full_times=[];none=0;started=time.perf_counter()
    while len(raw_times)<150 and time.perf_counter()-started<10:
        before=time.perf_counter()
        if method=='gdi':raw=np.asarray(sct.grab(region))[:,:,:3]
        else:raw=camera.grab(region=box)
        captured=time.perf_counter()
        if raw is None:
            none+=1;time.sleep(.001);continue
        image=normalize(raw)
        end=time.perf_counter()
        raw_times.append((captured-before)*1000);full_times.append((end-before)*1000)
        last[method]=image
    elapsed=time.perf_counter()-started
    block=dict(method=method,capture=stats(raw_times[10:]),capture_resize_rgb=stats(full_times[10:]),
               frames=len(raw_times),none_returns=none,elapsed_s=round(elapsed,3),successful_fps=round(len(raw_times)/elapsed,2))
    report['blocks'].append(block);print(json.dumps(block),flush=True)
for method,im in last.items():cv2.imencode('.png',cv2.cvtColor(im,cv2.COLOR_RGB2BGR))[1].tofile(str(HERE/f'capture_compare_{method}.png'))
camera.release();sct.close()
(HERE/'capture_benchmark.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
