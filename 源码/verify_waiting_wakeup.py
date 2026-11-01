"""Bounded live check: send at most one Menu press, never X/A/stick."""
import json,time,sys
from pathlib import Path
import cv2,numpy as np
from app_windows import enable_dpi,activate,foreground
from app_settings import defaults
from app_capture import Locator,AdaptiveLobby,transform_box,LOBBY
from app_image_io import imwrite
from app_lobby import ControllerModeGate,wake_controller,match_ready
from app_paths import ENGINE,write_json

def main():
    enable_dpi();root=Path(__file__).resolve().parent;output=root/'waiting_checks';output.mkdir(exist_ok=True)
    locator=Locator(defaults()['capture']);lobby=AdaptiveLobby(locator);pad=None;gate=ControllerModeGate(max_attempts=1)
    samples=[];before=None
    def ensure():
        nonlocal pad
        if pad is None:
            sys.path.insert(0,str(ENGINE))
            from input_pad import Pad
            pad=Pad();pad.reset()
        return pad
    def save_screen(name):
        viewport=locator.viewport(lobby.sct)
        l,t,r,b=transform_box(viewport,LOBBY)
        raw=np.asarray(lobby.sct.grab(dict(left=l,top=t,width=r-l,height=b-t)))[:,:,:3]
        imwrite(output/(name+'_footer.png'),cv2.resize(raw,(420,125),interpolation=cv2.INTER_AREA))
        x,y,w,h=locator.rect
        imwrite(output/(name+'_game.png'),np.asarray(lobby.sct.grab(dict(left=x,top=y,width=w,height=h)))[:,:,:3])
    try:
        lobby.observe()
        if not locator.hwnd:raise RuntimeError('Game not found')
        activate(locator.hwnd);time.sleep(.5)
        before=lobby.observe();save_screen('live_before')
        if not before.get('waiting_visible'):raise RuntimeError('Current screen is not the waiting fixture; no input sent')
        start=time.perf_counter();deadline=start+8
        while time.perf_counter()<deadline:
            if not foreground(locator.hwnd):raise RuntimeError('Game lost focus; stopped')
            now=time.perf_counter();evidence=lobby.observe();samples.append(dict(t=round(now-start,3),**evidence))
            if pad:pad.service(now)
            if evidence['waiting_visible']and evidence['x_visible']:break
            if not evidence['waiting_visible']:
                time.sleep(.08);continue
            wake_controller(gate,evidence,now,pad,ensure,lobby.observe)
            time.sleep(.08)
        # Service the nonblocking Menu release before disconnecting.
        if pad:
            time.sleep(.2);pad.service()
        after=lobby.observe();save_screen('live_after')
        report=dict(before=before,after=after,menu_presses=gate.attempts,samples=samples,
                    waiting_with_x=bool(after['waiting_visible']and after['x_visible']),
                    match_ready=match_ready(after),inputs='Menu only, maximum 1; no X/A/stick')
        write_json(output/'live_report.json',report);print(json.dumps(report,ensure_ascii=False,indent=2))
    finally:
        if pad:pad.reset()
        lobby.close()

if __name__=='__main__':main()
