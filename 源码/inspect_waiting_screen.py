"""Capture the target game only, without generating controller input."""
import json,time
from pathlib import Path
import cv2,numpy as np,mss
from app_windows import enable_dpi,find_target,client_rect,activate,foreground
from app_capture import fit_viewport,transform_box,LOBBY
from app_image_io import imwrite

def main():
    enable_dpi()
    root=Path(__file__).resolve().parent/'waiting_checks';root.mkdir(exist_ok=True)
    hwnd=find_target({'target_title':'绝区零'})
    rect=client_rect(hwnd)
    if not rect:
        print(json.dumps({'game_found':False}));return
    activate(hwnd);time.sleep(.6)
    with mss.mss()as sct:
        x,y,w,h=rect
        raw=np.asarray(sct.grab(dict(left=x,top=y,width=w,height=h)))[:,:,:3]
        imwrite(root/'game_before.png',raw)
        l,t,r,b=transform_box(fit_viewport(rect),LOBBY)
        footer=np.asarray(sct.grab(dict(left=l,top=t,width=r-l,height=b-t)))[:,:,:3]
        footer=cv2.resize(footer,(420,125),interpolation=cv2.INTER_AREA)
        imwrite(root/'footer_before.png',footer)
    print(json.dumps({'game_found':True,'foreground':foreground(hwnd),'rect':rect,'folder':str(root)},ensure_ascii=False))

if __name__=='__main__':main()
