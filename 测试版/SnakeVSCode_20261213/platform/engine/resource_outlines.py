"""Current outlined resource faces, including board-clipped outlines."""
import cv2,numpy as np
from resource_icons import intact_icon

def resources(image,kinds=('dia','grn')):
    found={};checked=set()
    for threshold in (160,180):
        dark=cv2.inRange(image,(0,0,0),(threshold-1,)*3)
        dark[0,:]=dark[-1,:]=255;dark[:,0]=dark[:,-1]=255
        contours,hierarchy=cv2.findContours(dark,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
        if hierarchy is None:continue
        for contour,h in zip(contours,hierarchy[0]):
            if h[3]<0:continue
            area=cv2.contourArea(contour);x,y,w,hh=cv2.boundingRect(contour);fill=area/max(1,w*hh)
            if not(90<=area<=1400 and .44<=fill<=.98 and max(w,hh)/max(1,min(w,hh))<=1.6):continue
            moment=cv2.moments(contour)
            point=(moment['m10']/max(1.,moment['m00']),moment['m01']/max(1.,moment['m00']))
            # A yellow bean's inner outline is not a cyan/green face. Test the
            # actual contour interior cheaply before invoking local recovery.
            # Pixels in the surrounding cyan floor are deliberately excluded.
            inside=np.zeros((hh,w),np.uint8)
            cv2.drawContours(inside,[contour-np.array([[[x,y]]])],-1,1,-1)
            rgb=image[y:y+hh,x:x+w].astype(np.int16);r,g,b=(rgb[...,i] for i in (0,1,2))
            for kind in kinds:
                colored=((b>160)&(g>140)&(b-r>40)&(g-r>20)) if kind=='dia' else ((g>170)&(g-r>20)&(g-b>15))
                if int((colored&(inside>0)).sum())<.10*max(1,int(inside.sum())):continue
                identity=(kind,int(point[0]//8),int(point[1]//8))
                if identity in checked:continue
                checked.add(identity)
                icon=intact_icon(image,point,kind)
                if icon is None:continue
                cell=tuple(int(v//32) for v in icon['pixel']);key=(kind,*cell)
                if key not in found or icon['area']>found[key]['area']:found[key]=dict(icon,kind=kind,cell=cell)
    return list(found.values())
