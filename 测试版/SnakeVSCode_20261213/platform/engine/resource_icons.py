"""Verify an intact outlined icon rather than a cyan/green pickup sparkle."""
import cv2,numpy as np

def intact_icon(image,point,kind):
    if image is None:return None
    x,y=map(lambda v:int(round(v)),point)
    x0,y0=max(0,x-26),max(0,y-26)
    crop=image[y0:y+27,x0:x+27]
    if not crop.size:return None
    candidates=[]
    for threshold in (160,180):
        dark=np.uint8(crop.max(axis=2)<threshold)*255
        # At the physical board crop only, close the missing sliver of outline.
        # Keep the same area, shape and face-colour checks; never close an
        # arbitrary interior sparkle or snake outline.
        clipped=False
        if x0==0 and x<26:dark[:,0]=255;clipped=True
        if y0==0 and y<26:dark[0,:]=255;clipped=True
        if x+27>=image.shape[1] and image.shape[1]-x<=26:dark[:,-1]=255;clipped=True
        if y+27>=image.shape[0] and image.shape[0]-y<=26:dark[-1,:]=255;clipped=True
        contours,hierarchy=cv2.findContours(dark,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
        if hierarchy is None:continue
        for contour,h in zip(contours,hierarchy[0]):
            if h[3]<0 or cv2.pointPolygonTest(contour,(float(x-x0),float(y-y0)),False)<0:continue
            area=cv2.contourArea(contour);bx,by,w,hh=cv2.boundingRect(contour)
            fill=area/max(1,w*hh)
            if kind=='bean':valid=140<=area<=900 and .40<=fill<=.82 and .45<=w/max(1,hh)<=1.15 and w>=10 and hh>=16
            elif kind=='dia':valid=90<=area<=1100 and .44<=fill<=.86 and max(w,hh)/max(1,min(w,hh))<=1.6
            else:valid=220<=area<=1400 and (.78 if clipped else .65)<=fill<=.98 and max(w,hh)/max(1,min(w,hh))<=1.5
            if valid:
                inside=np.zeros(crop.shape[:2],np.uint8);cv2.drawContours(inside,[contour],-1,1,-1)
                rgb=crop.astype(np.int16);r,g,b=(rgb[...,i] for i in (0,1,2))
                colored=(((r>170)&(g>120)&(r-b>45)&(g-b>25)) if kind=='bean' else
                         ((b>160)&(g>140)&(b-r>40)&(g-r>20)) if kind=='dia' else
                         ((r>170)&(r-g>35)&(r-b>25)) if kind=='slow' else ((g>170)&(g-r>20)&(g-b>15)))
                valid=float((colored&(inside>0)).sum())/max(1,int(inside.sum()))>=.20
            if valid:
                moment=cv2.moments(contour)
                candidates.append(dict(pixel=(x0+moment['m10']/max(1.,moment['m00']),y0+moment['m01']/max(1.,moment['m00'])),
                                       area=round(area,2),fill=round(fill,3),threshold=threshold,clipped=clipped))
    return candidates[0] if candidates else None
