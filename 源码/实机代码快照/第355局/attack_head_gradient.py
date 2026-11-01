"""Enemy head colour gradient plus actual body endpoints; strategy only."""
import numpy as np
DIRS=((1,0),(-1,0),(0,1),(0,-1))

def refine_heads(image,snakes,heads,now):
    result=dict(heads)
    for kind in('blu','pur'):
        snake=snakes.get(kind);cells={tuple(map(int,c))for c in snake.cells}if snake else set()
        if not cells:
            result.pop(kind,None);continue
        ends=[]
        for cell in cells:
            neighbors=[(cell[0]+d[0],cell[1]+d[1])for d in DIRS if(cell[0]+d[0],cell[1]+d[1])in cells]
            if len(neighbors)!=1:continue
            x,y=cell;patch=image[y*32:(y+1)*32,x*32:(x+1)*32]
            if patch.size==0:continue
            r,g,b=[patch[...,i].astype(float)for i in(0,1,2)]
            mask=(b>150)&(b>r*1.25)&(b>g*1.25)
            if kind=='pur':mask&=(r>45)&(r>b*.23)
            else:mask&=(r<60)
            if np.count_nonzero(mask)<35:continue
            ratio=(g if kind=='blu'else r)/np.maximum(1.,b)
            score=float(np.median(ratio[mask]));neighbor=neighbors[0]
            d=tuple(cell[i]-neighbor[i]for i in(0,1))
            ys,xs=np.nonzero(mask);xs=xs+x*32;ys=ys+y*32
            axis=xs if d[0]else ys;sign=d[0]or d[1]
            point=[float(np.median(xs)),float(np.median(ys))]
            point[0 if d[0]else 1]=float(axis.min()if sign<0 else axis.max())-sign*14
            ends.append((score,cell,d,tuple(point)))
        ends.sort(key=lambda row:row[0])
        if len(ends)>=2 and ends[1][0]-ends[0][0]>=.075:
            score,cell,d,point=ends[0];old=heads.get(kind,{})
            result[kind]=dict(cell=tuple(int(v//32)for v in point),pixel=point,direction=d,
                speed=old.get('speed',140.),at=now,gradient_witness=True,gradient_margin=round(ends[1][0]-score,3))
        elif kind in result:
            point=result[kind].get('pixel',tuple((v+.5)*32 for v in result[kind]['cell']))
            separation=min(abs(point[0]-(c[0]+.5)*32)+abs(point[1]-(c[1]+.5)*32)for c in cells)
            if separation>48:result.pop(kind,None)
    return result
