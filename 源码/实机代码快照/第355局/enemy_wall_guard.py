"""Detect sustained one-cell corridors between an enemy body and the wall."""
from config import COLS,ROWS

def blocked_corridor(path,enemy_cells):
    enemy={tuple(c) for c in enemy_cells}
    run=0;last_side=None
    for a,b in zip(path,path[1:]):
        ax,ay=a; x,y=b;side=None
        if x==0 and ax==0:side=(1,y)
        elif x==COLS-1 and ax==COLS-1:side=(COLS-2,y)
        elif y==0 and ay==0:side=(x,1)
        elif y==ROWS-1 and ay==ROWS-1:side=(x,ROWS-2)
        edge=(x==0,x==COLS-1,y==0,y==ROWS-1)
        if side in enemy and edge==last_side:run+=1
        elif side in enemy:run=1
        else:run=0
        last_side=edge
        if run>=2:return True
    return False
