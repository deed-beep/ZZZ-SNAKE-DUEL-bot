"""Conservative late-game collection guard; attacks remain independently ranked."""
from config import CELL
from long_strategy_geometry import head_crossing
from ball_memory import recent,predict


def rejection(kind, path, red, elapsed, balls, heads, now, speed):
    if kind not in ('dia', 'bean', 'grn', 'pressure'):
        return None
    # Nearby observed balls can have unknown or noisy velocity. This is a
    # collection margin, not an assertion about the game's collision mask.
    for ball in balls:
        if not recent(ball,now):
            continue
        (bx,by),uncertainty=predict(ball,now)
        for x,y in path[1:]:
            if max(abs((x+.5)*CELL-bx),abs((y+.5)*CELL-by)) <= 2.5*CELL+uncertainty:
                return 'near_ball'
    if kind != 'pressure' and red.length >= 20 and elapsed >= 45. and head_crossing(path,red.head_px,speed,heads,now):
        return 'head_crossing'
    return None
