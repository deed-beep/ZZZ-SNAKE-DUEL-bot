"""Short-lived obstacle memory; retained predictions are not observations."""

def recent(ball,now,limit=.8):
    return 0 <= now-ball['t'] <= limit

def predict(ball,now,after=0.):
    age=max(0.,now-ball['t'])
    # Limit extrapolation during a missing observation: the ball may rebound.
    horizon=min(age,.25)+max(0.,after)
    center=tuple(ball['p'][i]+ball['v'][i]*horizon for i in (0,1))
    uncertainty=min(20.,max(0.,age-.25)*32. + min(80.,ball.get("variation",0.))*max(0.,after)*.35)
    return center,uncertainty
