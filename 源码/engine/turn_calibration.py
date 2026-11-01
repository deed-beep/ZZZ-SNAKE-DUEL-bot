"""Small, mode-separated adjustments from repeated witnessed turn errors."""
from collections import deque


class TurnCalibrator:
    def __init__(self):
        self.samples={}
        self.last_change={}

    def update(self,mode,lead,error,at,eligible,phase='early'):
        if not eligible or abs(error)>40:
            return lead,None
        key=(mode,phase)
        samples=self.samples.setdefault(key,deque(maxlen=8))
        if at<self.last_change.get(key,-1e9):
            self.last_change.pop(key,None)
        while samples and (at-samples[0][0]>10. or at<samples[0][0]):
            samples.popleft()
        # A sub-half-cell residual has too little evidence to choose a side.
        samples.append((at,1 if error>=16 else -1 if error<=-16 else 0))
        if len(samples)<(5 if phase=='early' else 4) or at-self.last_change.get(key,-1e9)<1.5:
            return lead,None
        votes=[v for _,v in samples]
        recent=votes[-(5 if phase=='early' else 4):]
        positive=sum(x>0 for x in recent);negative=sum(x<0 for x in recent)
        sign=1 if positive>=3 and negative<=1 else -1 if negative>=3 and positive<=1 else 0
        sparse=False
        if not sign and len(votes)>=6:
            # Snapping to a grid centre hides small residuals. Several clean
            # turns therefore need not erase repeated full-cell errors, but
            # conflicting evidence must prevent this weaker adjustment.
            positive=sum(x>0 for x in votes);negative=sum(x<0 for x in votes)
            sign=1 if positive>=3 and negative==0 else -1 if negative>=3 and positive==0 else 0
            sparse=bool(sign)
        if not sign:return lead,None
        updated=max(.07,min(.32,lead+sign*(.004 if sparse or phase=='late' else .008)))
        evidence=dict(mode=mode,phase=phase,at=round(at,3),votes=votes,old=round(lead,4),new=round(updated,4),direction='earlier' if sign>0 else 'later')
        samples.clear();self.last_change[key]=at
        return updated,evidence
