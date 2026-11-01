"""Conservative disappear/respawn evidence, not one-frame color-mask losses."""
class OpponentDeaths:
    minimum_absence=3.2
    respawn_confirmation=.30
    def __init__(self):
        self.states={k:dict(armed=False,seen_since=None,peak=0,low_since=None,missing_since=None,
                            old_cells=set(),last_good=0.,respawn_since=None,occluded=False,normal_missing=0.)for k in('blu','pur')}
        self.events=[];self.previous_now=None;self.previous_whiteout=False

    def update(self,snakes,now,whiteout=False):
        dt=min(.25,max(0.,now-self.previous_now))if self.previous_now is not None else 0.
        was_whiteout=self.previous_whiteout;self.previous_now=now;self.previous_whiteout=bool(whiteout)
        if whiteout:
            # Red's full-screen death wash can erase both enemies at once.
            # Never promote that camera occlusion into an enemy kill.
            for state in self.states.values():
                if state['armed']:
                    if state['missing_since']is None:state['missing_since']=now
                    state.update(occluded=True,respawn_since=None)
            return {k:sum(e['kind']==k for e in self.events)for k in self.states}
        for kind,s in self.states.items():
            snake=snakes.get(kind)
            cells=set(snake.cells)if snake else set()
            n=len(cells);pixels=int(snake.n_px)if snake else 0
            present=n>=3 and pixels>=200
            if not s['armed']:
                if present:
                    if s['seen_since']is None:s['seen_since']=now
                    if now-s['seen_since']>=.45:s['armed']=True;s['peak']=n
                else:s['seen_since']=None
                if present:s['old_cells']=cells;s['last_good']=now
                continue
            if not present:
                if s['missing_since']is None:s['missing_since']=now
                if not was_whiteout:s['normal_missing']+=dt
                s['respawn_since']=None
                continue
            absent=(now-s['missing_since'])if s['missing_since']is not None else 0.
            if absent>8.5:
                s.update(armed=False,seen_since=now,missing_since=None,respawn_since=None,old_cells=cells,occluded=False,normal_missing=0.)
                continue
            disconnected=len(cells&s['old_cells'])<.5*min(max(1,len(s['old_cells'])),max(1,n))
            occlusion_proved=not s['occluded']or(absent>=4. and s['normal_missing']>=1.)
            # Measured respawn is about five seconds. A one-second colour
            # fragment gap cannot be another death/respawn (r246 purple).
            if absent>=self.minimum_absence and occlusion_proved and n<=12 and (disconnected or absent>=4.):
                if s['respawn_since']is None:s['respawn_since']=now
                if now-s['respawn_since']>=self.respawn_confirmation:
                    event=dict(kind=kind,death_at=s['missing_since'],respawn_at=now,
                               absence_seconds=round(absent,3),before_cells=len(s['old_cells']),respawn_cells=n,
                               crossed_red_whiteout=bool(s['occluded']),normal_missing_seconds=round(s['normal_missing'],3),
                               evidence='native_disappearance_then_compact_respawn',confirmed=True)
                    self.events.append(event)
                    print('[enemy death] '+str(event),flush=True)
                    s.update(peak=n,missing_since=None,respawn_since=None,old_cells=cells,last_good=now,occluded=False,normal_missing=0.)
            else:
                # Ordinary body movement/flash recovery is not a death.
                s.update(missing_since=None,respawn_since=None,old_cells=cells,last_good=now,occluded=False,normal_missing=0.)
                s['peak']=max(s['peak'],n)
        return {k:sum(e['kind']==k for e in self.events)for k in self.states}
