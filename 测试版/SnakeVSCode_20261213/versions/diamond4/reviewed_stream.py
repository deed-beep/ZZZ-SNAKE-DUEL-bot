"""Time-aligned CNN head detector, with the original 18-way model for the rest of the board."""
from collections import deque
from pathlib import Path
import json
import numpy as np
import torch
from heads_cnn import Heads,pixels,LAGS
from head_inputs import paired_pixels,aug,restore

ART=Path(__file__).resolve().parent/'交付'/'三轮蛇头CNN'

def red_margins(grid,raw):
    """Convert the joint direction/cell softmax to per-tile competing scores."""
    z=raw-raw.max()
    total=float(np.exp(z).sum())
    logp=z-np.log(total)
    # Low-confidence candidates retain the old evidence instead of forcing a red
    # head on a blank board. The correction and action layers are unchanged.
    if total<=4.0:
        others=np.maximum(grid[0],grid[5:].max(0))
        grid[1:5]=others+np.clip(1.8*logp+3.0,-15,3.)
        return True
    return False

def rival_margins(grid,raw,presence):
    """Only score a colour if the CNN also sees its body. Preserve existing obstacles."""
    ids=raw.argmax(1)
    prob=1./np.exp(raw-raw.max(1,keepdims=True)).sum(1)
    active=(presence>=.15)
    old=grid.argmax(0)
    # Reclassify displaced heads as solid body instead of opening a route.
    rival=(old>=5)&(old<=8)
    grid[11,rival]=np.maximum(grid[11,rival],grid[5:9].max(0)[rival])
    other=np.maximum(grid[:5].max(0),grid[9:].max(0))
    grid[5:9]=np.minimum(grid[5:9],other-3.)
    for n in np.argsort(prob):
        if not active[n]:continue
        d,k=divmod(int(ids[n]),725)
        y,x=divmod(k,29)
        if 1<=old[y,x]<=4 or old[y,x]>=16:continue
        grid[5+d,y,x]=other[y,x]+3.+2.*float(prob[n])
    return active

class ReviewedStream:
    def __init__(self,base,mode='validated',config=None):
        self.base=base;self.device=base.device
        self.motion=None
        self.context=None
        self.direct=mode in ('motion','motion_val','context','context_val')
        base_mode={'motion':'full','motion_val':'validated','context':'full','context_val':'validated'}.get(mode,mode)
        if config is None:config=json.loads((ART/'运行选择.json').read_text(encoding='utf8'))[base_mode]
        self.mode=mode;self.tag=config['tag'];self.mirror=config.get('mirror',False)
        ck=torch.load(ART/(self.tag+'.pt'),map_location='cpu',weights_only=True)
        if list(LAGS)!=ck['lag'] or (base_mode=='full')!=ck['full']:raise ValueError('权重与输入配置不一致')
        self.extra=ck['extra']
        self.lead=ck.get('lead',.5)
        self.net=Heads(in_channels=88 if self.extra else 80,skip=ck.get('skip',False))
        self.net.load_state_dict(ck['state'])
        self.net.to(device=self.device,memory_format=torch.channels_last).eval()
        from head_presence import Presence
        self.presence=Presence().to(self.device).eval()
        self.presence.load_state_dict(torch.load(ART/(self.tag+'_presence.pt'),map_location='cpu',weights_only=True))
        self.align=None
        if 'align' in ck:
            from head_align import Align
            self.align=Align().to(self.device).eval()
            self.align.load_state_dict(ck['align'])
        if self.direct:
            from head_motion13 import Motion13,LAGS13
            m=torch.load(ART/('motion_full.pt' if ck['full'] else 'motion_val.pt'),map_location='cpu',weights_only=True)
            assert m['lags']==LAGS13 and m['full']==ck['full']
            self.motion=Motion13().to(device=self.device,memory_format=torch.channels_last).eval()
            self.motion.load_state_dict(m['state'])
            self.motion_lags=LAGS13
            self.tag+='+motion13'
            if mode.startswith('context'):
                from head_context13 import Context13,TIMES
                c=torch.load(ART/('context_full.pt' if ck['full'] else 'context_val.pt'),map_location='cpu',weights_only=True)
                assert c['lags']==TIMES and c['full']==ck['full'] and TIMES[:4]==LAGS13[1:]
                self.context=Context13().to(device=self.device,memory_format=torch.channels_last).eval()
                self.context.load_state_dict(c['state'])
                self.motion_lags=(0,)+TIMES
                self.tag+='+context13'
            self.prev_maps=torch.zeros((len(self.motion_lags)-1,4,25,29),device=self.device)
            self.motion_dt=torch.zeros((1,len(self.motion_lags)),device=self.device)
        self.graph=None
        if self.device.type=='cuda' and config.get('graph',True):
            self._prepare_graph()
        self.reset_stream()

    def _forward(self,seq,dt):
        eye=seq[:,0,:,:,80:]
        if self.mirror:
            seq=torch.cat([aug(seq,f) for f in range(4)])
            dt=dt.expand(4,-1)
        with torch.autocast('cuda',dtype=torch.float16,enabled=self.device.type=='cuda'):
            out=self.net(seq,dt)
        if self.mirror:out=sum(restore(out[k:k+1],k) for k in range(4))/4
        if self.align is not None:
            out[:,:4]=self.align(out[:,:4],out[:,16:17],eye)
        presence=self.presence(out).sigmoid()[0]
        if self.motion is not None:
            current=out[0,:4]
            maps=torch.cat([current[None],self.prev_maps],0)
            maps=torch.where((self.motion_dt[0]==0)[:,None,None,None],current[None],maps)
            with torch.autocast('cuda',dtype=torch.float16,enabled=self.device.type=='cuda'):
                from head_motion13 import spatial_head
                refined=spatial_head(current[None],self.motion(maps[None,:5],self.motion_dt[:,:5]))[0]
                if self.context is not None:
                    from head_context13 import combine
                    support=self.context(maps[None,1:],self.motion_dt[:,1:])
                    refined=combine(refined[None],support)[0]
            return torch.cat([refined,out[0,4:16],presence[:,None,None].expand(3,25,29),current])
        return torch.cat([out[0,:16],presence[:,None,None].expand(3,25,29)])

    @torch.inference_mode()
    def _prepare_graph(self):
        # Only the per-frame network is captured. Timestamps and history remain dynamic.
        self.input=torch.zeros((1,4,25,29,self.net.c),device=self.device,dtype=torch.uint8)
        self.gaps=torch.zeros((1,4),device=self.device)
        stream=torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4):self._forward(self.input,self.gaps)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=stream):
            self.result=self._forward(self.input,self.gaps)

    def reset_stream(self):
        self.map_history=deque(maxlen=96)
        self.history=deque(maxlen=40);self.telemetry=None

    def logits_rgb(self,rgb):
        # Compatibility with the existing warm-up. Never carry it into a match.
        self.reset_stream()
        try:return torch.from_numpy(self.stream_logits(rgb,0.)).to(self.device)
        finally:self.reset_stream()

    @torch.inference_mode()
    def stream_logits(self,rgb,stamp):
        if not np.isfinite(stamp):raise ValueError('时间戳无效')
        if self.history and not 0<stamp-self.history[-1][0]<=150:self.reset_stream()
        board=self.base.logits_rgb(rgb).float()
        x=pixels(torch.from_numpy(np.require(rgb,requirements=['C','W'])).to(self.device)[None])
        if self.extra:
            eye=torch.from_numpy(paired_pixels(rgb,self.lead)).to(self.device)
            x=torch.cat([x,eye[None]],3)
        self.history.append((stamp,x[0]))
        frames=[next((r for r in reversed(self.history) if r[0]<=stamp-l+.0001),self.history[0]) for l in LAGS]
        delay=[float(stamp-r[0]) for r in frames]
        seq=torch.stack([r[1] for r in frames])[None]
        dt=torch.tensor([delay],dtype=torch.float32,device=self.device)
        if self.motion is not None:
            gaps=[0.]
            if self.map_history:
                past=[next((r for r in reversed(self.map_history) if r[0]<=stamp-l+.0001),self.map_history[0]) for l in self.motion_lags[1:]]
                self.prev_maps.copy_(torch.stack([p[1] for p in past]))
                gaps.extend(float(stamp-p[0]) for p in past)
            else:gaps.extend([0.]*(len(self.motion_lags)-1))
            self.motion_dt.copy_(torch.tensor([gaps],dtype=torch.float32,device=self.device))
        if self.graph is None:
            raw=self._forward(seq,dt)
        else:
            self.input.copy_(seq);self.gaps.copy_(dt)
            self.graph.replay()
            raw=self.result
        if self.motion is not None:
            # Clone graph outputs before the next replay. Never feed a refined prediction back.
            self.map_history.append((stamp,raw[19:23].clone()))
        # One synchronous return for the old grid and all four heads.
        values=torch.cat([board,raw],0).cpu().numpy()
        board=values[:18];raw=values[18:34].reshape(4,-1)
        chosen=raw.argmax(1);prob=1./np.exp(raw-raw.max(1,keepdims=True)).sum(1)
        used=red_margins(board,raw[0].reshape(4,25,29))
        rival=rival_margins(board,raw[1:],values[34:37,0,0])
        self.telemetry={'model':self.tag,'dt_ms':delay,'used':used,
          'rival_evidence':rival.tolist(),
          'candidates':[[int(v%29),int(v%725//29),int(v//725)+1,round(float(c),5)] for v,c in zip(chosen,prob)]}
        if self.motion is not None:
            before=values[37:41].reshape(-1)
            k=int(before.argmax())
            self.telemetry.update(motion_ms=gaps,base=[k%29,k%725//29,k//725+1,round(float(1/np.exp(before-before[k]).sum()),5)])
        return board
