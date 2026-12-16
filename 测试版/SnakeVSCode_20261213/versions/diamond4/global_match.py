"""Shared single/five-round runner for one frozen profile."""
import sys,time,json,ctypes
from pathlib import Path
from contextlib import closing
import cv2,torch
BASE=Path(__file__).resolve().parents[2]
LIVE=BASE/'platform'
sys.path.insert(0,str(LIVE/'capture_deps'))

def write(path,value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False),'utf8')
    tmp.replace(path)

def settled(folder,cores):
    from app_capture import AdaptiveVision,Locator
    from game_start import GameDetector
    cfg=json.loads((LIVE/'第521局原始配置.json').read_text('utf8'))['capture']
    with closing(AdaptiveVision(Locator(cfg))) as cam:
        time.sleep(1.6);cores.verify()
        image=cam.grab()
        if GameDetector().menu_kind(image) in ('result','scoreboard'):
            cv2.imencode('.png',cv2.cvtColor(image,cv2.COLOR_RGB2BGR))[1].tofile(str(folder/'最终结算.png'))

def offline(loop,cores,n):
    import av
    from board_stream import sample_board
    from run_decision import virtual_receipt
    ref=BASE/'reference'
    start=json.loads((ref/'录像复查.json').read_text('utf8'))['start_video_s']+3+n*4
    count=0;decisions=0
    with av.open(str(ref/'对局.mkv')) as video:
        track=video.streams.video[0];track.codec_context.thread_count=2
        video.seek(int((start-.15)/track.time_base),stream=track,backward=True)
        last=-1
        for idx,frame in enumerate(video.decode(track)):
            if idx%30==0:cores.verify()
            if frame.pts is None:continue
            t=float(frame.pts*track.time_base)
            if t<start or t<=last:continue
            last=t
            image=frame.to_ndarray(format='bgr24')
            rgb=sample_board(image)
            loop.policy.native_image=cv2.resize(cv2.cvtColor(image,cv2.COLOR_BGR2RGB),(928,800),interpolation=cv2.INTER_AREA)
            loop.policy.match_elapsed=t-start+3+n*4
            loop.policy.replay_lag=.024
            result=loop.frame(rgb,t*1000,virtual_receipt)
            if count==0 and any(loop.initial.telemetry['dt_ms']+loop.initial.telemetry.get('motion_ms',[])):
                raise RuntimeError('新局首帧未清空历史')
            count+=1
            if result and result[2] is not None:decisions+=1
            if count==90:break
    if count!=90 or not decisions:raise RuntimeError('样例解码或推理异常')
    return {'frames':count,'decisions':decisions,'stats':dict(loop.policy.stats),'model':loop.initial.tag,
            'resource':getattr(loop.policy,'resource_mode','original'),'post':loop.policy.alignment}

@torch.inference_mode()
def check_recorded_features(policy,cores):
    from board_route_search import LEGAL
    from global_cfc import WIDTH
    from global_metrics import measure
    from summarize_live120 import summarize_gpu
    folder=BASE/'reference'
    assert measure(folder)['per_match']==40
    summarize_gpu(folder)
    state=torch.zeros(1,3,WIDTH)
    last=None;facing=None
    n=dirs=buttons=same=0
    with (folder/'GPU决策实机.jsonl').open(encoding='utf8') as f:
        for line in f:
            row=json.loads(line)
            if row.get('match_elapsed',0)>=60:break
            entry=row.get('global_cfc')
            if not entry:continue
            if n%100==0:cores.verify()
            stamp=row['capture_ms'];heading=row['head']['state_id']-1
            dt=25 if last is None else stamp-last
            if heading!=facing or not 0<dt<=150:state.zero_()
            last,facing=stamp,heading
            scores,button,state=policy.net(torch.tensor([entry['features']]),state,min(6.,max(0.,dt/25)))
            dirs+=int(LEGAL[heading][scores[0].argmax().item()]+1==entry['raw_direction'])
            buttons+=int((button.item()>=0)==entry['requested_a'])
            same+=int([round(a,3) for a in scores[0].tolist()]==entry['scores'])
            n+=1
    return dict(rows=n,direction=dirs,boost=buttons,rounded_scores=same)

def batch(cores,info,rounds,live,out):
    cv2.setNumThreads(min(3,cores.cores));torch.set_num_threads(1)
    if not torch.cuda.is_available():raise RuntimeError('必须使用可用的 CUDA 版 PyTorch 和 NVIDIA GPU。')
    print('Python',sys.version.split()[0],'torch',torch.__version__,'GPU',torch.cuda.get_device_name())
    from run_decision import GridControlLoop,GridRecognizer,run_live
    from engine_loader import install
    install(LIVE/'engine')
    from global_policy import GlobalPolicy
    from reviewed_stream import ReviewedStream
    from global_metrics import measure
    from summarize_live120 import summarize_gpu
    from game_start import GameDetector
    from app_capture import AdaptiveLobby
    from app_capture_dxgi import DXGIVision
    import match_video, input_pad, mss, vgamepad, dxcam, av
    detector=GameDetector()
    if detector.tpl is None or detector.result_tpl is None:raise RuntimeError('未找到开局或结算模板')
    if not (LIVE/'bin'/'ffmpeg.exe').is_file():raise FileNotFoundError('缺少 FFmpeg')
    recognizer=ReviewedStream(GridRecognizer(),info['vision'])
    if recognizer.tag!=info['weights']:raise ValueError('识别模型与版本不符')
    print('识别模型',recognizer.tag,'策略',info['resource'],'转向',info['alignment'])
    report={'profile':info,'live':live,'requested':rounds,'completed':0,'rounds':[]}
    write(out/'汇总.json',report)
    for n in range(rounds):
        cores.verify()
        if (out/'STOP').exists() or (live and ctypes.windll.user32.GetAsyncKeyState(0x1B)&0x8000):return 130
        policy=GlobalPolicy('v3')
        policy.alignment=info['alignment']
        if hasattr(policy,'resource_mode'):
            policy.resource_mode=info['resource']
            policy.rival_mode='original'
        if getattr(policy,'resource_mode','original')!=info['resource']:raise RuntimeError('资源策略不匹配')
        if n==0 and not live and info['vision']=='full':
            report['reference']=check_recorded_features(policy,cores)
            print('原局特征重算',report['reference'])
        recognizer.reset_stream()
        loop=GridControlLoop(policy,recognizer)
        name=f'round_{n+1:02d}'
        path=out/name
        print(f'第 {n+1}/{rounds} 局',name)
        if live:
            run_live(68,loop,cores,match=True,record_dir=path,rules=True)
            cores.verify()
            trace=path/'GPU决策实机.jsonl'
            rows=[json.loads(s) for s in trace.read_text('utf8').splitlines() if s]
            if not rows or rows[-1]['event']=='stopped' or not (path/'结算.png').exists():
                print('已中断或未识别完整结算，停止续局。',rows[-1].get('reason') if rows else 'no start')
                return 2
            stats=summarize_gpu(path)
            stats['whiteout_events']=stats.pop('deaths')
            stats['lnn']=dict(policy.stats)
            metrics=measure(path)
            stats.update(info)
            stats['metrics_60s']=metrics
            stats['pickups']=metrics['pickups'] if metrics else dict(policy.pickups)
            write(path/'全局评估.json',stats)
            settled(path,cores)
            record={'folder':name,'pickups':stats['pickups'],'rate':metrics['per_minute'] if metrics else None,
                    'whiteout_events':stats['whiteout_events'],'final_image':(path/'最终结算.png').exists()}
        else:
            path.mkdir()
            record=offline(loop,cores,n)
            if info['resource']=='diamond4' and not record['stats'].get('diamond_preferred'):
                print('该片段没有满足采钻条件的决策帧')
            write(path/'回放核对.json',record)
        print(record)
        report['rounds'].append(record)
        report['completed']=n+1
        write(out/'汇总.json',report)
    return 0
