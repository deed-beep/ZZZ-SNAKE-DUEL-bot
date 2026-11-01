"""One reserved numbered match, immutable code snapshot, video and native evidence."""
import argparse,hashlib,json,queue,shutil,sys,threading,time,uuid
from pathlib import Path
import cv2

HERE=Path(__file__).resolve().parent
APP=HERE/'desktop_hooks';sys.path.insert(0,str(APP))
import app_paths
app_paths.ENGINE=HERE/'engine'
from app_paths import read_json,write_json
from app_settings import defaults
from app_engine_loader import install
from app_capture import Locator,AdaptiveVision,AdaptiveLobby
from app_windows import enable_dpi,activate,find_target,StopEvent
from opponent_deaths import OpponentDeaths

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--number',type=int,required=True)
    ap.add_argument('--attack',action='store_true');ap.add_argument('--release',type=float,default=45.)
    ap.add_argument('--retry-record')
    ap.add_argument('--source');ap.add_argument('--tag',default='r238 reproduction')
    ap.add_argument('--capture',choices=('gdi','dxgi'),default='dxgi')
    a=ap.parse_args();enable_dpi()
    if (HERE/'PAUSE_AUTOMATION').exists():
        raise RuntimeError('用户已暂停实机迭代；当前仅进行离线识别核实，不开新局。')
    if a.capture=='dxgi':
        global AdaptiveVision
        from app_capture_dxgi import DXGIVision
        AdaptiveVision=DXGIVision
    session=read_json(HERE/'session_20261026.json',{})
    if session and(session.get('status')!='active'or time.time()>session['deadline_unix']-100):
        raise RuntimeError('用户三小时截止时间已到或剩余时间不足一局，停止开局。')
    records=Path(r'D:\实机记录2')
    assert a.number>=201
    if a.retry_record:
        folder=Path(a.retry_record).resolve()
        assert folder.is_relative_to(records.resolve())and folder.name.startswith('round_%03d_'%a.number)
        old=read_json(folder/'opponent_deaths.json');assert not old['complete']and old['video_frames']<=2
        archive=folder/'preflight_failed_01';assert not archive.exists();archive.mkdir()
        for item in list(folder.iterdir()):
            if item==archive:continue
            target=archive/item.name
            assert item.resolve().is_relative_to(folder)and target.resolve().is_relative_to(folder)
            shutil.move(str(item),str(target))
    else:
        assert not list(records.glob('round_%03d_*'%a.number))
        folder=records/('round_%03d_'%a.number+time.strftime('%H%M%S'));folder.mkdir(parents=True)
    print('RECORD='+str(folder),flush=True)
    source=Path(a.source).resolve()if a.source else HERE/'engine'
    if not source.exists():shutil.copytree(APP/'engine',source,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    snapshot=folder/'code_before';shutil.copytree(source,snapshot,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    hooks=snapshot/'desktop_hooks';hooks.mkdir()
    for p in APP.glob('app*.py'):shutil.copy2(p,hooks/p.name)
    for p in HERE.glob('*.py'):shutil.copy2(p,snapshot/p.name)
    hashes={p.relative_to(snapshot).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()for p in snapshot.rglob('*')if p.is_file()}
    write_json(folder/'code_hashes.json',hashes)
    profile=defaults();profile['run'].update(matches=1,save_frames=3,start_delay=0)
    profile['controls']['release_seconds']=a.release
    write_json(folder/'profile.json',profile)
    tag=('长度>10，蛇身小包围圈/关门/截路/压迫，保留原转向控制'if a.attack else'第188局基线，增加对手死亡证据采集')
    (folder/'tag.txt').write_text(a.tag+'\n'+tag,encoding='utf8')
    catalog=read_json(APP/'parameter_catalog.json')
    install(snapshot,profile,catalog,folder)
    import bot,run_precise_candidate as entry,run_series
    from app_tray import Tray
    import app_runtime_control as control
    locator=Locator(profile['capture']);event=StopEvent(session.get('stop_event')or'Local\\AttackRound_'+uuid.uuid4().hex)
    tray=Tray(lambda action:event.set()if action in('stop','quit')else None)
    control.configure(event,profile,locator,folder/'status.json')
    death=OpponentDeaths();native=(folder/'opponents.jsonl').open('w',encoding='utf8',buffering=1)
    video_queue=queue.Queue(maxsize=90);frame_count=0;dropped=0;video_error=[]
    capture_stats=dict(backend=a.capture,fallbacks=0)
    def encoder():
        writer=cv2.VideoWriter(str(folder/'gameplay.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),15.,(928,800))
        if not writer.isOpened():video_error.append('Cannot open video writer')
        times=(folder/'video_frames.jsonl').open('w',encoding='utf8')
        try:
            while True:
                item=video_queue.get()
                if item is None:break
                index,stamp,image=item
                writer.write(cv2.cvtColor(image,cv2.COLOR_RGB2BGR));times.write(json.dumps(dict(frame=index,wall=stamp))+'\n')
        finally:writer.release();times.close()
    thread=threading.Thread(target=encoder,daemon=True);thread.start()
    class Vision(AdaptiveVision):
        def grab(self):
            nonlocal frame_count,dropped
            image=super().grab();frame_count+=1
            capture_stats['fallbacks']=int(getattr(self,'dxgi_fallbacks',0))
            try:video_queue.put_nowait((frame_count,time.perf_counter(),image.copy()))
            except queue.Full:dropped+=1
            return image
    class Perception(entry.Perception):
        _last_native_length=0
        def run(self,*args,**kwargs):
            snakes,items,flags=super().run(*args,**kwargs)
            red=snakes.get('red');self._last_native_length=int(red.length)if red else 0
            now=time.perf_counter()
            counts=death.update(snakes,now,flags['whiteout'])if control._data.get('engine_phase')=='PLAYING'else {}
            native.write(json.dumps(dict(wall=now,video_frame=frame_count,counts=counts,whiteout=bool(flags['whiteout']),
                snakes={k:dict(cells=[list(map(int,c))for c in sorted(s.cells)],pixels=int(s.n_px),length=int(s.length))for k,s in snakes.items()}))+'\n')
            return snakes,items,flags
    if a.attack:
        from opponent_attack import AttackMixin
        class Policy(AttackMixin,entry.Policy):pass
        bot.Policy=Policy
    else:bot.Policy=entry.Policy
    bot.Perception=Perception;bot.StateAnalysis=entry.StateAnalysis
    bot.Vision=lambda:Vision(locator);bot.LobbyDetector=lambda:AdaptiveLobby(locator)
    activate(find_target(profile['capture']))
    sys.argv=['run_series.py','--matches','1','--pause','0','--save-frames','3',
              '--capture-threads','1','--accel-mode','hold','--minutes','3']
    code=0
    try:run_series.main()
    except KeyboardInterrupt:code=130
    except Exception:
        import traceback;traceback.print_exc();code=1
    finally:
        video_queue.put(None);thread.join(timeout=20);native.close()
        counts={k:sum(e['kind']==k for e in death.events)for k in('blu','pur')}
        summary=dict(round=a.number,baseline=188,attack=a.attack,release_seconds=a.release,tag=a.tag,capture=a.capture,
            returncode=code,enemy_counts=counts,enemy_total=sum(counts.values()),events=death.events,
            video_frames=frame_count,video_dropped=dropped,video_errors=video_error,capture_stats=capture_stats,
            complete=bool(list((folder/'logs').glob('result_*.png'))))
        write_json(folder/'opponent_deaths.json',summary)
        shots=sorted((folder/'logs').glob('result_*.png'))
        if shots:shutil.copy2(shots[-1],folder/'result.png')
        control.finish('completed'if code==0 else'error');event.close();tray.close()
        print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    return code

if __name__=='__main__':raise SystemExit(main())
