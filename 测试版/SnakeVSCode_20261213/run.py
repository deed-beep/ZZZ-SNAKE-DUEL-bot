"""VS Code launcher. No input is sent unless --live is explicitly supplied."""
from pathlib import Path
import argparse,ctypes,datetime,json,os,subprocess,sys,time,traceback
from contextlib import redirect_stdout,redirect_stderr
from ctypes import wintypes as W

BASE=Path(__file__).resolve().parent
RUNTIME=BASE/'platform'/'runtime'
sys.path.insert(0,str(RUNTIME))
from recognition_cpu import game_pid,CoreSession
PROFILES=json.loads((BASE/'profiles.json').read_text('utf8'))

def elevate(folder):
    class ExecuteInfo(ctypes.Structure):
        _fields_=[('cbSize',W.DWORD),('mask',W.ULONG),('hwnd',W.HWND),('verb',W.LPCWSTR),
          ('file',W.LPCWSTR),('params',W.LPCWSTR),('cwd',W.LPCWSTR),('show',ctypes.c_int),
          ('instance',W.HINSTANCE),('idList',ctypes.c_void_p),('cls',W.LPCWSTR),
          ('key',W.HKEY),('hot',W.DWORD),('icon',W.HANDLE),('process',W.HANDLE)]
    cmd=['-B','-u','-X','utf8',str(BASE/'run.py'),*sys.argv[1:],'--worker',folder.name]
    info=ExecuteInfo()
    info.cbSize=ctypes.sizeof(info);info.mask=0x40;info.verb='runas'
    info.file=sys.executable;info.params=subprocess.list2cmdline(cmd);info.cwd=str(BASE);info.show=0
    print('需要管理员权限检查游戏的物理核心隔离。请确认 Windows 提示。')
    if not ctypes.windll.shell32.ShellExecuteExW(ctypes.byref(info)):
        raise RuntimeError('未获得管理员权限。也可用管理员 VS Code 启动。')
    k=ctypes.windll.kernel32
    h=W.HANDLE(info.process)
    pos=0
    try:
        while True:
            state=k.WaitForSingleObject(h,300)
            log=folder/'run.log'
            if log.exists():
                with log.open('rb') as f:
                    f.seek(pos);chunk=f.read()
                if chunk:
                    print(chunk.decode('utf8','replace'),end='',flush=True);pos+=len(chunk)
            if state==0:break
            if state!=258:raise RuntimeError('读取运行进程状态失败，请查看 run.log')
        code=W.DWORD()
        if not k.GetExitCodeProcess(h,ctypes.byref(code)):raise ctypes.WinError()
        return int(code.value)
    except KeyboardInterrupt:
        (folder/'STOP').touch()
        print('已申请停止。实机也可直接按 ESC。')
        return 130
    finally:k.CloseHandle(h)

class Tee:
    def __init__(self,*streams):self.streams=streams
    def write(self,s):
        for f in self.streams:
            if f is not None:f.write(s);f.flush()
        return len(s)
    def flush(self):
        for f in self.streams:
            if f is not None:f.flush()

def run(args,folder):
    import msvcrt
    with (BASE/'runs'/'.active').open('a+b') as lock:
        lock.seek(0)
        try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:raise RuntimeError('本包已有任务在运行，请先等它退出。')
        with CoreSession(requested_cores=5) as cores:
            if args.live and not cores.pid:raise RuntimeError('请先进入蛇对蛇的匹配大厅。')
            info=PROFILES[args.profile]
            root=BASE/'versions'/args.profile
            required=[root/p for p in json.loads((BASE/'weights.sha256.json').read_text('utf8'))[args.profile]]
            required+=[BASE/'platform'/p for p in ('bin/ffmpeg.exe','第521局原始配置.json',
                'engine/assets/start_template.png','engine/assets/result_screen.png','engine/assets/lobby_footer.png',
                'engine/assets/finish_word.png','app_assets/lobby_waiting_footer.png','runtime/match_video.py')]
            if not args.live:
                required+=[BASE/'reference'/p for p in ('对局.mkv','录像复查.json','GPU决策实机.jsonl','结算.png')]
            missing=[str(p) for p in required if not p.is_file()]
            if missing:raise FileNotFoundError('请完整解压整个项目。缺少文件 '+', '.join(missing))
            sys.path.insert(0,str(BASE/'versions'/args.profile))
            print('版本',info['title'],'模式','实机' if args.live else '离线回放','计划局数',args.rounds)
            print('输出目录',folder)
            from global_match import batch
            return batch(cores,info,args.rounds,args.live,folder)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('profile',choices=PROFILES)
    p.add_argument('--rounds',type=int,choices=[1,5],default=1)
    m=p.add_mutually_exclusive_group(required=True)
    m.add_argument('--live',action='store_true');m.add_argument('--check',action='store_true')
    p.add_argument('--worker',help=argparse.SUPPRESS)
    args=p.parse_args()
    if args.worker and (Path(args.worker).name!=args.worker or not args.worker.startswith(args.profile+'_')):
        p.error('invalid job name')
    tag=args.worker or args.profile+'_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    folder=BASE/'runs'/tag
    folder.mkdir(parents=True,exist_ok=bool(args.worker))
    if not args.worker and game_pid() and not ctypes.windll.shell32.IsUserAnAdmin():
        return elevate(folder)
    with (folder/'run.log').open('w',encoding='utf8',buffering=1) as log:
        output=Tee(log,None if args.worker else sys.stdout)
        with redirect_stdout(output),redirect_stderr(output):
            try:
                rc=run(args,folder)
                print('任务结束，已退出核心隔离。')
                return rc
            except KeyboardInterrupt:
                print('已中断。');return 130
            except Exception:traceback.print_exc();return 1

if __name__=='__main__':sys.exit(main())
