"""Replay the closed loop or attach it to a foreground Snake-vs-Snake match."""

import argparse
from contextlib import ExitStack, closing
import ctypes
from ctypes import wintypes
import json
from pathlib import Path
import sys
import time

import cv2

from data import HEIGHT, ROOT, WIDTH, cpu_session
from decision_control import DecisionPolicy, DirectPad, GridControlLoop, VECTORS
from motion_feedback import SentAction
from predict import GridRecognizer, as_rgb


LIVE = Path(__file__).resolve().parents[2] / 'platform'


def virtual_receipt(decision, capture_ms):
    if decision is None:
        return None
    return SentAction(decision.direction, decision.boost, capture_ms + 2.5, decision.confidence)


class VerifiedHoldPad:
    """Use the live runtime's speed-triggered A rearm while holding direction directly."""

    def __init__(self, pad):
        self.pad = pad
        self.backend = pad.pad
        self.last = None
        self.fast_dpad = False

    def __call__(self, decision, timestamp_ms, *, first_turn_ms=None, rescue_pulse=False, hold_dpad=False):
        if decision is None:
            if self.last is not None:
                self.pad.reset()
                self.last = None
                self.fast_dpad = False
            return None
        self.pad.hold_match_accel()
        self.pad.service()
        direction = VECTORS[decision.direction-1]
        if first_turn_ms is not None or rescue_pulse:
            if first_turn_ms is not None and time.perf_counter()*1000-first_turn_ms>=59.5:
                return None
            self.pad._set_dpad(direction,align_stick=True)
            self.pad._dir=direction
            self.fast_dpad = True
        else:
            if self.fast_dpad and not hold_dpad:
                self.pad._set_dpad(None)
                self.fast_dpad = False
            self.pad.hold_dir(direction)
        new = decision.direction, bool(self.pad._accel)
        if new == self.last and not rescue_pulse:
            return None
        self.last = new
        return SentAction(new[0],new[1],time.perf_counter()*1000.,decision.confidence)

    def hold_boost_without_steering(self):
        self.pad.hold_match_accel()
        self.pad.service()
        self.pad.release_dir()
        if self.fast_dpad:
            self.pad._set_dpad(None)
            self.fast_dpad = False
        self.last = (None,bool(self.pad._accel))

    def observe(self, captured, head, eye=None):
        if head is not None and head.observed:
            point = eye if eye is not None else (32*head.x+16,32*head.y+16)
            direction = VECTORS[head.state_id-1]
            self.pad.verify_match_accel(captured,point,direction)
        else:
            self.pad.verify_match_accel(captured,None,None)

    def readback(self):
        return self.pad.virtual_readback()


def replay(video, seconds, loop, cores, trace):
    import av
    from time import perf_counter

    previous = -1.
    processed = 0
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        stream.thread_type = 'FRAME'
        stream.codec_context.thread_count = 4 if cores.pid is None else 2
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            timestamp = float(frame.pts * stream.time_base * 1000.)
            if timestamp >= seconds * 1000:
                break
            if timestamp < 2800 or timestamp <= previous:
                continue
            previous = timestamp
            if processed % 64 == 0:
                cores.verify()
            bgr = frame.to_ndarray(format='bgr24')
            if hasattr(loop.policy,'drain_layering'):
                loop.policy.match_elapsed=timestamp/1000.
                loop.policy.replay_lag=.032
                loop.policy.native_image=cv2.resize(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),(928,800))
            before = perf_counter()
            result = loop.frame(as_rgb(bgr), timestamp, virtual_receipt)
            if result is not None:
                _, head, action = result
                if trace is not None:
                    row = {'pts_ms': timestamp, 'head': vars(head) if head else None,
                           'decision': vars(action) if action else None,
                           'processing_ms':(perf_counter()-before)*1000,
                           'route':getattr(loop.policy,'route',()),
                           'reason':getattr(loop.policy,'reason',None)}
                    trace.write(json.dumps(row, ensure_ascii=False) + '\n')
                processed += 1
    if not processed:
        raise RuntimeError('录像中没有有效处理帧。')
    print(f'回放处理 {processed} 帧', flush=True)


def run_live(seconds, loop, cores, *, match=False, resources=False, record_dir=None, verify_boost=False,
             precision_route=False, verify_layering=False, rules=False):
    sys.path[:0] = [str(LIVE / 'runtime'), str(LIVE / 'capture_deps')]
    from engine_loader import install
    install(LIVE / 'engine')
    from app_capture import AdaptiveLobby, Locator
    from app_capture_dxgi import DXGIVision
    from app_windows import activate, enable_dpi, find_target, foreground
    from game_start import GameDetector
    from config import WHITEOUT_SAT, WHITEOUT_VAL
    from match_video import match_video
    import vgamepad
    import numpy as np

    enable_dpi()
    settings = json.loads((LIVE / '第521局原始配置.json').read_text('utf8'))['capture']
    hwnd = find_target(settings)
    owner = wintypes.DWORD()
    ctypes.windll.user32.GetWindowThreadProcessId(wintypes.HWND(hwnd or 0), ctypes.byref(owner))
    if not hwnd or not cores.pid or owner.value != cores.pid:
        raise RuntimeError('目标游戏窗口与已隔离的进程不一致。')
    def require_foreground():
        if not foreground(hwnd):
            activate(hwnd)
            for _ in range(24):
                if foreground(hwnd):
                    return
                cores.verify()
                time.sleep(.12)
            raise RuntimeError('目标游戏窗口无法切回前台。')

    require_foreground()
    locator = Locator(settings)
    locator.hwnd = hwnd
    detector = GameDetector()
    with ExitStack() as context:
        camera = context.enter_context(closing(DXGIVision(locator)))
        camera.keep_source = hasattr(loop.initial,'stream_logits')
        if camera.keep_source:
            from board_stream import from_camera
        last_source = None
        image = camera.grab()
        on_board, info = detector.is_game_on(image, require_start=False)
        if verify_boost:
            from input_pad import Pad
            controller = VerifiedHoldPad(Pad())
        else:
            controller = DirectPad(vgamepad.VX360Gamepad(), vgamepad.XUSB_BUTTON.XUSB_GAMEPAD_A)
        if match:
            lobby = context.enter_context(closing(AdaptiveLobby(locator)))
            deadline = time.perf_counter()+13.
            ready_to_match = False
            result_inputs = 0
            last_continue = -float('inf')
            while time.perf_counter()<deadline and foreground(hwnd):
                if ctypes.windll.user32.GetAsyncKeyState(0x1B)&0x8000 or (record_dir.parent/"STOP").exists(): raise KeyboardInterrupt
                if lobby.visible():
                    ready_to_match = True
                    break
                now = time.perf_counter()
                if (info['menu_kind']=='result' and image.std()>10 and result_inputs<2
                        and now-last_continue>=4.):
                    button = vgamepad.XUSB_BUTTON.XUSB_GAMEPAD_A
                    controller.backend.press_button(button=button)
                    controller.backend.update()
                    time.sleep(.13)
                    controller.backend.release_button(button=button)
                    controller.backend.update()
                    result_inputs += 1
                    last_continue = now
                cores.verify()
                time.sleep(.17)
                image = camera.grab()
                _,info = detector.is_game_on(image,require_start=False)
            if not ready_to_match:
                raise RuntimeError('大厅未检测到可匹配的 X 提示。')
        elif not on_board or info['menu_kind']:
            raise RuntimeError('需要在已进入蛇对蛇棋盘时接入。')
        if resources:
            if precision_route:
                from precision_resource_policy import PrecisionResourcePolicy
                loop.policy = PrecisionResourcePolicy(boost_mode=loop.policy.boost_mode,
                                                      verify_layering=verify_layering)
            else:
                from gpu_resource_policy import ResourceDecisionPolicy
                loop.policy = ResourceDecisionPolicy(boost_mode=loop.policy.boost_mode)
        if match:
            # Finish CUDA kernel setup before X so the first accepted START
            # observation has the same inference path as later frames.
            from red_head import HeadEstimate
            blank = np.zeros((HEIGHT,WIDTH,3),dtype=np.uint8)
            board = np.zeros((25,29),dtype=np.uint8)
            head = HeadEstimate(14,12,2,True)
            for i in range(3):
                loop.initial.logits_rgb(blank)
                if rules:
                    loop.policy.decide(board,head,time.perf_counter()*1000,None)
                else:
                    loop.policy.scores(board,head,i*16.7,True)
            warmup = getattr(loop.policy,'warmup',None)
            if warmup is not None:
                warmup()
            loop.reset()
            require_foreground()
        trace = None
        verify = cores.verify
        if record_dir is not None:
            record_dir.mkdir(parents=True, exist_ok=False)
            trace = context.enter_context((record_dir/'GPU决策实机.jsonl').open('w',encoding='utf8'))
            verify = context.enter_context(match_video(record_dir,hwnd,cores,max_seconds=seconds+75,
                                                        sampling_hz=60 if camera.keep_source else 30))
        if match:
            if not foreground(hwnd) or ctypes.windll.user32.GetAsyncKeyState(0x1B)&0x8000 or (record_dir.parent/"STOP").exists(): raise KeyboardInterrupt
            controller.backend.press_button(button=vgamepad.XUSB_BUTTON.XUSB_GAMEPAD_X)
            controller.backend.update()
            time.sleep(.10)
            controller.backend.release_button(button=vgamepad.XUSB_BUTTON.XUSB_GAMEPAD_X)
            controller.backend.update()
        entered = None if match else time.perf_counter()
        until = time.perf_counter() + (64 if match else seconds)
        previous, processed = -1., 0
        whiteout_before = False
        result_frames = 0
        finish_seen = False
        finished_fold_images = {}
        print('GPU 实机入口已就绪。ESC 或 Ctrl+C 结束。', flush=True)
        try:
            while time.perf_counter() < until:
                focused = foreground(hwnd)
                escaped = bool(ctypes.windll.user32.GetAsyncKeyState(0x1B) & 0x8000)
                if not focused or escaped or (processed%16==0 and (record_dir.parent/'STOP').exists()):
                    reason = 'focus_lost' if not focused else 'escape_key' if escaped else 'operator_stop'
                    if trace is not None:
                        trace.write(json.dumps({'event':'stopped','reason':reason,
                                                'match_elapsed':time.perf_counter()-entered if entered else None})+'\n')
                    print(f'实机中断 {reason}',flush=True)
                    break
                verify()
                image = camera.grab()
                captured = camera.frame_time
                if captured is None or time.perf_counter() - captured > .085:
                    controller(None, 0.)
                    loop.reset()
                    continue
                if captured <= previous:
                    continue
                previous = captured
                timed = getattr(loop.policy,'alignment','original') in ('timed','fused')
                if timed and entered is not None and captured-entered>3.:
                    # START is already authenticated. Preserve arena and result/finish gates.
                    from game_start import MIN_SATURATION, MIN_VALUE, MIN_CYAN_FRACTION, _CYAN_H
                    region=cv2.cvtColor(detector.region(image),cv2.COLOR_RGB2HSV)
                    active=(region[...,1].mean()>=MIN_SATURATION and region[...,2].mean()>=MIN_VALUE
                            and cv2.inRange(region,(_CYAN_H[0],0,0),(_CYAN_H[1],255,255)).mean()>=255*MIN_CYAN_FRACTION)
                    info={'menu_kind':detector.menu_kind(image),'start_overlay':False}
                else:
                    active, info = detector.is_game_on(image, require_start=False)
                if entered is None:
                    if not info['start_overlay']:
                        continue
                    entered = captured
                    until = entered + seconds
                    if trace is not None:
                        trace.write(json.dumps({'event':'start','match_elapsed':0.,'capture_ms':captured*1000.,
                                                'vision':getattr(loop.initial,'mode','legacy'),
                                                'post':getattr(loop.policy,'alignment','original'),
                                                'weights':getattr(loop.initial,'tag','grid18'),
                                                'record_hz':60 if camera.keep_source else 30,
                                                'rules':rules,'fast_u':getattr(loop.policy,'fast_uturns',False),
                                                'rival_race':getattr(loop.policy,'rival_race',False),
                                                'native_targets':bool(getattr(loop.policy,'scan_icons',None))})+'\n')
                    print('已识别开局。',flush=True)
                elapsed = captured-entered
                if info['menu_kind']=='result' and elapsed>=45 and image.std()>10:
                    result_frames += 1
                    if result_frames >= 3:
                        if record_dir is not None:
                            cv2.imencode('.png',cv2.cvtColor(image,cv2.COLOR_RGB2BGR))[1].tofile(str(record_dir/'结算.png'))
                        break
                else:
                    result_frames = 0
                # FINISH disappears briefly before the podium. Never resume driving in that gap.
                if elapsed >= 58 and info['menu_kind'] in ('finish','scoreboard','result'):
                    finish_seen = True
                if finish_seen:
                    controller(None,captured*1000)
                    continue
                hsv = cv2.cvtColor(np.ascontiguousarray(image[::4,::4]),cv2.COLOR_RGB2HSV)
                whiteout = (elapsed>2 and elapsed<60 and hsv[:,:,1].mean()<255*WHITEOUT_SAT
                            and hsv[:,:,2].mean()>255*WHITEOUT_VAL and not info['menu_kind'])
                if whiteout or not active or info['menu_kind']:
                    if camera.keep_source and not whiteout:
                        loop.initial.reset_stream()
                    if whiteout and verify_boost:
                        controller.hold_boost_without_steering()
                    else:
                        controller(None, captured*1000)
                    if trace is not None and whiteout and not whiteout_before:
                        trace.write(json.dumps({'event':'whiteout','match_elapsed':elapsed})+'\n')
                    if whiteout:
                        loop.reset()
                    whiteout_before = whiteout
                    continue
                if whiteout_before and verify_boost:
                    controller.pad.rearm_match_accel()
                whiteout_before = False
                if camera.keep_source:
                    source = (tuple(camera.last_box),camera.frame_clock)
                    if last_source is not None and last_source!=source:
                        loop.initial.reset_stream()
                    last_source=source
                    rgb=from_camera(camera)
                else:
                    rgb = cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
                if precision_route or rules:
                    loop.policy.native_image=image
                    loop.policy.match_elapsed=elapsed
                dispatch_allowed = True
                sent_receipt = None

                def guarded_send(decision, ms):
                    nonlocal dispatch_allowed,sent_receipt
                    due = getattr(loop.policy,'liquid_due',None)
                    if due is not None and foreground(hwnd):
                        delay = due/1000.-time.perf_counter()
                        if .002<delay<=.013:
                            time.sleep(delay-.002)
                    if not foreground(hwnd) or time.perf_counter()*1000 - ms > 85:
                        decision = None
                        dispatch_allowed = False
                    if decision is None and dispatch_allowed and loop.policy.boost_mode=='hold':
                        controller.hold_boost_without_steering()
                        return None
                    if verify_boost and rules:
                        sent_receipt=controller(decision,ms,first_turn_ms=loop.policy.fast_u_first_report,
                                                rescue_pulse=loop.policy.rescue_pulse,
                                                hold_dpad=getattr(loop.policy,'layer_run',None) is not None)
                    else:
                        sent_receipt=controller(decision, ms)
                    return sent_receipt

                # START authenticates the board while the snake is already moving.
                result = loop.frame(rgb,captured*1000,guarded_send,require_observed=bool(info['start_overlay']))
                after = time.perf_counter()
                if not dispatch_allowed:
                    loop.reset()
                if result is not None:
                    _,head,decision = result
                    if verify_boost:
                        controller.observe(captured,head,getattr(loop.policy,'eye',None))
                if trace is not None and result is not None:
                    fold_events = (loop.policy.drain_layering() if rules else
                                   loop.policy.fold.drain() if precision_route else [])
                    survival_events = loop.policy.drain_survival() if rules else []
                    tail_events = loop.policy.drain_tail() if rules else []
                    for event in survival_events+tail_events:
                        if event['event'] in ('occluded_escape_turn','last_clear_turn',
                                              'turn_through_visible_tail','turn_out_of_visible_tail'):
                            event['report_ms'] = (sent_receipt.timestamp_ms if sent_receipt
                                                  and sent_receipt.direction==event['direction'] else None)
                    for fold_event in fold_events:
                        if fold_event['kind']=='completed' and len(finished_fold_images)<8:
                            label = {'double_u':'叠层','lnn_two_lanes':'LNN双行'}.get(fold_event.get('pattern'),'单次折返')
                            finished_fold_images[(label,fold_event['id'])] = image.copy()
                    trace.write(json.dumps({'event':'frame','match_elapsed':elapsed,'capture_age_ms':(after-captured)*1000,
                                            'capture_ms':captured*1000,'capture_clock':camera.frame_clock,
                                            'crop':camera.last_box,'head_cnn':getattr(loop.initial,'telemetry',None),
                                            'head':vars(head) if head else None,'decision':vars(decision) if decision else None,
                                            'native_eye':getattr(loop.policy,'eye',None),
                                            'start_overlay':bool(info['start_overlay']),
                                            'sent':vars(sent_receipt) if sent_receipt else None,
                                            'a_held':bool(controller.pad._accel) if verify_boost else bool(controller.last and controller.last[1]),
                                            'xinput':controller.readback() if verify_boost else None,
                                            'confirmed_pickups':dict(getattr(loop.policy,'pickups',{})),
                                            'pickup_events':loop.policy.drain_pickups() if rules else [],
                                            'tail_forecast':loop.policy.tail_forecast if rules else None,
                                            'tail_events':tail_events,
                                            'turn_timing':loop.policy.drain_timing() if rules else [],
                                            'survival_events':survival_events,
                                            'route':getattr(loop.policy,'route',[]),
                                            'resource_goal':getattr(loop.policy,'planned',None).get('goal')
                                                if rules and loop.policy.planned else None,
                                            'native_targets':len(loop.policy.native_items) if rules else None,
                                            'visual_blocks':loop.policy.visual_blocks if rules else None,
                                            'rival_race':loop.policy.race_log if rules and loop.policy.rival_race else None,
                                            'route_reason':getattr(loop.policy,'reason',None),
                                            **({'global_cfc':loop.policy.telemetry} if decision is not None
                                               and hasattr(loop.policy,'telemetry') else {}),
                                            'layering_events':fold_events,
                                            'fast_u_events':loop.policy.drain_fast_turns() if rules else [],
                                            'bend':getattr(loop.policy,'bend',None)},ensure_ascii=False)+'\n')
                elif precision_route or rules:
                    (loop.policy.drain_layering() if rules else loop.policy.fold.drain())
                processed += 1
        finally:
            controller(None, 0.)
        for (label,number),image in finished_fold_images.items():
            cv2.imencode('.png',cv2.cvtColor(image,cv2.COLOR_RGB2BGR))[1].tofile(
                str(record_dir/f'{label}_{number}_原画.png'))
        print(f'完成 {processed} 张新画面的决策。', flush=True)


