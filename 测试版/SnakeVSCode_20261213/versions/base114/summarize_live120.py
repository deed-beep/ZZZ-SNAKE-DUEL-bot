"""Report the 120-cell conditions in completed live rounds."""

import argparse
from collections import Counter, deque
import json
from pathlib import Path
from statistics import median
import sys


ROOT = Path(__file__).resolve().parent
LIVE = Path(__file__).resolve().parents[2] / 'platform'
sys.path.insert(0, str(LIVE/'runtime'))


def straight_speed(rows):
    path = deque()
    speeds = []
    for row in rows:
        point = row.get('head_px_f')
        facing = row.get('timing_facing')
        stamp = row.get('capture_perf')
        if not point or not facing or stamp is None or row.get('whiteout') or not row.get('timing_native_eye'):
            path.clear()
            continue
        axis = 0 if facing[0] else 1
        if path and (facing != path[-1][2] or stamp-path[-1][0] > .21
                     or abs(point[1-axis]-path[-1][1][1-axis]) > 4):
            path.clear()
        path.append((stamp, point, facing))
        while path and stamp-path[0][0] > .66:
            path.popleft()
        delta = stamp-path[0][0]
        if .32 <= delta and len(path) >= 3:
            speed = (point[axis]-path[0][1][axis])*facing[axis] / (32*delta)
            if 3 <= speed <= 18:
                speeds.append(speed)
    return {'windows':len(speeds), 'above_8_75_cells_s':sum(speed >= 8.75 for speed in speeds),
            'median_cells_s':round(median(speeds),2) if speeds else None}


def summarize_gpu(folder):
    rows = [json.loads(line) for line in (folder/'GPU决策实机.jsonl').read_text('utf8').splitlines()]
    frames = [row for row in rows if row['event']=='frame']
    if not frames:
        raise ValueError(f'GPU 对局没有可复核的帧：{folder.name}')
    deaths = []
    for row in rows:
        if row['event']=='whiteout' and (not deaths or row['match_elapsed']-deaths[-1] > .9):
            deaths.append(row['match_elapsed'])
    elapsed, held, speeds = 0.,0.,[]
    sequence = deque()
    sent_turns, moved_turns, prior_direction, prior_move, prior_head = [],[],None,None,None
    for index,row in enumerate(frames):
        stamp = row['match_elapsed']
        if index:
            dt = stamp-frames[index-1]['match_elapsed']
            if 0<dt<=.14:
                elapsed += dt
                if frames[index-1]['a_held']:
                    held += dt
            if dt>.28:
                prior_direction=prior_move=prior_head=None
        dispatch=row.get('sent')
        if dispatch:
            direction=dispatch['direction']
            if prior_direction is not None and prior_direction!=direction:
                sent_turns.append(stamp)
            prior_direction=direction
        h=row.get('head')
        if not h or not h['observed']:
            sequence.clear()
            continue
        face=h['state_id']; x,y=h['x'],h['y']
        axis=1 if face in (1,3) else 0
        sign=1 if face in (2,3) else -1
        point=(x,y)
        if prior_head and stamp-prior_head[0]<=.14:
            _,px,py=prior_head
            dx,dy=x-px,y-py
            if 1<=abs(dx)+abs(dy)<=2 and not(dx and dy):
                heading=2 if dx>0 else 4 if dx<0 else 3 if dy>0 else 1
                if heading==face:
                    if prior_move is not None and prior_move!=heading and (prior_move-heading)%4!=2:
                        moved_turns.append(stamp)
                    prior_move=heading
        prior_head=stamp,x,y
        if sequence and (stamp-sequence[-1][0]>.15 or face!=sequence[-1][2]
                         or point[1-axis]!=sequence[-1][1][1-axis]):
            sequence.clear()
        sequence.append((stamp,point,face))
        while sequence and stamp-sequence[0][0]>.60:
            sequence.popleft()
        duration=stamp-sequence[0][0]
        if duration>=.38:
            speed=sign*(point[axis]-sequence[0][1][axis])/duration
            if 3<=speed<=18:
                speeds.append(speed)
    ages=sorted(row['capture_age_ms'] for row in frames)
    picked={kind:max(row['confirmed_pickups'].get(kind,0) for row in frames) for kind in ('bean','dia','grn')}
    green_times=[]
    for before,after in zip(frames,frames[1:]):
        if after['confirmed_pickups'].get('grn',0)>before['confirmed_pickups'].get('grn',0):
            green_times.append(round(after['match_elapsed'],3))
    preceding=[]
    for stop in deaths:
        last=[row for row in frames if 0<stop-row['match_elapsed']<=.35 and row['head']]
        if last:
            preceding.append({'whiteout_s':round(stop,3),'head':last[-1]['head'],
                              'decision':last[-1]['decision'],'route':last[-1]['route'][:6]})
    readback={row['xinput']['at']:bool(row['xinput']['state']['accel']) for row in frames
              if row.get('xinput') and row['xinput'].get('state') is not None}
    def peak_per_second(stamps):
        left=0
        highest=0
        for right,stamp in enumerate(stamps):
            while stamp-stamps[left]>=1.:
                left+=1
            highest=max(highest,right-left+1)
        return highest
    duration=frames[-1]['match_elapsed']-frames[0]['match_elapsed']
    start=next((row['capture_ms'] for row in rows if row['event']=='start'),None)
    first_sent=next((row for row in frames if row.get('sent')),None)
    folds=[dict(event,time_s=round(row['match_elapsed'],3))
           for row in frames for event in row.get('layering_events',())]
    fast_u=[dict(event,time_s=round(row['match_elapsed'],3))
            for row in frames for event in row.get('fast_u_events',())]
    tail_routes=[dict(event,time_s=round(row['match_elapsed'],3))
                 for row in frames for event in row.get('tail_events',())]
    timing_errors=sorted(abs(event['error_px']) for row in frames for event in row.get('turn_timing',()))
    survival=[dict(event,time_s=round(row['match_elapsed'],3))
              for row in frames for event in row.get('survival_events',())]
    tails_used=[event for event in tail_routes if event['event']=='cleared_tail_cell_entered']
    return dict(round=folder.name, duration_s=round(frames[-1]['match_elapsed']-frames[0]['match_elapsed'],2),
                decisions=sum(row['decision'] is not None for row in frames), observed_frames=len(frames),
                deaths=[round(v,3) for v in deaths], diamond_crossing_estimate=picked['dia'],
                green_crossing_estimate=picked['grn'], green_estimate_seconds=green_times,
                before_whiteout=preceding,a_command_time_fraction=held/elapsed if elapsed else None,
                a_ratio_coverage_s=round(elapsed,2), crop_age_ms=round(median(ages),2),
                crop_age_p95_ms=round(ages[min(len(ages)-1,int(.95*len(ages)))],2),
                a_readback_held=sum(readback.values()),a_readback_samples=len(readback),
                direction_report_turns=len(sent_turns), direction_report_peak_per_s=peak_per_second(sent_turns),
                movement_verified_turns=len(moved_turns), movement_verified_turns_per_s=round(len(moved_turns)/max(1.,duration),2),
                movement_peak_turns_per_s=peak_per_second(moved_turns),
                native_eye_frames=sum(row.get('native_eye') is not None for row in frames),
                first_direction_frame_s=first_sent['match_elapsed'] if first_sent else None,
                first_direction_report_ms=round(first_sent['sent']['timestamp_ms']-start,2)
                    if first_sent and start is not None else None,
                first_direction_under_start=bool(first_sent.get('start_overlay')) if first_sent else None,
                route_reasons={k:v for k,v in Counter(row.get('route_reason') for row in frames).items() if k is not None},
                layering_events=folds, layering_verified=sum(
                    event['kind']=='completed' and event.get('pattern')=='double_u' for event in folds),
                liquid_layering_verified=sum(event['kind']=='completed' and event.get('pattern')=='lnn_two_lanes'
                                             for event in folds),
                liquid_fast_layering_verified=sum(event['kind']=='completed' and event.get('pattern')=='lnn_two_lanes'
                                                  and len(event['turn_pairs_ms'])>=3
                                                  and max(event['turn_pairs_ms'])<=60. for event in folds),
                fast_u=fast_u,fast_u_verified=sum(event['event']=='pair_realized' for event in fast_u),
                fast_layering_verified=sum(event['kind']=='completed' and event.get('pattern')=='double_u'
                                           and len(event.get('fast_pairs',()))==2 for event in folds),
                tail_routes=tail_routes, tail_routes_used=len(tails_used),
                opponent_tail_routes_used=sum(event.get('owner')=='opponent' for event in tails_used),
                longest_one_gap_chain=max((event['chain'] for event in tail_routes
                                           if event['event']=='one_cell_gap'),default=0),
                bend_samples=len(timing_errors),
                bend_median_error_px=round(median(timing_errors),2) if timing_errors else None,
                bend_p90_error_px=timing_errors[min(len(timing_errors)-1,int(.9*len(timing_errors)))]
                    if timing_errors else None,
                survival=survival,
                occluded_escape_reports=sum(event['event']=='occluded_escape_turn'
                                            and event.get('report_ms') is not None for event in survival),
                missed_bend_replans=sum(event['event']=='missed_bend_replan' for event in survival),
                straight_speed_evidence={'windows':len(speeds),'above_8_75_cells_s':sum(v>=8.75 for v in speeds),
                                         'median_cells_s':round(median(speeds),2) if speeds else None},
                result_image='结算.png' if (folder/'结算.png').exists() else None)


def verify_video(folder, cores, *, save_proof=True):
    import av
    import cv2
    import numpy as np
    from engine_loader import install
    install(LIVE/'engine')
    from config import WHITEOUT_SAT, WHITEOUT_VAL
    from game_start import GameDetector

    detector=GameDetector()
    onset=None
    groups=[]
    examples=[]
    with av.open(str(folder/'对局.mkv')) as video:
        track=video.streams.video[0]
        track.codec_context.thread_count=1
        for index,frame in enumerate(video.decode(track)):
            if index%100==0: cores.verify()
            if frame.pts is None or index%2: continue
            t=float(frame.pts*track.time_base)
            board=frame.to_ndarray(format='rgb24')
            if onset is None:
                _,info=detector.is_game_on(cv2.resize(board,(928,800),interpolation=cv2.INTER_AREA))
                if info['start_overlay']:
                    onset=t
                continue
            elapsed=t-onset
            if elapsed<2: continue
            if elapsed>60: break
            thumb=cv2.resize(board,(232,200),interpolation=cv2.INTER_AREA)
            hsv=cv2.cvtColor(thumb,cv2.COLOR_RGB2HSV)
            if hsv[:,:,1].mean()<255*WHITEOUT_SAT and hsv[:,:,2].mean()>255*WHITEOUT_VAL:
                if not groups or elapsed-groups[-1][-1]>.75:
                    groups.append([elapsed]);examples.append(thumb)
                else:
                    groups[-1].append(elapsed)
    events=[]
    shots=[]
    for stamps,picture in zip(groups,examples):
        if len(stamps)>=2:
            events.append(round(stamps[0],2))
            bgr=cv2.cvtColor(picture,cv2.COLOR_RGB2BGR)
            cv2.putText(bgr,f'{stamps[0]:.2f}s',(8,21),cv2.FONT_HERSHEY_SIMPLEX,.65,(24,24,24),2,cv2.LINE_AA)
            shots.append(bgr)
    if shots and save_proof:
        cv2.imencode('.jpg',np.hstack(shots))[1].tofile(str(folder/'录像泛白核验.jpg'))
    return dict(start_video_s=onset, whiteout_onsets_s=events, confirmed_whiteout_samples=sum(len(g) for g in groups if len(g)>=2))


