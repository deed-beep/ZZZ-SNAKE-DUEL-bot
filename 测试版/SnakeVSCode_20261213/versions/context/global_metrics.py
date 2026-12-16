"""Same telemetry denominator for global and historical two-lane matches."""
from collections import Counter
from statistics import median
import json


def corner_alignment(frames):
    """Compare the first observed new lane with the requested corner."""
    attempts = 0
    offsets = []
    for index, row in enumerate(frames):
        if not row['sent'] or not row.get('bend'):
            continue
        direction = row['sent']['direction']
        if (direction - row['head']['state_id']) % 2 != 1:
            continue
        attempts += 1
        axis = 0 if direction in (1, 3) else 1
        expected = 32 * row['bend'][axis] + 16
        for nxt in frames[index+1:index+17]:
            age = nxt['match_elapsed'] - row['match_elapsed']
            if age > .28:
                break
            if nxt['native_eye'] and nxt['head']['state_id'] == direction and age >= .035:
                offsets.append(abs(nxt['native_eye'][axis] - expected))
                break
            if nxt['sent'] and nxt['sent']['direction'] != direction:
                break
    return dict(issued=attempts, observed=len(offsets), on_lane=sum(v < 16 for v in offsets))


def measure(folder):
    trace = folder / 'GPU决策实机.jsonl'
    data = [json.loads(line) for line in trace.read_text(encoding='utf8').splitlines()]
    if not data or data[-1].get('event') == 'stopped' or not (folder / '结算.png').exists():
        return None
    # Match the recording verifier's START-relative window. A late podium
    # transition must not add pickups, phantom heads or steering attempts.
    data = [r for r in data if r.get('match_elapsed',0.) < 60.]
    frames = [r for r in data if r.get('decision')]
    if not frames or frames[-1]['match_elapsed'] < 54:
        return None
    active = sum(r['match_elapsed']-p['match_elapsed'] for p,r in zip(data,data[1:])
                 if p.get('decision') and r.get('decision') and 0 < r['match_elapsed']-p['match_elapsed'] < .15)
    events = [ev for row in data for ev in row.get('pickup_events',[])]
    names = {12: 'bean', 13: 'dia', 14: 'grn'}
    counts = Counter(names.get(ev['kind'], ev['kind']) for ev in events)
    deaths = []
    for row in data:
        if row['event'] == 'whiteout' and (not deaths or row['match_elapsed'] - deaths[-1] > .9):
            deaths.append(round(row['match_elapsed'],2))
    turns = [abs(ev['error_px']) for row in frames for ev in row.get('turn_timing',[])]
    sources = Counter((row.get('global_cfc') or {}).get('source',
                      'unavailable' if 'global_cfc' in row else 'legacy') for row in frames)
    speeds = [row['global_cfc']['speed'] for row in frames if row.get('global_cfc')]
    moves = [r for r in frames if r['sent']]
    elapsed = [f['match_elapsed'] for f in frames]
    if not active:
        return None
    return dict(name=folder.name, vision=data[0].get('vision','legacy'), post=data[0].get('post','original'),
                resource=(frames[0].get('global_cfc') or {}).get('resource_mode','original'),
                rivals=(frames[0].get('global_cfc') or {}).get('rival_mode','original'),
                diamonds_per_minute=round(60*counts['dia']/active,2),
                preference_units_per_minute=round(60*(4*counts['dia']+counts['bean'])/active,2),
                seconds=round(active,3), pickups=dict(counts), per_minute=round(60*len(events)/active,2),
                per_match=len(events), corner=corner_alignment(frames),
                growth_per_minute=round(60*(counts['bean']+5*counts['dia'])/active,2),
                whiteout_events=deaths, bend_median=round(median(turns),2) if turns else None,
                bend_hits=sum(v<16 for v in turns), bends=len(turns), frames=len(frames),
                sources=dict(sources), speed=median(speeds) if speeds else None,
                reports=len(moves), lnn_reports=sum(r.get('route_reason')=='global_lnn' for r in moves),
                first_decision_s=round(elapsed[0],3), last_decision_s=round(elapsed[-1],3),
                a_release_requests=sum(r['global_cfc'].get('requested_a',r['decision']['boost']) is False
                                       for r in frames if r.get('global_cfc')),
                a_release_frames=sum(not r['decision']['boost'] for r in frames))


def grouped(results):
    groups = {}
    for row in results:
        if 'video_deaths' not in row:
            continue
        name = row['name'].rsplit('_',3)[0]
        if row.get('vision','legacy')!='legacy' or row.get('post','original')!='original':
            name += '_' + row.get('vision','legacy') + '_' + row.get('post','original')
        if row.get('resource','original')!='original':
            name += '_' + row['resource']
        if row.get('rivals','original')!='original':
            name += '_rivals_' + row['rivals']
        groups.setdefault(name, []).append(row)
    output = {}
    for name, rows in groups.items():
        counts = Counter()
        for row in rows:
            counts.update(row['pickups'])
        seconds = sum(row['seconds'] for row in rows)
        total = sum(counts.values())
        observed = sum(row['corner']['observed'] for row in rows)
        hits = sum(row['corner']['on_lane'] for row in rows)
        deaths = [len(row['video_deaths']) for row in rows]
        first = [min(row['video_deaths']+[60.]) for row in rows]
        attempts = sum(row['corner']['issued'] for row in rows)
        output[name] = dict(matches=len(rows), pickups=dict(counts), active_seconds=round(seconds,3),
                            events_per_minute=round(60 * total / seconds,2),
                            diamonds_per_minute=round(60*counts['dia']/seconds,2),
                            preference_units_per_minute=round(60*(4*counts['dia']+counts['bean'])/seconds,2),
                            events_per_game=round(total/len(rows),2),
                            death_free=deaths.count(0), deaths=deaths,
                            deaths_per_game=round(sum(deaths)/len(rows),3),
                            survival_at_s={s:round(sum(t>=s for t in first)/len(rows),4) for s in (30,45,60)},
                            median_first_death_or_60_s=round(median(first),3),
                            observed_turns=observed, on_lane=hits,
                            turn_attempts=attempts,
                            observed_turn_fraction=round(observed/attempts,4) if attempts else None,
                            on_lane_fraction=round(hits/observed,4) if observed else None,
                            lnn_reports=sum(row['lnn_reports'] for row in rows) if name.startswith('全局CfC_') else None,
                            reports=sum(row['reports'] for row in rows),
                            a_release_requests=sum(row['a_release_requests'] for row in rows) if name.startswith('全局CfC_') else None,
                            a_release_frames=sum(row['a_release_frames'] for row in rows),
                            lnn_frames=sum(row['sources'].get('lnn',0) for row in rows),
                            decision_frames=sum(row['frames'] for row in rows))
    return output


