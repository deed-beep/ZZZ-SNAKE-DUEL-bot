import hashlib
from pathlib import Path
from app_settings import defaults, validate
from app_strategies import engine_path, runtime_profile, STRATEGY_LABELS

base = Path(r'C:\Users\Administrator\Desktop\shex\实机记录\堵蛇续测_20261027')
for strategy, original in [('round302', base / 'round_302_145504' / 'code_before'), ('precision318', base / 'round_318_155218' / 'code_before')]:
    selected = engine_path(strategy)
    files = [p for p in selected.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc']
    for p in files:
        q = original / p.relative_to(selected)
        assert q.is_file() and hashlib.sha256(p.read_bytes()).digest() == hashlib.sha256(q.read_bytes()).digest(), str(q)
    p = defaults(); p['engine_strategy'] = strategy
    p['controls']['turn_lead_ms'] = 400; p['controls']['release_seconds'] = 10
    p['strategies']['food_dia'] = False; p['config_overrides'] = {'unrelated': 2}
    p['rules'] = [{'enabled':False}]; p['plugin_path'] = 'unrelated.py'
    effective = runtime_profile(validate(p))
    assert effective['controls']['turn_lead_ms'] == 170 and effective['controls']['release_seconds'] == 60
    assert effective['strategies']['food_dia'] and not effective['config_overrides'] and not effective['rules'] and not effective['plugin_path']
    print(strategy, 'matched files', len(files))
assert validate({})['engine_strategy'] == 'legacy25'
try:
    validate({'engine_strategy':'unknown'})
    raise AssertionError('unknown strategy accepted')
except ValueError: pass

from app_gui import App
app = App()
try:
    for key,label in STRATEGY_LABELS.items():
        app.vars['root.engine_strategy'].set(label)
        assert app.collect()['engine_strategy'] == key
    print('GUI selections round-trip:', len(STRATEGY_LABELS))
finally:
    app.quit()
