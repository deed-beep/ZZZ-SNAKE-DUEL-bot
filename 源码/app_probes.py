"""Read-only startup checks: no gamepad is created and no match is started."""
import sys,traceback
from pathlib import Path
from app_paths import BASE,write_json

def strategy_probe(strategy,output):
    from app_settings import defaults
    from app_strategies import engine_path,runtime_profile,policy_for
    from app_engine_loader import install
    from app_paths import read_json
    profile=defaults();profile['engine_strategy']=strategy;profile=runtime_profile(profile)
    engine=engine_path(strategy);install(engine,profile,read_json(BASE/'parameter_catalog.json'),BASE/'probe_output')
    import bot,run_precise_candidate as entry
    from types import SimpleNamespace
    from app_rules import configure_entry
    cls=configure_entry(SimpleNamespace(Policy=policy_for(entry,strategy,profile)),profile);policy=cls()
    resolved={n:str(Path(sys.modules[n].__file__).resolve()) for n in ('bot','policy_clear_route','latency_precision')}
    good=all(Path(v).is_relative_to(engine.resolve()) for v in resolved.values())
    if strategy!='legacy25':
        import opponent_attack,ball_memory,turn_calibration
        good=good and all(Path(m.__file__).resolve().is_relative_to(engine.resolve()) for m in (opponent_attack,ball_memory,turn_calibration))
        good=good and any(c.__name__=='AttackMixin' for c in cls.__mro__)
    report={'passed':bool(good),'strategy':strategy,'engine':str(engine),'modules':resolved,
            'policy_mro':[c.__name__ for c in cls.__mro__],
            'initial_lead_ms':round(policy.follower.lead_s*1000,3),
            'release_seconds':profile['controls']['release_seconds'],
            'accel_mode':profile['controls']['accel_mode']}
    if output:write_json(output,report)
    return 0 if good else 1

def capture_probe(output):
    from app_capture import Locator
    from app_capture_dxgi import DXGIVision
    from app_settings import defaults
    vision=DXGIVision(Locator(defaults()['capture']))
    try:
        image=vision.grab()
        report={'passed':vision.camera is not None and tuple(image.shape)==(800,928,3),
                'dxgi':vision.camera is not None,'shape':list(image.shape),'fallbacks':vision.dxgi_fallbacks}
        if output:write_json(output,report)
        return 0 if report['passed'] else 1
    finally:vision.close()

def tray_probe(output):
    import ctypes
    from app_tray import Tray
    tray=Tray(lambda action:None)
    try:
        report={'passed':tray.failed is None and bool(getattr(tray,'hotkey',False)),
                'error':tray.failed,'hotkey':bool(getattr(tray,'hotkey',False)),
                'elevated':bool(ctypes.windll.shell32.IsUserAnAdmin()),'resources':str(BASE)}
        if output:write_json(output,report)
        return 0 if report['passed'] else 1
    finally:tray.close()
