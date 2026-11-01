"""Round 355 baseline with explicit desktop tunings."""
from copy import deepcopy
from app_paths import BASE
STRATEGY_LABELS={'round355':'第355局基准（可调整参数与策略）'}
def engine_path(strategy):
    if strategy not in STRATEGY_LABELS:raise ValueError('此版本使用第355局引擎，请恢复默认或导入v1.1.0配置。')
    return BASE/'engine'
def runtime_profile(profile):return deepcopy(profile)
def policy_for(entry,strategy,profile=None):
    engine_path(strategy)
    if profile is not None and not profile['strategies']['attack_opportunity']:return entry.Policy
    from opponent_attack import AttackMixin
    class CompletePolicy(AttackMixin,entry.Policy):pass
    return CompletePolicy
