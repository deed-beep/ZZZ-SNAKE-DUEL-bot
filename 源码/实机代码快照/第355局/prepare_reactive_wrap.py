"""Import only the previously reviewed bounded follow-up, retaining new tracking."""
from pathlib import Path
HERE=Path(__file__).resolve().parent
old=(HERE.parent/'attack_iteration/engine/opponent_attack.py').read_text(encoding='utf8')
path=HERE/'engine/opponent_attack.py';text=path.read_text(encoding='utf8')
start=text.index('    def _continue_wrap(');end=text.index('    def _rank_actual_approaches(',start)
old_start=old.index('    def _continue_wrap(');old_end=old.index('    def _rank_actual_approaches(',old_start)
text=text[:start]+old[old_start:old_end]+text[end:]
text=text.replace('route=route,refined_head=enemy)','route=route,refined_head=enemy,corner=corner)')
anchor="        if direction==desired:\n            self._contact_pending=dict(at=now,desired=desired,route=route,info=info,waypoint=waypoint)\n"
assert text.count(anchor)==1
text=text.replace(anchor,anchor+"            if self._wrap_state is None:\n                self._wrap_state=dict(enemy=info['enemy'],current=desired,remaining=[tuple(-v for v in self._heading),tuple(-v for v in desired)],\n                    started=now,issued=now,issue_point=tuple((v+.5)*CELL for v in info['corner']),last_head=tuple(info['refined_head']),last_seen=now)\n")
path.write_text(text,encoding='utf8')
print('Imported bounded follow-up and armed it after ordinary near-head cuts.')
