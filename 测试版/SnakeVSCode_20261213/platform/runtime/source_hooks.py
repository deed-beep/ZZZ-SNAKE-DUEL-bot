def patch_runtime_source(name,text):
    if name=='bot':
        text=text.replace('import argparse\n','import argparse\nimport app_runtime_control as _desktop\n',1)
        text=text.replace('import app_runtime_control as _desktop\n','import app_runtime_control as _desktop\nimport app_lobby as _app_lobby\n',1)
        anchor='    lobby = LobbyDetector()'
        assert anchor in text
        text=text.replace(anchor,anchor+'\n    _controller_mode = _app_lobby.ControllerModeGate(**_desktop.menu_options())\n',1)
        anchor='    def return_to_lobby():'
        helper=('    def _wake_controller(now, evidence):\n'
                '        return _app_lobby.wake_controller(_controller_mode, evidence, now, pad, ensure_pad, lobby.observe, args.dry)\n\n')
        text=text.replace(anchor,helper+anchor,1)
        anchor=("            if ph == 'WAITING' and not phase.last_info.get('arena_like'):\n"
                '                if lobby.visible():\n'
                "                    phase.last_info['menu_kind'] = 'lobby'\n"
                "                    phase.last_info['lobby_score'] = round(lobby.score(), 3)")
        replacement=("            if ph == 'WAITING' and not phase.last_info.get('arena_like'):\n"
                '                _lobby_evidence = lobby.observe()\n'
                "                phase.last_info['controller_lobby'] = _lobby_evidence\n"
                "                if _lobby_evidence.get('waiting_visible'):\n"
                "                    phase.last_info['menu_kind'] = 'waiting'\n"
                "                    _wake_controller(now, _lobby_evidence)\n"
                "                elif _app_lobby.match_ready(_lobby_evidence):\n"
                "                    phase.last_info['menu_kind'] = 'lobby'\n"
                "                    phase.last_info['lobby_score'] = round(_lobby_evidence['score'], 3)\n"
                "                elif _lobby_evidence['word_visible']:\n"
                "                    phase.last_info['menu_kind'] = None\n"
                '                    _wake_controller(now, _lobby_evidence)')
        assert anchor in text;text=text.replace(anchor,replacement,1)
        anchor="            if lobby.visible():\n                print('[auto] matching lobby confirmed')"
        replacement=("            _lobby_evidence = lobby.observe()\n"
            "            if _app_lobby.needs_controller(_lobby_evidence):\n"
            '                _wake_controller(tick, _lobby_evidence)\n'
            "            if _app_lobby.match_ready(_lobby_evidence) or (_lobby_evidence.get('waiting_visible') and _lobby_evidence['x_visible']):\n"
            "                print('[auto] matching lobby confirmed')")
        assert anchor in text;text=text.replace(anchor,replacement,1)
        text=text.replace('            args.dry = True','            raise RuntimeError("虚拟手柄创建失败，请检查ViGEmBus驱动。") from e',1)
        anchor='        while True:\n            now = control_time()'
        replacement=('        while True:\n            _desktop_state = _desktop.loop_tick(pad)\n'
                     '            if _desktop_state == "paused":\n                time.sleep(.1)\n                continue\n'
                     '            if _desktop_state == "resumed":\n                fresh_tracking()\n'
                     '            now = control_time()')
        assert anchor in text;text=text.replace(anchor,replacement,1)
        text=text.replace('            match_accel_mode = endgame_schedule.mode(now, match_started)',
            '            match_accel_mode = endgame_schedule.mode(now, match_started)\n'
            '            match_accel_mode = _desktop.effective_mode(match_accel_mode,policy,pad)',1)
        text=text.replace('            ph = phase.update(img, snakes, flags, now)',
            '            ph = phase.update(img, snakes, flags, now)\n            _desktop.phase_update(ph,red,now,match_started)',1)
        text=text.replace('                dec = fixed_accel_decision(dec, match_accel_mode)',
            '                dec = fixed_accel_decision(dec, match_accel_mode)\n                dec = _desktop.filter_decision(dec,policy)',1)
        text=text.replace('        while control_time() < deadline:\n            tick = control_time()',
            '        while control_time() < deadline:\n'
            '            if _desktop.loop_tick(pad) == "paused":\n                time.sleep(.1)\n                continue\n'
            '            tick = control_time()',1)
        text=text.replace("        if hasattr(vision,'close'):\n            vision.close()",
            "        if hasattr(vision,'close'):\n            vision.close()\n        if hasattr(lobby,'close'):\n            lobby.close()",1)
    if name=='run_series':
        text=text.replace('import argparse\n','import argparse\nimport app_runtime_control as _desktop\n',1)
        text=text.replace('    for i in range(len(results)+1, args.matches + 1):',
            '    for i in range(len(results)+1, args.matches + 1):\n'
            '        if _desktop.stop_requested():break\n        _desktop.match_started(i,args.matches)',1)
        text=text.replace('        elapsed = time.time() - t0','        if _desktop.stop_requested():break\n        elapsed = time.time() - t0',1)
        text=text.replace('        results.append(d)','        results.append(d)\n        _desktop.match_completed(i,d)',1)
        text=text.replace("        d['result_image']=fresh_shots[-1] if fresh_shots else None",
            "        d['result_image']=fresh_shots[-1] if fresh_shots else None\n"
            "        if not d['result_image']:raise RuntimeError('未确认本局结算，已停止；本局未计入完成局数。')",1)
        text=text.replace('            time.sleep(args.pause)','            if _desktop.wait_pause(args.pause):break',1)
    return text
