"""Inspect settings pages and their saved values without starting a match."""
from pathlib import Path
import traceback
from app_paths import write_json

def main():
    from app_windows import enable_dpi
    enable_dpi()
    from app_gui import App
    from app_settings import defaults, load_profile
    from PIL import ImageGrab
    app=App();folder=Path(__file__).parent/'验收工作'/'界面';folder.mkdir(parents=True,exist_ok=True)
    def verify():
        try:
            for i,tab in enumerate(app.tabs.tabs()):
                app.tabs.select(tab);app.root.update()
                x=app.root.winfo_rootx();y=app.root.winfo_rooty()
                ImageGrab.grab(bbox=(x,y,x+app.root.winfo_width(),y+app.root.winfo_height()),all_screens=True).save(folder/(str(i+1)+'_'+app.tabs.tab(tab,'text')+'.png'))
            app.var('strategy_options','ball_slow_radius').set('6.5')
            app.var('strategy_options','long_threshold').set('45')
            app.var('controls','turn_lead_ms').set('180')
            app.var('strategies','ball_slow',True).set(False)
            assert app.save(False)
            p=load_profile()
            assert p['strategy_options']['ball_slow_radius']==6.5
            assert p['strategy_options']['long_threshold']==45
            assert p['controls']['turn_lead_ms']==180
            assert not p['strategies']['ball_slow']
            app.profile=defaults();app._load_fields();assert app.save(False)
            write_json(folder/'界面检查.json',{'passed':True,'pages':len(app.tabs.tabs()),'saved_settings_verified':True,'restored_default':True})
        except BaseException:
            write_json(folder/'界面检查.json',{'passed':False,'error':traceback.format_exc()})
        finally:app.quit()
    app.root.after(1200,verify);app.run()

if __name__=='__main__':main()
