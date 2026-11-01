"""Create a portable v1.1.0 folder after packaged acceptance passes."""
from pathlib import Path
import hashlib,json,shutil,sys

def manifest(destination):
    destination=Path(destination)
    hashes={p.relative_to(destination).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(destination.rglob('*')) if p.is_file() and p.name!='文件校验.json'}
    (destination/'文件校验.json').write_text(json.dumps(hashes,ensure_ascii=False,indent=2),encoding='utf8')
    return hashes

def release(destination):
    root=Path(__file__).resolve().parent;destination=Path(destination)
    if destination.exists():raise FileExistsError('交付目录已存在：'+str(destination))
    checks=root/'验收工作'
    for name in ('packaged_tests.json','strategy_probe.json','capture_probe.json','界面/界面检查.json'):
        if not json.loads((checks/name).read_text(encoding='utf8')).get('passed'):raise RuntimeError('验收未通过：'+name)
    shutil.copytree(root/'dist/SnakeAssistant110',destination,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for name in ('使用说明.md','策略与参数说明.md','更新说明_1.1.0.md','第355局默认配置.json','runtime_versions.json','使用声明与免责声明.txt'):
        shutil.copy2(root/name,destination/name)
    for name in ('驱动安装包','第三方许可'):shutil.copytree(root/name,destination/name,dirs_exist_ok=True)
    source=destination/'源码';source.mkdir()
    for p in root.iterdir():
        if p.is_file() and p.suffix in ('.py','.json','.manifest','.ico','.txt'):
            shutil.copy2(p,source/p.name)
    for name in ('engine','engines','app_assets','capture_deps','实机代码快照'):
        shutil.copytree(root/name,source/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    reports=destination/'验收记录';reports.mkdir()
    for name in ('packaged_tests.json','strategy_probe.json','capture_probe.json','packaged_ui.png','source_tests.json'):
        shutil.copy2(checks/name,reports/name)
    shutil.copytree(checks/'界面',reports/'设置页面')
    manifest(destination)
    return destination

if __name__=='__main__':print(release(sys.argv[1]))
