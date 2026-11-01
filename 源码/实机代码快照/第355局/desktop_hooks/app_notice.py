"""Signed distribution diagnostics with an optional, user-confirmed reminder."""
import ctypes,hashlib,json,struct,sys
from pathlib import Path
from ctypes import wintypes as W
from app_paths import BASE
from app_notice_anchor import PUBLIC_MODULUS_HEX,PUBLIC_EXPONENT,MANIFEST_SHA256

NOTICE_NAME='使用声明与免责声明.txt'
AUTHOR='101010'

class NoticeIntegrityError(RuntimeError):pass

def signature_valid(payload,signature):
    """Windows CNG verifies RSA-4096 / PKCS#1 v1.5 / SHA-256."""
    native=ctypes.WinDLL('bcrypt.dll')
    handle=ctypes.c_void_p;ptr=ctypes.c_void_p;ulong=W.ULONG
    native.BCryptOpenAlgorithmProvider.argtypes=[ctypes.POINTER(handle),W.LPCWSTR,W.LPCWSTR,ulong]
    native.BCryptImportKeyPair.argtypes=[handle,handle,W.LPCWSTR,ctypes.POINTER(handle),ptr,ulong,ulong]
    native.BCryptVerifySignature.argtypes=[handle,ptr,ptr,ulong,ptr,ulong,ulong]
    native.BCryptDestroyKey.argtypes=[handle];native.BCryptCloseAlgorithmProvider.argtypes=[handle,ulong]
    for name in('BCryptOpenAlgorithmProvider','BCryptImportKeyPair','BCryptVerifySignature','BCryptDestroyKey','BCryptCloseAlgorithmProvider'):
        getattr(native,name).restype=ctypes.c_long
    modulus=bytes.fromhex(PUBLIC_MODULUS_HEX);exponent=PUBLIC_EXPONENT.to_bytes((PUBLIC_EXPONENT.bit_length()+7)//8,'big')
    if len(signature)!=len(modulus):return False
    blob=struct.pack('<6I',0x31415352,len(modulus)*8,len(exponent),len(modulus),0,0)+exponent+modulus
    key=handle();algorithm=handle()
    class Padding(ctypes.Structure):_fields_=[('algorithm',W.LPCWSTR)]
    try:
        if native.BCryptOpenAlgorithmProvider(ctypes.byref(algorithm),'RSA',None,0)!=0:return False
        raw=ctypes.create_string_buffer(blob)
        if native.BCryptImportKeyPair(algorithm,None,'RSAPUBLICBLOB',ctypes.byref(key),raw,len(blob),0)!=0:return False
        digest=hashlib.sha256(payload).digest();hashed=ctypes.create_string_buffer(digest);signed=ctypes.create_string_buffer(signature)
        padding=Padding('SHA256')
        return native.BCryptVerifySignature(key,ctypes.byref(padding),hashed,len(digest),signed,len(signature),2)==0
    finally:
        if key:native.BCryptDestroyKey(key)
        if algorithm:native.BCryptCloseAlgorithmProvider(algorithm,0)

def distribution_root():return Path(sys.executable).resolve().parent if getattr(sys,'frozen',False)else BASE

def verify_at(root,resources,check_assets=True):
    root=Path(root);resources=Path(resources)
    try:
        payload=(resources/'app_assets/notice_manifest.json').read_bytes()
        signed=(resources/'app_assets/notice_manifest.sig').read_bytes()
        if hashlib.sha256(payload).hexdigest()!=MANIFEST_SHA256 or not signature_valid(payload,signed):
            raise NoticeIntegrityError('声明签名无效或校验材料被修改。')
        manifest=json.loads(payload.decode('utf8'))
        if manifest.get('author')!=AUTHOR or manifest.get('notice_file')!=NOTICE_NAME:raise NoticeIntegrityError('作者或声明信息不一致。')
        notice=(root/NOTICE_NAME).read_bytes()
        if hashlib.sha256(notice).hexdigest()!=manifest['notice_sha256']:raise NoticeIntegrityError('使用声明与免责声明已被修改。')
        if check_assets:
            for name,expected in manifest['resources'].items():
                path=resources/name
                if not path.resolve().is_relative_to(resources.resolve()):raise NoticeIntegrityError('校验材料中的文件位置无效。')
                if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:raise NoticeIntegrityError('受保护的程序资源已被修改：'+name)
        return notice.decode('utf-8-sig')
    except NoticeIntegrityError:raise
    except (OSError,ValueError,KeyError,TypeError)as exc:
        raise NoticeIntegrityError('使用声明或签名材料缺失、损坏或无法读取，请恢复完整原始软件包。')from exc

def verify_distribution(check_assets=True):return verify_at(distribution_root(),BASE,check_assets)


def notice_warning():
    """Validation failure is information, not permission to stop a worker."""
    try:verify_distribution()
    except NoticeIntegrityError as exc:return str(exc)
    return ''


_acknowledged=set()

def confirm_notice(parent=None,ask=None):
    """Ask once per warning per GUI session. Cancel never starts control."""
    warning=notice_warning()
    if not warning or warning in _acknowledged:return True
    text=(warning+'\n\n软件作者：101010。仅供学习交流。\n'
          '当前为提醒模式，您可以确认后继续运行。声明页将展示内置原文；游戏中不会因声明变化停止控制。\n\n'
          '点击“确定”继续，点击“取消”返回。')
    if ask is None:
        hwnd=int(parent.winfo_id())if parent is not None else 0
        dialog=ctypes.windll.user32.MessageBoxW
        dialog.argtypes=[W.HWND,W.LPCWSTR,W.LPCWSTR,W.UINT];dialog.restype=ctypes.c_int
        accepted=dialog(hwnd,text,'使用声明完整性提醒',0x131)==1
    else:accepted=bool(ask(text))
    if accepted:_acknowledged.add(warning)
    return accepted


def display_notice():
    """Keep the original author statement readable even without external files."""
    try:return verify_distribution(check_assets=False)
    except NoticeIntegrityError as exc:
        from app_notice_text import NOTICE_TEXT
        return NOTICE_TEXT+'\n\n【完整性提醒】'+str(exc)+'\n以上为软件内置的原始声明副本。当前采用提醒模式，确认后可继续运行。'


def log_notice_warning():
    warning=notice_warning()
    if warning:print('[声明提醒] '+warning+' 提醒模式：继续运行，不停止控制。',flush=True)
