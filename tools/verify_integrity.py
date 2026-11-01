#!/usr/bin/env python3
"""校验仓库里受哈希保护的文件，确认检出的字节与清单完全一致。

用法：
    python tools/verify_integrity.py

检查三项内容：
    1. 源码/baseline.json 登记的引擎模块 SHA-256；
    2. 源码/app_assets/notice_manifest.json 登记的资源、声明正文 SHA-256；
    3. app_notice_anchor.py 里写死的清单摘要与磁盘上的清单是否一致
       （清单被改过而锚点没重签，程序会判定签名无效）。

为什么要单独检查：.gitattributes 一旦对上述文件做了换行转换（CRLF ↔ LF），
哈希就会变化，程序启动时会判定“引擎或声明被修改”。这个脚本在本地和 CI
上都能在提交/合并前发现问题，不需要安装 cv2、vgamepad 等依赖。
"""
import ast
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "源码"

# CI 上的 Python 3.9 输出管道默认用系统代码页，中文会编码失败
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def load(path):
    # 清单由 Windows 侧脚本生成，允许带 UTF-8 BOM
    return json.loads(path.read_text(encoding="utf-8-sig"))


def compare(errors, relative, expected, checked):
    path = SRC / relative
    checked.append(relative)
    if not path.is_file():
        errors.append(f"缺少文件：{relative}")
        return
    actual = digest(path)
    if actual.lower() != str(expected).lower():
        errors.append(f"哈希不符：{relative}\n  期望 {expected}\n  实际 {actual}")


def anchor_digest(errors):
    """读取 app_notice_anchor.py 里写死的清单摘要。"""
    path = SRC / "app_notice_anchor.py"
    if not path.is_file():
        return None
    try:
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    except SyntaxError as exc:
        errors.append(f"app_notice_anchor.py 无法解析：{exc}")
        return None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "MANIFEST_SHA256":
                    value = getattr(node.value, "value", None)
                    if isinstance(value, str):
                        return value
    errors.append("app_notice_anchor.py 中没有 MANIFEST_SHA256")
    return None


def main():
    errors = []
    checked = []

    baseline = load(SRC / "baseline.json")
    # 1.0.x 用 sha256 键，1.1.0 起用 files 键
    modules = baseline.get("sha256") or baseline.get("files") or {}
    if not modules:
        errors.append("baseline.json 中没有任何引擎模块哈希")
    for relative, expected in sorted(modules.items()):
        compare(errors, "engine/" + relative, expected, checked)

    manifest_path = SRC / "app_assets" / "notice_manifest.json"
    manifest = load(manifest_path)
    for relative, expected in sorted(manifest["resources"].items()):
        compare(errors, relative, expected, checked)
    compare(errors, manifest["notice_file"], manifest["notice_sha256"], checked)

    # 清单摘要与签名文件：清单改过而锚点没同步时，真实程序会拒绝签名
    expected_manifest = anchor_digest(errors)
    if expected_manifest and digest(manifest_path).lower() != expected_manifest.lower():
        errors.append(
            "清单摘要与 app_notice_anchor.py 不一致：\n"
            f"  锚点 {expected_manifest}\n  实际 {digest(manifest_path)}"
        )
    signature = SRC / "app_assets" / "notice_manifest.sig"
    if not signature.is_file():
        errors.append("缺少签名文件：app_assets/notice_manifest.sig")
    elif manifest.get("schema") == 1 and signature.stat().st_size < 256:
        errors.append("签名文件长度异常：app_assets/notice_manifest.sig")

    # 参数目录是程序运行的必需文件，顺便确认它是合法 JSON
    try:
        catalog = load(SRC / "parameter_catalog.json")
        if not catalog.get("parameters"):
            errors.append("parameter_catalog.json 中没有 parameters 字段")
    except (OSError, ValueError) as exc:
        errors.append(f"parameter_catalog.json 无法解析：{exc}")

    if errors:
        print("完整性校验失败：\n")
        for item in errors:
            print("  - " + item)
        print("\n提示：检查 .gitattributes 是否对受保护文件启用了换行转换。")
        return 1

    print(f"完整性校验通过：{len(checked)} 个受保护文件全部匹配。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
