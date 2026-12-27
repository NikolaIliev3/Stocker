"""Starts Stocker without a console window. The desktop shortcut runs this file.

If a freshly installed update cannot start, the version before it is put back.
"""
import os
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def tell(english: str, bulgarian: str, detail: str = "") -> None:
    text = f"{english}\n\n{bulgarian}" + (f"\n\n{detail}" if detail else "")
    if os.environ.get("STOCKER_QUIET") or os.name != "nt":
        print(text, file=sys.stderr or open(os.devnull, "w"))  # noqa: SIM115
        return
    import ctypes
    ctypes.windll.user32.MessageBoxW(None, text, "Stocker", 0x30)


def put_back() -> bool:
    """Return to the previous version, if the present one was never seen to start."""
    current, previous, untested = ROOT / "stocker", ROOT / "stocker.previous", ROOT / "stocker.untested"
    if not (untested.exists() and previous.is_dir()):
        return False
    failed = ROOT / "stocker.failed"
    shutil.rmtree(failed, ignore_errors=True)
    current.rename(failed)
    shutil.copytree(previous, current)
    untested.unlink()
    return True


def main() -> int:
    try:
        from stocker.ready import is_ready
        if os.name == "nt" and (ROOT / "env").is_dir() and not is_ready(ROOT):
            # The list of libraries has changed. A visible console shows the progress.
            subprocess.run([sys.executable.replace("pythonw", "python"), str(ROOT / "first_start.py")], cwd=ROOT,
                           creationflags=subprocess.CREATE_NEW_CONSOLE, check=False)
        from stocker.window import run
        code = run()
    except Exception as error:  # noqa: BLE001 - whatever it is, the user must see it
        traceback.print_exc()
        detail = f"{type(error).__name__}: {error}"
        if put_back():
            tell("The new version of Stocker could not start, so the previous one was put back.",
                 "Новата версия на Stocker не можа да се стартира и предишната беше върната.", detail)
            return subprocess.run([sys.executable, __file__], cwd=ROOT, check=False).returncode
        tell("Stocker could not start. Open Stocker.bat to install it again. Your data is not affected.",
             "Stocker не можа да се стартира. Отворете Stocker.bat, за да го инсталирате отново. "
             "Данните ви не са засегнати.", detail)
        return 1
    if code:
        tell("Stocker is already open but does not answer. Wait a minute, or restart the computer, and try again.",
             "Stocker вече е отворен, но не отговаря. Изчакайте малко или рестартирайте компютъра и опитайте пак.")
    return code


if __name__ == "__main__":
    sys.exit(main())
