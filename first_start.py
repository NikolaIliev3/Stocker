"""Prepares Stocker on this computer. Stocker.bat runs it, and it needs only Python.

It makes a folder ``env`` beside this file with the libraries Stocker uses, tests
that Stocker starts, and puts a shortcut on the desktop. Nothing else on the
computer is changed.
"""
import argparse
import os
import subprocess
import sys
import tempfile
import venv
from pathlib import Path

from stocker.ready import is_ready, mark

ROOT = Path(__file__).resolve().parent
FOLDER = ROOT / "env"
PYTHON = FOLDER / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

# Windows' older shortcut tool cannot write names in letters the system language
# lacks, so this uses the newer one that takes any name.
SHORTCUT = r"""
$ErrorActionPreference = 'Stop'
Add-Type -TypeDefinition @'
using System; using System.Text; using System.Runtime.InteropServices; using System.Runtime.InteropServices.ComTypes;
[ComImport, Guid("00021401-0000-0000-C000-000000000046")] class ShellLink {}
[ComImport, InterfaceType(ComInterfaceType.InterfaceIsIUnknown), Guid("000214F9-0000-0000-C000-000000000046")]
interface IShellLinkW {
  void GetPath([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder a, int b, IntPtr c, uint d);
  void GetIDList(out IntPtr a); void SetIDList(IntPtr a);
  void GetDescription([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder a, int b);
  void SetDescription([MarshalAs(UnmanagedType.LPWStr)] string a);
  void GetWorkingDirectory([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder a, int b);
  void SetWorkingDirectory([MarshalAs(UnmanagedType.LPWStr)] string a);
  void GetArguments([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder a, int b);
  void SetArguments([MarshalAs(UnmanagedType.LPWStr)] string a);
  void GetHotkey(out short a); void SetHotkey(short a); void GetShowCmd(out int a); void SetShowCmd(int a);
  void GetIconLocation([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder a, int b, out int c);
  void SetIconLocation([MarshalAs(UnmanagedType.LPWStr)] string a, int b);
  void SetRelativePath([MarshalAs(UnmanagedType.LPWStr)] string a, uint b);
  void Resolve(IntPtr a, uint b);
  void SetPath([MarshalAs(UnmanagedType.LPWStr)] string a);
}
public static class Maker {
  public static void Make(string file, string target, string arguments, string folder, string icon) {
    var link = (IShellLinkW)new ShellLink();
    link.SetPath(target); link.SetArguments(arguments); link.SetWorkingDirectory(folder);
    link.SetIconLocation(icon, 0); link.SetDescription("Stocker");
    ((IPersistFile)link).Save(file, true);
  }
}
'@
$ErrorActionPreference = 'Stop'
$root = $env:STOCKER_ROOT
$desktop = [Environment]::GetFolderPath('Desktop')
[Maker]::Make("$desktop\Stocker.lnk", "$root\env\Scripts\pythonw.exe", '"' + "$root\Stocker.pyw" + '"', $root, "$root\stocker\web\stocker.ico")
if (Test-Path "$desktop\Stocker.lnk") { 'shortcut made' } else { exit 1 }
"""


def say(english: str, bulgarian: str) -> None:
    print(f"\n{english}\n{bulgarian}", flush=True)


def shortcut() -> bool:
    """Make the shortcut and look whether it is really there."""
    with tempfile.TemporaryDirectory() as folder:
        script = Path(folder, "shortcut.ps1")
        script.write_text(SHORTCUT, encoding="utf-8-sig")
        done = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)],
                              capture_output=True, env={**os.environ, "STOCKER_ROOT": str(ROOT)}, check=False)
    made = done.returncode == 0 and b"shortcut made" in done.stdout
    if not made:
        print((done.stderr or done.stdout).decode("utf-8", "replace")[-600:])
    return made


def main() -> int:
    options = argparse.ArgumentParser()
    options.add_argument("--no-shortcut", action="store_true")
    chosen = options.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if is_ready(ROOT) and PYTHON.exists():
        return 0
    say("Preparing Stocker. This takes a few minutes and happens once.",
        "Подготвяме Stocker. Отнема няколко минути и се прави само веднъж.")
    if not PYTHON.exists():
        venv.create(FOLDER, with_pip=True)
    install = [str(PYTHON), "-m", "pip", "install", "--disable-pip-version-check", "--quiet", "-r"]
    if subprocess.run([*install, "requirements.txt"], cwd=ROOT, check=False).returncode:
        say("The libraries could not be installed. Check the internet connection and open Stocker.bat again.",
            "Библиотеките не можаха да се инсталират. Проверете интернет връзката и отворете Stocker.bat отново.")
        return 1
    if subprocess.run([*install, "requirements-window.txt"], cwd=ROOT, check=False).returncode:
        say("The library for Stocker's own window is not available here, so Stocker will open in Microsoft Edge.",
            "Библиотеката за собствен прозорец не е налична тук и Stocker ще се отваря в Microsoft Edge.")
    if subprocess.run([str(PYTHON), "-m", "stocker", "--self-check"], cwd=ROOT, check=False).returncode:
        say("Stocker was installed but did not pass its test. Send the text above to whoever helps you with it.",
            "Stocker е инсталиран, но не премина проверката. Изпратете текста по-горе на човека, който ви помага.")
        return 1
    mark(ROOT)
    if os.name == "nt" and not chosen.no_shortcut:
        if shortcut():
            say("Ready. There is a Stocker shortcut on the desktop.", "Готово. На работния плот има пряк път Stocker.")
        else:
            say("Ready. The shortcut could not be made, so start Stocker with Stocker.bat.",
                "Готово. Прекият път не можа да се създаде, затова стартирайте Stocker със Stocker.bat.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
