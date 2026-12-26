"""Lanceur sans terminal d'AI Line Analyzer. Created by Sabir Mgalles.

1er lancement : crée l'environnement, installe les dépendances, entraîne les modèles.
Ensuite : démarre le backend et l'atelier en arrière-plan et ouvre la plateforme.
"""
from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
PY = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
LOG = ROOT / "lancement.log"
NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
LOCK_PORT = 48765
ENV = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}


def run(args, log):
    subprocess.run([str(a) for a in args], cwd=ROOT, stdout=log, stderr=log, env=ENV, check=True, creationflags=NOWIN)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def alive(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=2):
            return True
    except Exception:
        return False


def open_window(url: str):
    """Fenêtre « application » (sans barre d'adresse) avec Edge ou Chrome, sinon navigateur par défaut."""
    cands = [shutil.which(n) for n in ("msedge", "chrome", "chromium", "google-chrome")]
    for base in (os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramFiles"), os.environ.get("LOCALAPPDATA")):
        if base:
            cands += [os.path.join(base, r"Microsoft\Edge\Application\msedge.exe"),
                      os.path.join(base, r"Google\Chrome\Application\chrome.exe")]
    for exe in cands:
        if exe and os.path.exists(exe):
            subprocess.Popen([exe, f"--app={url}", "--start-maximized"])
            return
    webbrowser.open(url)


def start(say):
    with open(LOG, "w", encoding="utf-8") as log:
        ready = VENV / "installe.ok"
        req = ROOT / "requirements.txt"
        if not ready.exists() or ready.read_text() != req.read_text(encoding="utf-8"):
            say("Première installation (quelques minutes, internet requis)…")
            run([sys.executable.replace("pythonw", "python"), "-m", "venv", VENV], log)
            run([PY, "-m", "pip", "install", "-r", req], log)
            ready.write_text(req.read_text(encoding="utf-8"))
        if not (ROOT / "models" / "metrics.json").exists():
            say("Préparation des données…")
            run([PY, "data_generator.py"], log)
            say("Entraînement des modèles IA…")
            run([PY, "train_model.py"], log)

    say("Démarrage de la plateforme…")
    api_port, web_port = free_port(), free_port()
    url = f"http://127.0.0.1:{api_port}"
    env = {**ENV, "ALA_WORKSHOP_URL": f"http://localhost:{web_port}"}
    out = open(LOG, "a", encoding="utf-8")
    kw = dict(cwd=ROOT, stdout=out, stderr=out, env=env, creationflags=NOWIN)
    procs = [
        subprocess.Popen([str(PY), "-m", "uvicorn", "api.main:app", "--host", "127.0.0.1", "--port", str(api_port)], **kw),
        subprocess.Popen([str(PY), "-m", "streamlit", "run", "app.py", "--server.headless", "true",
                          "--server.address", "127.0.0.1", "--server.port", str(web_port),
                          "--browser.gatherUsageStats", "false"], **kw),
    ]
    for _ in range(120):
        if alive(url + "/health") and alive(f"http://127.0.0.1:{web_port}"):
            return url, procs
        time.sleep(1)
    for p in procs:
        p.terminate()
    raise RuntimeError("Le serveur n'a pas démarré.")


def watch(url, procs, lock):
    """Arrête tout quand le bouton Arrêter est cliqué ou que la fenêtre est fermée (3 min sans signal)."""
    import json
    lock.settimeout(2)
    started = time.time()
    try:
        while all(p.poll() is None for p in procs):
            try:                                   # un 2e clic sur l'icône rouvre la fenêtre
                conn, _ = lock.accept()
                conn.close()
                open_window(url)
            except socket.timeout:
                pass
            try:
                with urllib.request.urlopen(url + "/ui/state", timeout=3) as r:
                    s = json.load(r)
            except Exception:
                continue
            if s["stop"] or (time.time() - started > 180 and s["idle"] > 180):
                break
    finally:
        for p in procs:
            p.terminate()


def main():
    lock = socket.socket()
    try:
        lock.bind(("127.0.0.1", LOCK_PORT))
        lock.listen()
    except OSError:                                # déjà lancé : demander à rouvrir la fenêtre
        try:
            socket.create_connection(("127.0.0.1", LOCK_PORT), timeout=2).close()
        except OSError:
            pass
        return

    import tkinter as tk
    from tkinter import messagebox, ttk
    win = tk.Tk()
    win.title("AI Line Analyzer")
    win.geometry("440x150")
    win.resizable(False, False)
    tk.Label(win, text="AI Line Analyzer 4D", font=("Segoe UI", 15, "bold")).pack(pady=(14, 2))
    msg = tk.StringVar(value="Démarrage…")
    tk.Label(win, textvariable=msg).pack()
    bar = ttk.Progressbar(win, mode="indeterminate", length=360)
    bar.pack(pady=8)
    bar.start(12)
    tk.Label(win, text="Created by Sabir Mgalles", fg="#666").pack()
    box: dict = {}
    status = ["Démarrage…"]

    def work():
        try:
            box["ok"] = start(lambda t: status.__setitem__(0, t))
        except Exception as e:
            box["err"] = str(e)

    threading.Thread(target=work, daemon=True).start()

    def poll():
        msg.set(status[0])
        if box:
            win.destroy()
        else:
            win.after(200, poll)

    win.protocol("WM_DELETE_WINDOW", lambda: None)
    poll()
    win.mainloop()
    if "err" in box:
        r = tk.Tk()
        r.withdraw()
        messagebox.showerror("AI Line Analyzer", f"Échec du démarrage : {box['err']}\n\nDétails : {LOG}")
        return
    url, procs = box["ok"]
    open_window(url)
    watch(url, procs, lock)


if __name__ == "__main__":
    main()
