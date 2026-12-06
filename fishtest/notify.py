"""Telegram notifications of the runner: a message when a test starts
building, starts playing, and when it ends (finished, stopped, failed, or put
back in the queue).

On only when both environment variables are set:

    TELEGRAM_BOT_TOKEN   token of the bot (from @BotFather)
    TELEGRAM_CHAT_ID     chat, group or channel the bot writes to

The messages are sent by a background thread, in order, so a slow or
unreachable Telegram never delays or fails a test: an error is only printed.
"""

from __future__ import annotations

import html
import json
import math
import os
import queue
import threading
import urllib.error
import urllib.parse
import urllib.request

import stats as S

MAX_TEXT = 4000          # Telegram's limit is 4096 characters

_queue: queue.Queue | None = None
_lock = threading.Lock()


def _credentials() -> tuple[str, str] | None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    return (token, chat) if token and chat else None


def enabled() -> bool:
    return _credentials() is not None


def _post(token: str, chat: str, text: str):
    data = urllib.parse.urlencode({"chat_id": chat, "text": text, "parse_mode": "HTML",
                                   "disable_web_page_preview": "true"}).encode()
    req = urllib.request.Request(f"https://api.telegram.org/bot{token}/sendMessage", data=data)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            resp.read()
    except urllib.error.HTTPError as e:
        # Never print the URL: it holds the token
        try:
            detail = json.loads(e.read()).get("description", "")
        except Exception:
            detail = ""
        print(f"Telegram: HTTP {e.code} {detail}", flush=True)
    except (urllib.error.URLError, OSError) as e:
        print(f"Telegram: {getattr(e, 'reason', e)}", flush=True)


def _worker(q: queue.Queue):
    while True:
        text = q.get()
        creds = _credentials()
        if creds:
            _post(*creds, text)


def send(text: str):
    """Queues a message (HTML) when the notifications are on."""
    global _queue
    if not enabled():
        return
    with _lock:
        if _queue is None:
            _queue = queue.Queue()
            threading.Thread(target=_worker, args=(_queue,), name="telegram", daemon=True).start()
    if len(text) > MAX_TEXT:
        text = text[:MAX_TEXT] + "…"
    _queue.put(text)


# ---------------------------------------------------------------- messages

def _e(s) -> str:
    return html.escape(str(s), quote=False)


def _title(run: dict) -> str:
    kind = {"sprt": "SPRT", "numgames": "games", "spsa": "SPSA"}.get(run["test_type"], run["test_type"])
    t = (f"<b>#{run['id']}</b> {_e(run['new_ref'])} ({run['new_sha'][:7]})"
         f" vs {_e(run['base_ref'])} ({run['base_sha'][:7]})\n"
         f"{_e(run['tc'])}, {kind}")
    if run["test_type"] == "sprt":
        t += f" [{run['elo0']:g}, {run['elo1']:g}]" + ("" if run["elo_model"] == "normalized"
                                                     else " logistic")
    if run["threads"] > 1:
        t += f", {run['threads']} threads"
    if run.get("username"):
        t += f", by {_e(run['username'])}"
    if run.get("info"):
        info = run["info"].strip().splitlines()[0][:200]
        t += f"\n<i>{_e(info)}</i>"
    return t


def _duration(s: float) -> str:
    s = int(s)
    h, m = divmod(s // 60, 60)
    return f"{h}h{m:02d}" if h else f"{m}m{s % 60:02d}s"


def _results(run: dict) -> str:
    penta = run["penta"]
    games = run["wins"] + run["losses"] + run["draws"]
    if not games:
        return "No games played."
    lines = []
    if run["test_type"] == "spsa":
        lines.append(f"SPSA: {sum(penta)}/{run['num_games'] // 2} iterations")
    elif run["test_type"] == "sprt":
        lo, hi = S.sprt_bounds(run["alpha"], run["beta"])
        lines.append(f"LLR: {run['llr']:.2f} ({lo:.2f}, {hi:.2f})")
    es = S.elo_stats(penta)
    ci = "inf" if math.isinf(es["elo_ci"]) else f"{es['elo_ci']:.2f}"
    nci = "inf" if math.isinf(es["nelo_ci"]) else f"{es['nelo_ci']:.2f}"
    if run["test_type"] != "spsa":
        lines.append(f"Elo: {es['elo']:.2f} ± {ci}, nElo: {es['nelo']:.2f} ± {nci}, "
                     f"LOS: {es['los'] * 100:.1f}%")
    lines.append(f"Total: {games} W: {run['wins']} L: {run['losses']} D: {run['draws']}")
    lines.append("Ptnml(0-2): " + ", ".join(str(c) for c in penta))
    if run["crashes"] or run["time_losses"] or run["illegal_moves"]:
        lines.append(f"Crashes: {run['crashes']} Time losses: {run['time_losses']} "
                     f"Illegal moves: {run['illegal_moves']}")
    if run["play_seconds"]:
        lines.append(f"Time: {_duration(run['play_seconds'])}")
    return "\n".join(lines)


def building(run: dict):
    games = run["wins"] + run["losses"] + run["draws"]
    resumed = f"\nResuming after {games} games." if games else ""
    send(f"🔨 Building\n{_title(run)}{resumed}")


def playing(run: dict, workers: int):
    benches = "".join(f"\n{side} bench: {_e(run[f'{side}_bench'])}"
                      for side in ("new", "base") if run[f"{side}_bench"])
    send(f"▶️ Playing with {workers} workers\n{_title(run)}{benches}")


def finished(run: dict):
    result = run["result"]
    if run["test_type"] == "numgames" and not result and run["wins"] + run["losses"] + run["draws"]:
        es = S.elo_stats(run["penta"])
        result = ("passed" if es["elo"] - es["elo_ci"] > 0 else
                  "failed" if es["elo"] + es["elo_ci"] < 0 else "")
    head = {"passed": "✅ Passed", "failed": "❌ Failed"}.get(result, "🏁 Finished")
    send(f"{head}\n{_title(run)}\n\n<pre>{_e(_results(run))}</pre>")


def stopped(run: dict):
    send(f"⏹ Stopped\n{_title(run)}\n\n<pre>{_e(_results(run))}</pre>")


def requeued(run: dict, reason: str):
    send(f"⏸ Back in the queue ({_e(reason)})\n{_title(run)}")


def error(run: dict, msg: str):
    msg = msg.strip()
    if len(msg) > 1500:
        msg = "…" + msg[-1500:]          # the end of a traceback says the most
    send(f"💥 Error\n{_title(run)}\n\n<pre>{_e(msg)}</pre>")
