from datetime import datetime


def now_time_iso():
    return datetime.now().isoformat(timespec="seconds")
