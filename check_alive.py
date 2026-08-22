"""
엔진이 살아 있는지 외부에서 확인하는 진단 스크립트.

사용법: python check_alive.py
  - heartbeat.txt 파일이 있고 최근 5분 이내면 OK
  - 없거나 오래되면 ALERT
"""
import os
import sys
from datetime import datetime, timedelta

ROOT = os.path.dirname(os.path.abspath(__file__))
HEARTBEAT = os.path.join(ROOT, "memory_store", "heartbeat.txt")
SHADOW = os.path.join(ROOT, "memory_store", "shadow_trades.jsonl")
ALERT_THRESHOLD_MIN = 5


def main():
    if not os.path.exists(HEARTBEAT):
        print(f"[ALERT] No heartbeat file at {HEARTBEAT}")
        print("        Engine has not started yet, or never wrote heartbeat.")
        return 2

    mtime = os.path.getmtime(HEARTBEAT)
    age = datetime.now() - datetime.fromtimestamp(mtime)
    age_min = age.total_seconds() / 60
    with open(HEARTBEAT, encoding="utf-8") as f:
        last_label = f.read().strip()

    print(f"Heartbeat: {last_label}")
    print(f"  Age: {age_min:.1f} min")

    if age > timedelta(minutes=ALERT_THRESHOLD_MIN):
        print(f"\n[ALERT] Heartbeat is older than {ALERT_THRESHOLD_MIN}min — engine likely DEAD.")
        if os.path.exists(SHADOW):
            sm = os.path.getmtime(SHADOW)
            sm_age = (datetime.now() - datetime.fromtimestamp(sm)).total_seconds() / 60
            print(f"        shadow_trades.jsonl last write: {sm_age:.0f}min ago")
        return 2

    print("\n[OK] Engine is alive.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
