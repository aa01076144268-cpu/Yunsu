"""평일 아침 장전(08:45 KST) · 장초반(09:06 KST) 송차드 수급·대장주 자동 알림 스크립트."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.songchard import (
    fetch_overnight_us_sectors,
    format_morning_alert_text,
    run_songchard_scan,
    send_push_notification,
)


def main() -> int:
    scan = run_songchard_scan()
    us_sectors = fetch_overnight_us_sectors()
    title, body = format_morning_alert_text(scan, us_sectors=us_sectors)
    print(title)
    print("=" * 60)
    print(body)
    print("=" * 60)

    ntfy_topic = os.environ.get("NTFY_TOPIC", "").strip()
    discord_wh = os.environ.get("DISCORD_WEBHOOK", "").strip()
    tg_token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    tg_chat = os.environ.get("TELEGRAM_CHAT_ID", "").strip()

    if ntfy_topic:
        ok, msg = send_push_notification("ntfy", title, body, ntfy_topic=ntfy_topic)
        print("[ntfy]", ok, msg)
    if discord_wh:
        ok, msg = send_push_notification("discord", title, body, discord_webhook=discord_wh)
        print("[discord]", ok, msg)
    if tg_token and tg_chat:
        ok, msg = send_push_notification(
            "telegram", title, body, telegram_token=tg_token, telegram_chat_id=tg_chat
        )
        print("[telegram]", ok, msg)

    if not any((ntfy_topic, discord_wh, (tg_token and tg_chat))):
        print("알림 채널 환경변수 미설정 - 콘솔 출력만 완료")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
