"""국장 개장 후 추세 확인(09:30 KST) · 미장 개장 후 추세 확인(00:00 KST) 테스타 이평선 자동 알림 스크립트.

GitHub Actions에서 실행하며 기존 등록된 비밀키(NTFY_TOPIC / DISCORD_WEBHOOK / TELEGRAM_*)를 그대로 사용합니다.
환경변수 ALERT_MARKET:
  - auto (기본): KST 07:00~17:59 → 국장(kr), 그 외(18:00~06:59) → 미장(us)
  - kr         : 국내 거래대금 상위 80종목 스캔
  - us         : 미국 주요 종목 실시간 스캔
  - both       : 국장 + 미장 각각 발송
"""
from __future__ import annotations

import datetime as dt
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.testa import (
    KST,
    format_testa_alert_text,
    scan_testa_kr,
    scan_testa_us_live,
    send_push_notification,
)


def _dispatch(title: str, body: str) -> None:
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


def main() -> int:
    mode = os.environ.get("ALERT_MARKET", "auto").strip().lower()
    if len(sys.argv) >= 2 and sys.argv[1].strip().lower() in ("auto", "kr", "us", "both"):
        mode = sys.argv[1].strip().lower()

    if mode == "auto":
        now_h = dt.datetime.now(KST).hour
        targets = ["kr"] if 7 <= now_h < 18 else ["us"]
    elif mode == "both":
        targets = ["kr", "us"]
    elif mode in ("kr", "us"):
        targets = [mode]
    else:
        targets = ["kr"]

    for mkt in targets:
        if mkt == "kr":
            scan = scan_testa_kr(pool_limit=80)
            title, body = format_testa_alert_text(scan, is_us=False)
        else:
            scan = scan_testa_us_live()
            title, body = format_testa_alert_text(scan, is_us=True)
        _dispatch(title, body)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
