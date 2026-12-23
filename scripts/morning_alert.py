"""평일 장중·종가 전(09:20 · 13:30 · 15:10 KST) 테스타 트리플 이평선(5·25·75) 정배열 매수 타점 자동 알림 스크립트.

GitHub Actions에서 실행하며 기존 등록된 비밀키(NTFY_TOPIC / DISCORD_WEBHOOK / TELEGRAM_*)를 그대로 사용합니다.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.testa import (
    format_testa_alert_text,
    scan_testa_kr,
    send_push_notification,
)


def main() -> int:
    scan = scan_testa_kr(pool_limit=80)
    title, body = format_testa_alert_text(scan)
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
