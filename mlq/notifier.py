"""通知模組 [規則 7.4]：Telegram / Discord / Email / Console。密鑰一律從環境變數讀取。"""
from __future__ import annotations

import logging
import os
import smtplib
import threading
from email.mime.text import MIMEText

import requests

from .config import NotifyConfig

log = logging.getLogger(__name__)


class Notifier:
    def __init__(self, cfg: NotifyConfig, async_send: bool = True):
        self.cfg = cfg
        self.async_send = async_send

    def send(self, title: str, message: str) -> None:
        text = f"【MLQ】{title}\n{message}"
        log.info(text.replace("\n", " | "))
        if self.async_send:
            threading.Thread(target=self._dispatch, args=(title, text), daemon=True).start()
        else:
            self._dispatch(title, text)

    def _dispatch(self, title: str, text: str) -> None:
        for fn in (self._telegram, self._discord, self._email):
            try:
                fn(title, text)
            except Exception as exc:  # noqa: BLE001
                log.warning("通知失敗 %s：%s", fn.__name__, exc)

    def _telegram(self, title, text):
        c = self.cfg.telegram
        token = os.getenv(c.bot_token_env)
        if not (c.enabled and token and c.chat_id):
            return
        requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                      json={"chat_id": c.chat_id, "text": text[:4000]}, timeout=10).raise_for_status()

    def _discord(self, title, text):
        c = self.cfg.discord
        url = os.getenv(c.webhook_url_env)
        if not (c.enabled and url):
            return
        requests.post(url, json={"content": text[:1900]}, timeout=10).raise_for_status()

    def _email(self, title, text):
        c = self.cfg.email
        pwd = os.getenv(c.password_env)
        if not (c.enabled and pwd and c.to and c.username):
            return
        msg = MIMEText(text, "plain", "utf-8")
        msg["Subject"], msg["From"], msg["To"] = f"[MLQ] {title}", c.username, c.to
        with smtplib.SMTP(c.smtp_host, c.smtp_port, timeout=15) as s:
            s.starttls()
            s.login(c.username, pwd)
            s.send_message(msg)
