"""Optional SMTP email notification utility (replaces MATLAB ``mailTome.m``).

Credentials are supplied explicitly or read from environment variables
(``GCM_SMTP_HOST``, ``GCM_SMTP_PORT``, ``GCM_SMTP_USER``, ``GCM_SMTP_PASSWORD``)
rather than hardcoded in source files.
"""

from __future__ import annotations

import mimetypes
import os
import smtplib
from email.message import EmailMessage
from pathlib import Path
from typing import Iterable


def send_notification_email(
    recipient: str,
    subject: str = "Generalized Cell Mapping run completed",
    body: str = "Your Generalized Cell Mapping computation has finished.",
    attachments: Iterable[str | Path] = (),
    smtp_host: str | None = None,
    smtp_port: int | None = None,
    username: str | None = None,
    password: str | None = None,
    use_ssl: bool = True,
) -> None:
    """Send a completion notification email with optional plot/report attachments."""
    host = smtp_host or os.environ.get("GCM_SMTP_HOST", "smtp.qq.com")
    port = smtp_port or int(os.environ.get("GCM_SMTP_PORT", "465" if use_ssl else "587"))
    user = username or os.environ.get("GCM_SMTP_USER")
    pwd = password or os.environ.get("GCM_SMTP_PASSWORD")

    if not user or not pwd:
        raise ValueError(
            "SMTP username and password must be provided via arguments or "
            "GCM_SMTP_USER / GCM_SMTP_PASSWORD environment variables."
        )

    msg = EmailMessage()
    msg["From"] = user
    msg["To"] = recipient
    msg["Subject"] = subject
    msg.set_content(body)

    for att in attachments:
        path = Path(att)
        data = path.read_bytes()
        mime, _ = mimetypes.guess_type(path.name)
        maintype, subtype = (mime.split("/", 1) if mime else ("application", "octet-stream"))
        msg.add_attachment(data, maintype=maintype, subtype=subtype, filename=path.name)

    if use_ssl:
        with smtplib.SMTP_SSL(host, port, timeout=30) as server:
            server.login(user, pwd)
            server.send_message(msg)
    else:
        with smtplib.SMTP(host, port, timeout=30) as server:
            server.starttls()
            server.login(user, pwd)
            server.send_message(msg)
