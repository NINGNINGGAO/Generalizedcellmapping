"""Optional SMTP email notification utility using environment-configured credentials."""

from __future__ import annotations

import mimetypes
import os
import smtplib
from dataclasses import dataclass
from email.message import EmailMessage
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class EmailConfig:
    """SMTP connection settings for completion notifications."""

    smtp_host: str = "smtp.qq.com"
    smtp_port: int = 465
    username: str = ""
    password: str = ""
    use_ssl: bool = True

    @classmethod
    def from_env(cls, use_ssl: bool = True) -> EmailConfig:
        """Load SMTP settings from ``GCM_SMTP_*`` environment variables."""
        default_port = "465" if use_ssl else "587"
        return cls(
            smtp_host=os.environ.get("GCM_SMTP_HOST", "smtp.qq.com"),
            smtp_port=int(os.environ.get("GCM_SMTP_PORT", default_port)),
            username=os.environ.get("GCM_SMTP_USER", ""),
            password=os.environ.get("GCM_SMTP_PASSWORD", ""),
            use_ssl=use_ssl,
        )


def send_completion_email(
    recipient: str,
    subject: str = "Generalized Cell Mapping run completed",
    body: str = "Your Generalized Cell Mapping computation has finished.",
    attachments: Iterable[str | Path] = (),
    email_config: EmailConfig | None = None,
) -> None:
    """Send a completion notification email with optional figure/report attachments."""
    cfg = email_config if email_config is not None else EmailConfig.from_env()
    if not cfg.username or not cfg.password:
        raise ValueError(
            "SMTP username and password must be provided via EmailConfig or "
            "GCM_SMTP_USER / GCM_SMTP_PASSWORD environment variables."
        )

    message = EmailMessage()
    message["From"] = cfg.username
    message["To"] = recipient
    message["Subject"] = subject
    message.set_content(body)

    for attachment in attachments:
        file_path = Path(attachment)
        payload = file_path.read_bytes()
        mime_type, _ = mimetypes.guess_type(file_path.name)
        main_type, sub_type = (
            mime_type.split("/", 1) if mime_type else ("application", "octet-stream")
        )
        message.add_attachment(
            payload, maintype=main_type, subtype=sub_type, filename=file_path.name
        )

    if cfg.use_ssl:
        with smtplib.SMTP_SSL(cfg.smtp_host, cfg.smtp_port, timeout=30) as server:
            server.login(cfg.username, cfg.password)
            server.send_message(message)
    else:
        with smtplib.SMTP(cfg.smtp_host, cfg.smtp_port, timeout=30) as server:
            server.starttls()
            server.login(cfg.username, cfg.password)
            server.send_message(message)
