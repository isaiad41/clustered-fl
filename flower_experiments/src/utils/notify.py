"""
Experiment notification system.

Sends email notifications for:
  - Experiment suite completion (summary + results)
  - Individual experiment failures (with error details)
  - Progress updates at configurable intervals

Supports SMTP email (QQ Mail, 163, Gmail, etc.).

Configuration via environment variables or config file:
  BCAFL_NOTIFY_EMAIL     - Recipient email
  BCAFL_SMTP_SERVER      - SMTP server (e.g., smtp.qq.com)
  BCAFL_SMTP_PORT        - SMTP port (default 465 for SSL)
  BCAFL_SMTP_USER        - SMTP login username
  BCAFL_SMTP_PASS        - SMTP password or app-specific password

Setup instructions:
  For QQ Mail:
    1. Open QQ邮箱 → 设置 → 账户 → POP3/SMTP服务 → 开启
    2. Generate an 授权码 (authorization code)
    3. Set BCAFL_SMTP_PASS to the authorization code

  For 163 Mail:
    1. Open 163邮箱 → 设置 → POP3/SMTP/IMAP → 开启
    2. Set authorization code as BCAFL_SMTP_PASS

  For Gmail:
    1. Enable 2FA, then generate an App Password
    2. Set BCAFL_SMTP_PASS to the app password
"""

import os
import json
import smtplib
import traceback
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime
from typing import Optional, Dict, List, Any
from pathlib import Path


# Default SMTP configurations for common Chinese email providers
SMTP_PRESETS = {
    "qq": {"server": "smtp.qq.com", "port": 465, "ssl": True},
    "163": {"server": "smtp.163.com", "port": 465, "ssl": True},
    "gmail": {"server": "smtp.gmail.com", "port": 465, "ssl": True},
    "outlook": {"server": "smtp.office365.com", "port": 587, "ssl": False, "tls": True},
}


class EmailNotifier:
    """Send email notifications for experiment events."""

    def __init__(
        self,
        recipient: Optional[str] = None,
        smtp_server: Optional[str] = None,
        smtp_port: int = 465,
        smtp_user: Optional[str] = None,
        smtp_pass: Optional[str] = None,
        use_ssl: bool = True,
        use_tls: bool = False,
        config_path: Optional[str] = None,
    ):
        # Load from config file if exists
        if config_path:
            self._load_config(config_path)
            return

        # Load from env vars or arguments
        self.recipient = recipient or os.environ.get("BCAFL_NOTIFY_EMAIL", "")
        self.smtp_server = smtp_server or os.environ.get("BCAFL_SMTP_SERVER", "")
        self.smtp_port = smtp_port or int(os.environ.get("BCAFL_SMTP_PORT", "465"))
        self.smtp_user = smtp_user or os.environ.get("BCAFL_SMTP_USER", "")
        self.smtp_pass = smtp_pass or os.environ.get("BCAFL_SMTP_PASS", "")
        self.use_ssl = use_ssl
        self.use_tls = use_tls

        # Auto-detect SMTP preset from email domain
        if self.smtp_user and not self.smtp_server:
            domain = self.smtp_user.split("@")[-1].split(".")[0]
            if domain in SMTP_PRESETS:
                preset = SMTP_PRESETS[domain]
                self.smtp_server = preset["server"]
                self.smtp_port = preset["port"]
                self.use_ssl = preset.get("ssl", True)
                self.use_tls = preset.get("tls", False)

    def _load_config(self, path: str):
        """Load notification config from JSON file."""
        with open(path) as f:
            cfg = json.load(f)
        self.recipient = cfg.get("recipient", "")
        self.smtp_server = cfg.get("smtp_server", "")
        self.smtp_port = cfg.get("smtp_port", 465)
        self.smtp_user = cfg.get("smtp_user", "")
        self.smtp_pass = cfg.get("smtp_pass", "")
        self.use_ssl = cfg.get("use_ssl", True)
        self.use_tls = cfg.get("use_tls", False)

    @property
    def is_configured(self) -> bool:
        """Check if email notification is properly configured."""
        return bool(self.recipient and self.smtp_server and self.smtp_user and self.smtp_pass)

    def send(self, subject: str, body: str, html: bool = False) -> bool:
        """
        Send an email notification.

        Returns True if sent successfully, False otherwise.
        """
        if not self.is_configured:
            return False

        try:
            msg = MIMEMultipart("alternative")
            msg["From"] = self.smtp_user
            msg["To"] = self.recipient
            msg["Subject"] = subject

            content_type = "html" if html else "plain"
            msg.attach(MIMEText(body, content_type, "utf-8"))

            if self.use_ssl:
                server = smtplib.SMTP_SSL(self.smtp_server, self.smtp_port, timeout=30)
            else:
                server = smtplib.SMTP(self.smtp_server, self.smtp_port, timeout=30)
                if self.use_tls:
                    server.starttls()

            server.login(self.smtp_user, self.smtp_pass)
            server.send_message(msg)
            server.quit()
            return True

        except Exception as e:
            print(f"[NOTIFY] Email send failed: {e}")
            return False

    # ══════════════════════════════════════════
    # Pre-built notification templates
    # ══════════════════════════════════════════

    def notify_suite_complete(
        self,
        suite_name: str,
        total: int,
        completed: int,
        failed: int,
        elapsed_minutes: float,
        results_summary: Optional[str] = None,
    ):
        """Send notification when an experiment suite finishes."""
        status = "✅ SUCCESS" if failed == 0 else f"⚠️ {failed} FAILED"
        subject = f"[BCAFL] {status} — {suite_name} ({completed}/{total} done)"

        body = f"""
BCAFL 实验完成通知
{'='*50}

Suite:      {suite_name}
状态:       {status}
完成:       {completed}/{total}
失败:       {failed}
耗时:       {elapsed_minutes:.1f} 分钟

时间:       {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
        if results_summary:
            body += f"\n结果摘要:\n{results_summary}\n"

        if failed > 0:
            body += "\n⚠️ 有实验失败，请检查日志。\n"

        body += f"\n下一步:\n  python3 scripts/collect_results.py\n  python3 scripts/plot_figures.py\n"

        self.send(subject, body)

    def notify_experiment_failed(
        self,
        experiment_name: str,
        error_message: str,
        suite_name: str = "",
    ):
        """Send notification when a single experiment fails."""
        subject = f"[BCAFL] ❌ 实验失败 — {experiment_name}"
        body = f"""
BCAFL 实验失败通知
{'='*50}

实验:       {experiment_name}
Suite:      {suite_name}
时间:       {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

错误信息:
{'-'*50}
{error_message[-3000:]}
{'-'*50}
"""
        self.send(subject, body)

    def notify_progress(
        self,
        suite_name: str,
        current: int,
        total: int,
        last_result: Optional[Dict] = None,
    ):
        """Send periodic progress update."""
        pct = current / total * 100 if total > 0 else 0
        subject = f"[BCAFL] 进度 {current}/{total} ({pct:.0f}%) — {suite_name}"

        body = f"""
BCAFL 实验进度更新
{'='*50}

Suite:      {suite_name}
进度:       {current}/{total} ({pct:.0f}%)
时间:       {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
        if last_result:
            body += f"\n最近完成: {last_result.get('name', 'N/A')}\n"
            body += f"  状态: {last_result.get('status', 'N/A')}\n"
            body += f"  耗时: {last_result.get('elapsed_seconds', 0):.0f}s\n"

        self.send(subject, body)

    def send_test(self):
        """Send a test notification to verify configuration."""
        subject = "[BCAFL] 🔔 测试通知 — 配置成功"
        body = f"""
BCAFL 通知系统配置成功！
{'='*50}

此邮件确认你的BCAFL实验通知系统已正确配置。
实验完成或失败时，你会在这个邮箱收到通知。

时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
收件人: {self.recipient}
SMTP: {self.smtp_server}:{self.smtp_port}
"""
        success = self.send(subject, body)
        if success:
            print(f"[NOTIFY] ✅ 测试邮件已发送到 {self.recipient}")
        else:
            print(f"[NOTIFY] ❌ 测试邮件发送失败")
        return success


def create_notify_config(output_path: str = "notify_config.json"):
    """Interactive helper to create notification config file."""
    print("\n🔔 BCAFL 通知系统配置")
    print("=" * 50)

    print("\n选择邮箱类型:")
    print("  1. QQ邮箱")
    print("  2. 163邮箱")
    print("  3. Gmail")
    print("  4. 其他 (手动配置)")

    choice = input("\n选择 [1-4]: ").strip()

    presets = {"1": "qq", "2": "163", "3": "gmail"}
    preset = SMTP_PRESETS.get(presets.get(choice, ""), {})

    email = input("邮箱地址: ").strip()
    password = input("授权码/密码: ").strip()
    recipient = input(f"接收通知的邮箱 (默认同发件邮箱 {email}): ").strip() or email

    config = {
        "recipient": recipient,
        "smtp_server": preset.get("server", input("SMTP服务器: ").strip()),
        "smtp_port": preset.get("port", int(input("SMTP端口: ").strip())),
        "smtp_user": email,
        "smtp_pass": password,
        "use_ssl": preset.get("ssl", True),
        "use_tls": preset.get("tls", False),
    }

    with open(output_path, "w") as f:
        json.dump(config, f, indent=2)

    print(f"\n✅ 配置已保存到 {output_path}")
    print("⚠️  请确保此文件不会被提交到Git（已在.gitignore中）")

    # Test
    test = input("\n发送测试邮件? [y/N]: ").strip().lower()
    if test == "y":
        notifier = EmailNotifier(config_path=output_path)
        notifier.send_test()

    return config


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        # Test mode: send test email
        config_path = sys.argv[2] if len(sys.argv) > 2 else "notify_config.json"
        if os.path.exists(config_path):
            notifier = EmailNotifier(config_path=config_path)
            notifier.send_test()
        else:
            print(f"Config not found: {config_path}")
            print("Run: python3 -m src.utils.notify setup")
    elif len(sys.argv) > 1 and sys.argv[1] == "setup":
        create_notify_config()
    else:
        print("Usage:")
        print("  python3 src/utils/notify.py setup    # Interactive setup")
        print("  python3 src/utils/notify.py test     # Send test email")
