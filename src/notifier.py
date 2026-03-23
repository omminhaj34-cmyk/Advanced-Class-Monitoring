"""
notifier.py — WhatsAppNotifier with catbox.moe image upload
"""

import os
import time
import csv
import threading
import queue
from datetime import datetime
from typing import Optional
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

try:
    from twilio.rest import Client as TwilioClient
    HAS_TWILIO = True
except ImportError:
    HAS_TWILIO = False
    print("[Notifier] WARNING: twilio not installed. Run: pip install twilio")

try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False


DEFAULT_COOLDOWNS = {
    "sleeping":      60,
    "attention":     30,
    "mobile":        45,
    "not_attentive": 30,
    "_default":      30,
}


class WhatsAppNotifier:

    MAX_RETRIES      = 3
    RETRY_BASE_DELAY = 2.0
    QUEUE_MAXSIZE    = 50

    def __init__(self, cooldowns: dict = None, log_path: str = None, debug: bool = False):
        self.debug = debug

        self.account_sid   = os.environ.get("TWILIO_ACCOUNT_SID",    "")
        self.auth_token    = os.environ.get("TWILIO_AUTH_TOKEN",     "")
        self.from_whatsapp = os.environ.get("TWILIO_FROM_WHATSAPP",  "whatsapp:+14155238886")
        self.to_whatsapp   = os.environ.get("TWILIO_TO_WHATSAPP",    "")

        if not self.account_sid or not self.auth_token:
            print("[Notifier] WARNING: Twilio credentials not set.")
        if not self.to_whatsapp:
            print("[Notifier] WARNING: TWILIO_TO_WHATSAPP not set.")

        self._client = None
        if HAS_TWILIO and self.account_sid and self.auth_token:
            try:
                self._client = TwilioClient(self.account_sid, self.auth_token)
            except Exception as e:
                print(f"[Notifier] Twilio init failed: {e}")

        self._cooldowns = {**DEFAULT_COOLDOWNS, **(cooldowns or {})}
        self._last_sent: dict = {}
        self._lock = threading.Lock()

        project_root = Path(__file__).resolve().parents[1]
        self._log_path = Path(log_path) if log_path else project_root / "logs" / "alerts.csv"
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        if not self._log_path.exists():
            with open(self._log_path, "w", newline="") as f:
                csv.writer(f).writerow(["timestamp", "alert_type", "message", "image", "status"])

        self._queue: queue.Queue = queue.Queue(maxsize=self.QUEUE_MAXSIZE)
        self._worker = threading.Thread(target=self._send_worker, daemon=True)
        self._worker.start()

        print("[Notifier] WhatsAppNotifier ready.")

    # ── Public API ────────────────────────────────────────────────────────────

    def send(self, message: str, image_path: Optional[str] = None, alert_type: str = "_default"):
        if not self._cooldown_ok(alert_type):
            if self.debug:
                print(f"[Notifier] Skipped '{alert_type}' — cooldown active")
            return

        with self._lock:
            self._last_sent[alert_type] = time.time()

        try:
            self._queue.put_nowait((message, image_path, alert_type))
        except queue.Full:
            try:
                self._queue.get_nowait()
                self._queue.put_nowait((message, image_path, alert_type))
            except queue.Empty:
                pass

    def flush(self, timeout: float = 10.0):
        self._queue.join()

    # ── Background worker ─────────────────────────────────────────────────────

    def _send_worker(self):
        while True:
            item = self._queue.get()
            try:
                message, image_path, alert_type = item
                self._send_with_retry(message, image_path, alert_type)
            except Exception as e:
                print(f"[Notifier] Worker error: {e}")
            finally:
                self._queue.task_done()

    def _send_with_retry(self, message: str, image_path: Optional[str], alert_type: str):
        status = "failed"
        last_error = None

        for attempt in range(1, self.MAX_RETRIES + 1):
            try:
                media_url = self._upload_to_catbox(image_path)
                self._twilio_send(message, media_url)
                status = "sent"
                print(f"[Notifier] Sent '{alert_type}' on attempt {attempt}")
                break
            except Exception as e:
                last_error = e
                delay = self.RETRY_BASE_DELAY * (2 ** (attempt - 1))
                print(f"[Notifier] Attempt {attempt} failed: {e}. Retrying in {delay:.1f}s")
                time.sleep(delay)

        if status == "failed":
            print(f"[Notifier] All attempts failed for '{alert_type}': {last_error}")

        self._log(alert_type, message, image_path or "", status)

    def _twilio_send(self, message: str, media_url: Optional[str]):
        if self._client is None:
            print(f"[Notifier] (DRY RUN) MSG: {message}  IMG: {media_url}")
            return

        kwargs = {
            "from_": self.from_whatsapp,
            "to":    self.to_whatsapp,
            "body":  f"[ALERT] Classroom Monitoring\n{message}\n{datetime.now().strftime('%H:%M:%S')}",
        }
        if media_url:
            kwargs["media_url"] = [media_url]

        msg = self._client.messages.create(**kwargs)
        print(f"[Notifier] Twilio SID: {msg.sid}  media={'yes' if media_url else 'no'}")

    # ── Catbox upload ─────────────────────────────────────────────────────────

    def _upload_to_catbox(self, image_path: Optional[str]) -> Optional[str]:
        if not image_path or not os.path.exists(image_path):
            return None

        if not HAS_REQUESTS:
            return None

        try:
            with open(image_path, "rb") as f:
                resp = requests.post(
                    "https://catbox.moe/user/api.php",
                    data={"reqtype": "fileupload"},
                    files={"fileToUpload": f},
                    timeout=20,
                )
            if resp.status_code == 200 and resp.text.startswith("https://"):
                url = resp.text.strip()
                print(f"[Notifier] Uploaded to catbox: {url}")
                return url
            else:
                print(f"[Notifier] catbox upload failed: {resp.status_code} {resp.text}")
        except Exception as e:
            print(f"[Notifier] catbox error: {e}")

        return None

    # ── Rate limiting ─────────────────────────────────────────────────────────

    def _cooldown_ok(self, alert_type: str) -> bool:
        with self._lock:
            cooldown = self._cooldowns.get(alert_type, self._cooldowns["_default"])
            last     = self._last_sent.get(alert_type, 0)
            return (time.time() - last) >= cooldown

    # ── CSV log ───────────────────────────────────────────────────────────────

    def _log(self, alert_type: str, message: str, image: str, status: str):
        try:
            with open(self._log_path, "a", newline="") as f:
                csv.writer(f).writerow([
                    datetime.now().isoformat(timespec="seconds"),
                    alert_type, message, image, status,
                ])
        except Exception as e:
            print(f"[Notifier] Log write failed: {e}")