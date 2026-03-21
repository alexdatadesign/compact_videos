#!/usr/bin/env python3
"""
onvif_logger.py – Robust ONVIF event logger for Hikvision (and compatible) cameras.

Features
--------
* Subscribes to the camera's PullPoint event service
* Logs motion-detection (and all other ONVIF) events to stdout and optionally
  to a per-camera rotating log file
* Automatic reconnection with exponential back-off on any network failure
* Automatic subscription renewal before the lease expires
* Multi-camera support: uses threads to monitor multiple cameras defined in .env
* Structured JSON log lines for easy downstream processing
"""

from __future__ import annotations

import argparse
import json
import logging
import logging.handlers
import os
import sys
import threading
import time
import paho.mqtt.client as mqtt
from paho.mqtt.enums import CallbackAPIVersion
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from onvif import ONVIFCamera, exceptions as onvif_exc
from onvif.definition import SERVICES
from zeep.exceptions import Fault as ZeepFault
import isodate

# ── Monkeypatch isodate to handle Hikvision's malformed timestamps (e.g. :60) ──
_original_isodate_parse = isodate.parse_datetime

def _lenient_isodate_parse(datetimestring: str) -> datetime:
    """
    Hikvision cameras sometimes send malformed ISO8601 timestamps (e.g. 12:60:00).
    isodate.parse_datetime raises ValueError in these cases. We catch it and
    attempt a simple fix by capping the values. If all else fails, we return
    the current UTC time to prevent zeep from crashing the entire session.
    """
    try:
        return _original_isodate_parse(datetimestring)
    except Exception:
        try:
            # Attempt to fix :60 (common Hikvision bug)
            fixed = datetimestring.replace(":60", ":59")
            return _original_isodate_parse(fixed)
        except Exception:
            # Final fallback: current UTC time
            return datetime.now(timezone.utc)

# Apply the patch immediately
isodate.parse_datetime = _lenient_isodate_parse


# Inject the missing subscription service definition into python-onvif-zeep
if "subscription" not in SERVICES:
    SERVICES["subscription"] = {
        "ns": "http://www.onvif.org/ver10/events/wsdl",
        "wsdl": "events.wsdl",
        "binding": "SubscriptionManagerBinding"
    }

# ── Load .env from the project root ──────────────────────────────────────────
load_dotenv()

# ─────────────────────────────────────────────────────────────────────────────
# Configuration helpers
# ─────────────────────────────────────────────────────────────────────────────

def _env_int(key: str, default: int) -> int:
    try:
        return int(os.environ.get(key, default))
    except ValueError:
        return default


RETRY_DELAY     = _env_int("RETRY_DELAY", 10)
RETRY_DELAY_MAX = _env_int("RETRY_DELAY_MAX", 120)
PULL_TIMEOUT    = _env_int("PULL_TIMEOUT", 10)
RENEW_THRESHOLD = _env_int("RENEW_THRESHOLD", 30)
LOG_DIR         = os.environ.get("LOG_DIR", "logs")
LOG_LEVEL       = os.environ.get("LOG_LEVEL", "INFO").upper()

# How long (seconds) to wait for silence before inferring motion has stopped.
# (Useful for cameras that only send "true" events and never send "false").
MOTION_TIMEOUT  = _env_int("MOTION_TIMEOUT", 10)

# Optional MQTT Configuration
MQTT_HOST       = os.environ.get("MQTT_HOST", "")
MQTT_PORT       = _env_int("MQTT_PORT", 1883)
MQTT_USER       = os.environ.get("MQTT_USER", "")
MQTT_PASSWORD   = os.environ.get("MQTT_PASSWORD", "")
MQTT_TOPIC      = os.environ.get("MQTT_TOPIC", "onvif/events")

_global_mqtt_client: Optional[mqtt.Client] = None

def init_mqtt() -> None:
    """Initialize a global MQTT client if configured."""
    global _global_mqtt_client
    if not MQTT_HOST:
        return

    client = mqtt.Client(CallbackAPIVersion.VERSION2)
    if MQTT_USER:
        client.username_pw_set(MQTT_USER, MQTT_PASSWORD)
    try:
        client.connect(MQTT_HOST, MQTT_PORT, 60)
        client.loop_start()
        _global_mqtt_client = client
        print(f"Connected to MQTT broker at {MQTT_HOST}:{MQTT_PORT}")
    except Exception as e:
        print(f"Failed to connect to MQTT broker: {e}", file=sys.stderr)


class HourlyFileHandler(logging.FileHandler):
    """
    A custom FileHandler that rotates files every hour and uses a
    Human-readable timestamp in the filename: Alias-YYYY-MM-DD_HH-00.jsonl
    """
    def __init__(self, alias: str, log_dir: str, encoding: Optional[str] = None):
        self.alias = alias
        self.log_dir = Path(log_dir)
        self.encoding = encoding
        self.current_suffix = self._get_suffix()
        
        self.log_dir.mkdir(parents=True, exist_ok=True)
        super().__init__(self._get_path(), encoding=encoding)

    def _get_suffix(self) -> str:
        # We use HH-00 to match the user's example Front-2026-03-20_09-00
        return datetime.now().strftime("%Y-%m-%d_%H-00")

    def _get_path(self) -> Path:
        return self.log_dir / f"{self.alias}-{self.current_suffix}.jsonl"

    def emit(self, record: logging.LogRecord) -> None:
        new_suffix = self._get_suffix()
        if new_suffix != self.current_suffix:
            self.current_suffix = new_suffix
            self.close()
            self.baseFilename = str(self._get_path().absolute())
            self.stream = self._open()
        super().emit(record)


# ─────────────────────────────────────────────────────────────────────────────
# Logging setup
# ─────────────────────────────────────────────────────────────────────────────

def build_logger(alias: str, log_dir: Optional[str] = None) -> logging.Logger:
    """
    Return a logger that writes structured JSON lines to stdout and,
    when *log_dir* is provided, to an hourly rotating file inside that directory.
    """
    logger = logging.getLogger(f"onvif.{alias}")
    logger.setLevel(getattr(logging, LOG_LEVEL, logging.INFO))
    # Don't pass records to the root logger – prevents the duplicate
    # "INFO:onvif.<alias>:{…}" lines that the default root handler emits.
    logger.propagate = False

    if logger.handlers:          # avoid duplicate handlers on re-call
        return logger

    fmt = logging.Formatter("%(message)s")   # we produce JSON ourselves

    # stdout
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    # hourly rotating file
    if log_dir:
        fh = HourlyFileHandler(alias, log_dir, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger


def log_event(logger: logging.Logger, level: str, alias: str,
              event_type: str, **extra) -> None:
    """Emit a single structured JSON line."""
    record = {
        "ts":    datetime.now(timezone.utc).isoformat(),
        "alias": alias,
        "level": level,
        "event": event_type,
        **extra,
    }
    msg = json.dumps(record, ensure_ascii=False)
    getattr(logger, level.lower(), logger.info)(msg)

    if _global_mqtt_client:
        topic = f"{MQTT_TOPIC}/{alias}/{event_type}"
        try:
            _global_mqtt_client.publish(topic, msg)
        except Exception:
            pass


# ─────────────────────────────────────────────────────────────────────────────
# ONVIF helpers
# ─────────────────────────────────────────────────────────────────────────────

def _iso_duration(seconds: int) -> str:
    """Convert seconds to an ISO 8601 duration string, e.g. PT120S."""
    return f"PT{seconds}S"


# Namespace key used by onvif-zeep for the events service XAddr.
# Source: definition.py – 3 path segments, NO trailing /EventPortType.
_EVENTS_XADDR_KEY = "http://www.onvif.org/ver10/events/wsdl"

# Paths to try when the auto-discovered XAddr fails
# (common on Hikvision DVRs / NVRs).
_EVENT_PATHS = [
    "/onvif/event_service",
    "/ONVIF/event_service",
    "/onvif/events",
    "/onvif/event",
]


def connect_camera(host: str, port: int, user: str, password: str) -> ONVIFCamera:
    """Create and return an authenticated ONVIFCamera instance."""
    # ONVIFCamera.__init__ calls update_xaddrs() internally.
    return ONVIFCamera(host, port, user, password)


def _try_subscribe(cam: ONVIFCamera, xaddr: str, lease_seconds: int = 120):
    """
    Inject *xaddr*, create the events service, and call
    CreatePullPointSubscription via a plain-dict request.
    Returns (pullpoint, sub_mgr, termination_time) on success; raises on any failure.
    """
    cam.xaddrs[_EVENTS_XADDR_KEY] = xaddr
    svc = cam.create_events_service()
    sub_resp = svc.CreatePullPointSubscription(
        {"InitialTerminationTime": _iso_duration(lease_seconds)}
    )
    
    # Extract the actual dynamic URL from the subscription response
    address = sub_resp.SubscriptionReference.Address._value_1
    
    # Explicitly map both the PullPoint and the SubscriptionManager endpoints
    # to this newly minted address so the library knows where to route calls.
    cam.xaddrs[f"{_EVENTS_XADDR_KEY}/PullPointSubscription"] = address
    cam.xaddrs[f"{_EVENTS_XADDR_KEY}/SubscriptionManager"] = address

    # Create the fully bound service wrappers
    pullpoint = cam.create_pullpoint_service()
    sub_mgr = cam.create_onvif_service("subscription", portType="SubscriptionManager")
    
    return pullpoint, sub_mgr, getattr(sub_resp, "TerminationTime", None)


def get_event_services(
    cam: ONVIFCamera,
    host: str,
    port: int,
    lease_seconds: int = 120,
    logger=None,
):
    """
    Return ``(pullpoint, sub_mgr, termination_time)`` for a working PullPoint subscription.

    Order of attempts:
    1. XAddr advertised by the camera in GetCapabilities.
    2. Well-known Hikvision / ONVIF fallback paths.
    """
    if logger:
        logger.debug(
            json.dumps({"msg": "discovered_xaddrs", "xaddrs": dict(cam.xaddrs)})
        )

    advertised = cam.xaddrs.get(_EVENTS_XADDR_KEY)

    # ── 1. Advertised XAddr ───────────────────────────────────────────────────
    if advertised:
        try:
            return _try_subscribe(cam, advertised, lease_seconds)
        except Exception as exc:
            if logger:
                logger.debug(json.dumps({
                    "msg": "advertised XAddr failed",
                    "xaddr": advertised, "reason": str(exc),
                }))

    # ── 2. Fallback paths ─────────────────────────────────────────────────────
    for path in _EVENT_PATHS:
        xaddr = f"http://{host}:{port}{path}"
        if xaddr == advertised:
            continue
        try:
            result = _try_subscribe(cam, xaddr, lease_seconds)
            if logger:
                logger.debug(json.dumps({
                    "msg": "event service found via fallback", "xaddr": xaddr,
                }))
            return result
        except Exception:
            continue

    raise RuntimeError(
        f"No working ONVIF event service found on {host}:{port}. "
        "Tried advertised XAddr + " + ", ".join(_EVENT_PATHS)
    )


def renew_subscription(sub_manager, timeout_seconds: int = 120) -> Optional[datetime]:
    """
    Renew an existing subscription and return the new termination time (UTC).
    Returns None if renewal fails.
    """
    try:
        resp = sub_manager.Renew({"TerminationTime": _iso_duration(timeout_seconds)})
        return resp.TerminationTime
    except Exception:
        return None


def pull_messages(pullpoint_service, timeout: int = 10, limit: int = 10):
    """
    Call PullMessages and return the list of notification messages.
    """
    resp = pullpoint_service.PullMessages(
        {"Timeout": _iso_duration(timeout), "MessageLimit": limit}
    )
    return resp.NotificationMessage or []


# ─────────────────────────────────────────────────────────────────────────────
# Event parser (Hikvision-focused, graceful fallback for other cameras)
# ─────────────────────────────────────────────────────────────────────────────

def parse_notification(msg) -> dict:
    """
    Extract meaningful fields from an ONVIF NotificationMessage using lxml natively.
    Returns a flat dict suitable for JSON logging.
    """
    out: dict = {}
    topic_text = None

    # Try to grab the raw lxml root immediately to bypass zeep mangling completely
    try:
        msg_el = getattr(msg, "Message", None)
        if msg_el and hasattr(msg_el, "_value_1"):
            element = msg_el._value_1
            if hasattr(element, "tag"):
                # We have an lxml element! Walk up the tree to the NotificationMessage root
                root = element
                while root.getparent() is not None:
                    root = root.getparent()
                
                # Natively extract the Topic text
                topic_node = root.find(".//{http://docs.oasis-open.org/wsn/b-2}Topic")
                if topic_node is not None and topic_node.text:
                    topic_text = topic_node.text.strip()

                # Natively extract the Message content
                ns = {"tt": "http://www.onvif.org/ver10/schema"}
                msg_node = root if "Message" in root.tag else root.find(".//tt:Message", ns)
                if msg_node is not None:
                    out["camera_ts"] = msg_node.get("UtcTime")
                    out["property_op"] = msg_node.get("PropertyOperation")

                    # Extract all SimpleItems (Source/Data)
                    for item in msg_node.findall(".//tt:SimpleItem", ns):
                        name = item.get("Name")
                        val = item.get("Value")
                        if name is not None:
                            parent_tag = item.getparent().tag
                            if "Source" in parent_tag:
                                out[f"src_{name}"] = val
                            elif "Data" in parent_tag:
                                out[f"data_{name}"] = val
                            else:
                                out[name] = val
    except Exception:
        pass

    # If lxml failed to find the topic, fallback to zeep's parsed properties
    if not topic_text:
        try:
            topic_el = getattr(msg, "Topic", None)
            if topic_el:
                if hasattr(topic_el, "_value_1") and topic_el._value_1 is not None:
                    topic_text = str(topic_el._value_1)
                elif hasattr(topic_el, "text") and topic_el.text:
                    topic_text = str(topic_el.text)
                else:
                    # Could be empty/None like Hikvision Initialized events
                    pass
        except Exception:
            pass

    out["topic"] = topic_text or "unknown"
    return out


def is_motion_event(parsed: dict) -> bool:
    """Return True if the event looks like a motion-detection notification."""
    # Check Topic
    topic = parsed.get("topic", "").lower()
    if any(k in topic for k in ["motion", "videoanalytics", "cellmotion"]):
        return True
    if any(k in topic for k in ["fielddetector", "linecrossing", "intrusion"]):
        return True
    if any(k in topic for k in ["human", "person", "car", "vehicle", "object", "face"]):
        return True

    # Check Data fields
    is_motion = str(parsed.get("data_IsMotion", "")).lower() == "true"
    # Hikvision often just reports Data: Name="State", Value="true" alongside a PropertyOperation="Changed"
    is_state_true = str(parsed.get("data_State", "")).lower() == "true"
    
    if is_motion or is_state_true:
        return True

    return False

def is_noisy_event(parsed: dict) -> bool:
    """Return True if the event is a high-frequency low-value stat update."""
    topic = parsed.get("topic", "").lower()
    token = str(parsed.get("src_Token", "")).lower()
    
    # ONVIF topics usually omit underscores (e.g. tns1:Monitoring/ProcessorUsage)
    # but the token might contain them (e.g. Processor_Usage).
    noisy_keywords = [
        "processor_usage", "processorusage",
        "memory_usage", "memoryusage",
        "network_usage", "networkusage",
        "harddisk_usage", "harddiskusage",
        "disk_usage", "diskusage",
        "temperature"
    ]
    
    # Check if any noisy keyword appears in either the topic or the token
    return any(k in topic or k in token for k in noisy_keywords)


# ─────────────────────────────────────────────────────────────────────────────
# Main camera-monitoring loop
# ─────────────────────────────────────────────────────────────────────────────

def monitor_camera(
    alias: str,
    host: str,
    port: int,
    user: str,
    password: str,
    log_dir: Optional[str] = None,
    skip_noisy: bool = True,
) -> None:
    """
    Endlessly monitor *alias* camera, logging every ONVIF event.
    Reconnects automatically after any error with exponential back-off.
    """
    logger = build_logger(alias, log_dir)
    SUBSCRIPTION_LEASE = 120     # seconds; renew before RENEW_THRESHOLD runs out
    retry_delay = RETRY_DELAY

    log_event(logger, "info", alias, "startup",
              host=host, port=port, user=user)

    while True:
        try:
            # ── Connect ──────────────────────────────────────────────────────
            log_event(logger, "info", alias, "connecting", host=host, port=port)
            cam = connect_camera(host, port, user, password)

            # ── Subscribe (get_event_services internalises the probe) ─────────
            pullpoint, sub_svc, termination_time = get_event_services(
                cam, host, port,
                lease_seconds=SUBSCRIPTION_LEASE,
                logger=logger,
            )

            log_event(logger, "info", alias, "subscribed",
                      termination_time=str(termination_time))

            retry_delay = RETRY_DELAY   # reset back-off on success

            # Track active motions to detect "stopped" events for cameras that only send "true"
            # key: (topic, rule_token) -> value: (last_parsed_dict, last_seen_datetime)
            active_motions: dict[tuple, tuple[dict, datetime]] = {}

            # ── Pull loop ────────────────────────────────────────────────────
            while True:
                now_utc = datetime.now(timezone.utc)
                # Renew subscription proactively
                if termination_time:
                    # make termination_time tz-aware if it isn't already
                    if termination_time.tzinfo is None:
                        termination_time = termination_time.replace(
                            tzinfo=timezone.utc)
                    remaining = (termination_time - now_utc).total_seconds()
                    if remaining < RENEW_THRESHOLD:
                        new_term = renew_subscription(sub_svc, SUBSCRIPTION_LEASE)
                        if new_term:
                            termination_time = new_term
                            log_event(logger, "debug", alias, "subscription_renewed",
                                      new_termination=str(new_term))
                        else:
                            log_event(logger, "warning", alias,
                                      "subscription_renewal_failed")

                # Pull events
                messages = pull_messages(pullpoint,
                                         timeout=PULL_TIMEOUT, limit=20)
                
                # Check messages and update trackers
                for msg in messages:
                    parsed = parse_notification(msg)
                    
                    if skip_noisy and is_noisy_event(parsed):
                        continue
                        
                    is_motion = is_motion_event(parsed)
                    
                    if is_motion:
                        key = (parsed.get("topic"), parsed.get("src_Rule") or parsed.get("src_Source"))
                        is_true_now = str(parsed.get("data_IsMotion") or parsed.get("data_State")).lower() == "true"
                        
                        if is_true_now:
                            active_motions[key] = (parsed, now_utc)
                        else:
                            active_motions.pop(key, None)

                    # Always log every event (that isn't skipped); mark motion explicitly
                    log_event(
                        logger,
                        "info",
                        alias,
                        "motion_detected" if is_motion else "event",
                        **parsed,
                    )

                # ── Motion Expiry (Inferred Stopped) ─────────────────────────
                to_expire = []
                for key, (last_parsed, last_seen) in active_motions.items():
                    if (now_utc - last_seen).total_seconds() > MOTION_TIMEOUT:
                        to_expire.append(key)
                
                for key in to_expire:
                    last_parsed, _ = active_motions.pop(key)
                    # Generate an artificial "off" event
                    stopped = last_parsed.copy()
                    if "data_IsMotion" in stopped: stopped["data_IsMotion"] = "false"
                    if "data_State" in stopped: stopped["data_State"] = "false"
                    stopped["inferred_stopped"] = True
                    # Use current TS for the log entry
                    log_event(logger, "info", alias, "motion_detected", **stopped)

        except KeyboardInterrupt:
            log_event(logger, "info", alias, "shutdown", reason="KeyboardInterrupt")
            break

        except (onvif_exc.ONVIFError, ZeepFault, ConnectionError,
                TimeoutError, OSError) as exc:
            log_event(logger, "warning", alias, "connection_error",
                      error=type(exc).__name__, detail=str(exc),
                      retry_in=retry_delay)

        except Exception as exc:                                  # catch-all
            log_event(logger, "error", alias, "unexpected_error",
                      error=type(exc).__name__, detail=str(exc),
                      retry_in=retry_delay)

        # ── Exponential back-off ─────────────────────────────────────────────
        # time.sleep() is outside the try/except above, so we catch
        # KeyboardInterrupt here separately to avoid a traceback on Ctrl-C.
        try:
            time.sleep(retry_delay)
        except KeyboardInterrupt:
            log_event(logger, "info", alias, "shutdown", reason="KeyboardInterrupt")
            break
        retry_delay = min(retry_delay * 2, RETRY_DELAY_MAX)


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry-point
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="ONVIF event logger – streams camera events to stdout / file. Can run multiple cameras via .env.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--host",     default=os.environ.get("CAMERA_HOST", ""),
                   help="Optional: Single camera IP/hostname (Overrides .env CAMERA_X parsing)")
    p.add_argument("--port",     type=int,
                   default=_env_int("CAMERA_PORT", 80),
                   help="ONVIF HTTP port (for single camera)")
    p.add_argument("--user",     default=os.environ.get("CAMERA_USERNAME", "admin"),
                   help="Camera username (for single camera)")
    p.add_argument("--password", default=os.environ.get("CAMERA_PASSWORD", ""),
                   help="Camera password (for single camera)")
    p.add_argument("--alias",    default=os.environ.get("CAMERA_ALIAS", "camera"),
                   help="Human-readable name used in log lines and filenames (for single camera)")
                   
    p.add_argument("--log-dir",  default=os.environ.get("LOG_DIR") or None,
                   help="Directory for log files (omit to log to stdout only)")
    
    # Toggle skip-noisy flag
    p.add_argument("--skip-noisy", action="store_true", default=True,
                   help="Skip logging high-frequency stat events like processor/memory usage (default: True)")
    p.add_argument("--no-skip-noisy", action="store_false", dest="skip_noisy",
                   help="Log all events, including noisy stat events")
    return p.parse_args()


def load_cameras_from_env() -> list[dict]:
    """Parse CAMERA_1, CAMERA_2, etc., from the environment."""
    cameras = []
    index = 1
    while True:
        val = os.environ.get(f"CAMERA_{index}")
        if val is None:
            break
        parts = [p.strip() for p in val.split("|")]
        if len(parts) >= 4:
            cameras.append({
                "host": parts[0],
                "port": int(parts[1]),
                "user": parts[2],
                "password": parts[3],
                "alias": parts[4] if len(parts) > 4 else f"camera_{index}",
            })
        index += 1
    return cameras


def main() -> None:
    args = parse_args()
    
    init_mqtt()

    cameras = []
    # If a specific host is passed via CLI args, run just that one.
    if args.host:
        cameras.append({
            "host": args.host,
            "port": args.port,
            "user": args.user,
            "password": args.password,
            "alias": args.alias,
        })
    else:
        # Otherwise, parse all CAMERA_X lines from .env
        cameras = load_cameras_from_env()

    if not cameras:
        sys.exit("ERROR: No cameras found. Pass --host or configure CAMERA_1 in .env")

    print(f"Starting {len(cameras)} camera thread(s)... Press Ctrl-C to exit.")
    
    threads = []
    for cam_conf in cameras:
        t = threading.Thread(
            target=monitor_camera,
            kwargs={
                "alias": cam_conf["alias"],
                "host": cam_conf["host"],
                "port": cam_conf["port"],
                "user": cam_conf["user"],
                "password": cam_conf["password"],
                "log_dir": args.log_dir,
                "skip_noisy": args.skip_noisy,
            },
            daemon=True
        )
        t.start()
        threads.append(t)

    # Keep main thread alive so daemon threads can run
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nShutting down logging threads...", file=sys.stderr)

if __name__ == "__main__":
    main()
