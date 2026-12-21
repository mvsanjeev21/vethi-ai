"""Official Google Workspace API integration (Gmail & Google Calendar) for Vedhi AI."""

from __future__ import annotations

import base64
import re
from datetime import datetime, timedelta
from email.message import EmailMessage
from pathlib import Path
from typing import Any

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

import config

logger = config.setup_logging()

DEFAULT_SCOPES = [
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/gmail.compose",
    "https://www.googleapis.com/auth/calendar.events",
]

_WEEKDAYS = {
    "monday": 0,
    "mon": 0,
    "tuesday": 1,
    "tue": 1,
    "wednesday": 2,
    "wed": 2,
    "thursday": 3,
    "thu": 3,
    "friday": 4,
    "fri": 4,
    "saturday": 5,
    "sat": 5,
    "sunday": 6,
    "sun": 6,
}

_MONTHS = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}


def _get_paths_and_scopes() -> tuple[Path, Path, list[str]]:
    creds_path = Path(getattr(config, "GOOGLE_CREDENTIALS_PATH", config.BASE_DIR / "credentials.json"))
    token_path = Path(getattr(config, "GOOGLE_TOKEN_PATH", config.BASE_DIR / "token.json"))
    scopes = list(getattr(config, "GOOGLE_SCOPES", DEFAULT_SCOPES))
    return creds_path, token_path, scopes


def is_google_configured() -> bool:
    creds_path, _, _ = _get_paths_and_scopes()
    return creds_path.exists()


def get_credentials(interactive: bool = True) -> Credentials | None:
    """Load, refresh, or interactively obtain Google OAuth Desktop App credentials."""
    creds_path, token_path, scopes = _get_paths_and_scopes()
    creds: Credentials | None = None

    if token_path.exists():
        try:
            creds = Credentials.from_authorized_user_file(str(token_path), scopes)
        except Exception as exc:
            logger.warning("Failed to read token.json: %s", exc)
            creds = None

    if creds and creds.valid:
        return creds

    if creds and creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())
            token_path.write_text(creds.to_json(), encoding="utf-8")
            return creds
        except Exception as exc:
            logger.warning("Google token refresh failed: %s", exc)
            creds = None

    if not interactive or not creds_path.exists():
        return None

    try:
        flow = InstalledAppFlow.from_client_secrets_file(str(creds_path), scopes)
        creds = flow.run_local_server(port=0)
        token_path.write_text(creds.to_json(), encoding="utf-8")
        return creds
    except Exception as exc:
        logger.error("Google OAuth login failed: %s", exc)
        return None


def _extract_time(text: str) -> tuple[int, int] | None:
    match_12 = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b", text)
    if match_12:
        hour = int(match_12.group(1))
        minute = int(match_12.group(2) or 0)
        meridiem = match_12.group(3)
        if not (1 <= hour <= 12 and 0 <= minute <= 59):
            return None
        if meridiem == "pm" and hour != 12:
            hour += 12
        elif meridiem == "am" and hour == 12:
            hour = 0
        return hour, minute

    match_24 = re.search(r"\b([01]?\d|2[0-3]):([0-5]\d)\b", text)
    if match_24:
        return int(match_24.group(1)), int(match_24.group(2))

    return None


def parse_event_datetime(
    datetime_text: str,
    duration_minutes: int = 60,
    now: datetime | None = None,
) -> tuple[datetime, datetime, bool] | None:
    """Parse common spoken or formatted dates into (start_dt, end_dt, is_all_day)."""
    raw = (datetime_text or "").strip()
    if not raw:
        return None

    base = (now or datetime.now()).astimezone()
    local_tz = base.tzinfo
    lower = raw.lower()
    time_part = _extract_time(lower)
    is_all_day = time_part is None
    hour, minute = time_part if time_part is not None else (9, 0)

    target_date: tuple[int, int, int] | None = None

    # YYYY-MM-DD
    iso_match = re.search(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", lower)
    if iso_match:
        target_date = (int(iso_match.group(1)), int(iso_match.group(2)), int(iso_match.group(3)))

    # DD/MM/YYYY or DD-MM-YYYY
    if target_date is None:
        dmy_match = re.search(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{4})\b", lower)
        if dmy_match:
            target_date = (int(dmy_match.group(3)), int(dmy_match.group(2)), int(dmy_match.group(1)))

    # "25 Dec 2026" or "25 December"
    if target_date is None:
        dm_match = re.search(
            r"\b(\d{1,2})\s+(jan|january|feb|february|mar|march|apr|april|may|jun|june|"
            r"jul|july|aug|august|sep|sept|september|oct|october|nov|november|dec|december)"
            r"(?:\s+(\d{4}))?\b",
            lower,
        )
        if dm_match:
            day = int(dm_match.group(1))
            month = _MONTHS[dm_match.group(2)]
            year = int(dm_match.group(3)) if dm_match.group(3) else base.year
            candidate = datetime(year, month, day, tzinfo=local_tz)
            if not dm_match.group(3) and candidate.date() < base.date():
                year += 1
            target_date = (year, month, day)

    # "Dec 25 2026" or "December 25"
    if target_date is None:
        md_match = re.search(
            r"\b(jan|january|feb|february|mar|march|apr|april|may|jun|june|"
            r"jul|july|aug|august|sep|sept|september|oct|october|nov|november|dec|december)"
            r"\s+(\d{1,2})(?:st|nd|rd|th)?(?:,?\s+(\d{4}))?\b",
            lower,
        )
        if md_match:
            month = _MONTHS[md_match.group(1)]
            day = int(md_match.group(2))
            year = int(md_match.group(3)) if md_match.group(3) else base.year
            candidate = datetime(year, month, day, tzinfo=local_tz)
            if not md_match.group(3) and candidate.date() < base.date():
                year += 1
            target_date = (year, month, day)

    # Relative keywords: today, tomorrow, day after tomorrow, weekday names
    if target_date is None:
        if "day after tomorrow" in lower:
            d = base.date() + timedelta(days=2)
            target_date = (d.year, d.month, d.day)
        elif "tomorrow" in lower:
            d = base.date() + timedelta(days=1)
            target_date = (d.year, d.month, d.day)
        elif "today" in lower or "tonight" in lower:
            d = base.date()
            target_date = (d.year, d.month, d.day)
        else:
            for name, weekday_idx in _WEEKDAYS.items():
                if re.search(rf"\b{name}\b", lower):
                    days_ahead = (weekday_idx - base.weekday()) % 7
                    if days_ahead == 0 or ("next " + name in lower and days_ahead < 7):
                        days_ahead += 7
                    d = base.date() + timedelta(days=days_ahead)
                    target_date = (d.year, d.month, d.day)
                    break

    # Time only (e.g. "5 pm") -> today if future, else tomorrow
    if target_date is None and time_part is not None:
        candidate = base.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if candidate <= base:
            candidate += timedelta(days=1)
        return candidate, candidate + timedelta(minutes=duration_minutes), False

    if target_date is None:
        return None

    try:
        year, month, day = target_date
        if is_all_day:
            start_dt = datetime(year, month, day, 0, 0, tzinfo=local_tz)
            end_dt = start_dt + timedelta(days=1)
            return start_dt, end_dt, True

        start_dt = datetime(year, month, day, hour, minute, tzinfo=local_tz)
        end_dt = start_dt + timedelta(minutes=duration_minutes)
        return start_dt, end_dt, False
    except ValueError:
        return None


def add_calendar_event(
    title: str,
    datetime_text: str,
    description: str = "",
    duration_minutes: int = 60,
) -> str:
    """Create a Google Calendar event from natural text."""
    clean_title = (title or "").strip() or "Vedhi AI Reminder"
    parsed = parse_event_datetime(datetime_text, duration_minutes=duration_minutes)
    if parsed is None:
        return f"I couldn't understand the date or time '{datetime_text}'. Please repeat with a clear date and time."

    if not is_google_configured():
        return (
            "Google Calendar isn't connected yet. Place your OAuth credentials.json inside the vethi folder "
            "and try again."
        )

    creds = get_credentials(interactive=True)
    if creds is None:
        return "Google login did not complete. Please check credentials.json and try again."

    start_dt, end_dt, is_all_day = parsed
    if is_all_day:
        event_body: dict[str, Any] = {
            "summary": clean_title,
            "description": description.strip(),
            "start": {"date": start_dt.strftime("%Y-%m-%d")},
            "end": {"date": end_dt.strftime("%Y-%m-%d")},
        }
        when_label = start_dt.strftime("%A, %B %d, %Y")
    else:
        event_body = {
            "summary": clean_title,
            "description": description.strip(),
            "start": {"dateTime": start_dt.isoformat()},
            "end": {"dateTime": end_dt.isoformat()},
        }
        when_label = start_dt.strftime("%A, %B %d, %Y at %I:%M %p").replace(" 0", " ")

    try:
        service = build("calendar", "v3", credentials=creds, cache_discovery=False)
        created = service.events().insert(calendarId="primary", body=event_body).execute()
        logger.info("Created calendar event: %s", created.get("id", ""))
        return f"Saved '{clean_title}' to Google Calendar for {when_label}."
    except Exception as exc:
        logger.error("Calendar insert failed: %s", exc)
        return "Sorry, I could not save that event to Google Calendar."


def check_gmail(max_results: int = 5, query: str = "is:unread in:inbox") -> str:
    """Summarize recent unread Gmail messages cleanly for spoken output."""
    if not is_google_configured():
        return (
            "Gmail API isn't connected yet. Place your OAuth credentials.json inside the vethi folder "
            "to read emails."
        )

    creds = get_credentials(interactive=True)
    if creds is None:
        return "Google login did not complete. Please check credentials.json and try again."

    try:
        service = build("gmail", "v1", credentials=creds, cache_discovery=False)
        listing = service.users().messages().list(
            userId="me",
            q=query,
            maxResults=max(1, min(int(max_results), 10)),
        ).execute()
        messages = listing.get("messages", [])
        if not messages:
            return "You have no unread emails in your inbox."

        summaries: list[str] = []
        for item in messages:
            msg = service.users().messages().get(
                userId="me",
                id=item["id"],
                format="metadata",
                metadataHeaders=["From", "Subject"],
            ).execute()
            headers = {h["name"].lower(): h["value"] for h in msg.get("payload", {}).get("headers", [])}
            sender = headers.get("from", "Unknown sender").split("<")[0].strip().strip('"')
            subject = headers.get("subject", "(No subject)").strip()
            summaries.append(f"{sender}: {subject}")

        return f"You have {len(summaries)} unread email(s). " + "; ".join(summaries)
    except Exception as exc:
        logger.error("Gmail check failed: %s", exc)
        return "Sorry, I could not check your Gmail right now."


def create_gmail_draft(to_email: str, subject: str, body: str) -> str:
    """Create a Gmail draft safely without sending it."""
    if not is_google_configured():
        return "Gmail API isn't connected yet. Add credentials.json inside vethi first."

    creds = get_credentials(interactive=True)
    if creds is None:
        return "Google login did not complete."

    try:
        msg = EmailMessage()
        msg["To"] = to_email.strip()
        msg["Subject"] = subject.strip()
        msg.set_content(body.strip())
        encoded = base64.urlsafe_b64encode(msg.as_bytes()).decode("utf-8")

        service = build("gmail", "v1", credentials=creds, cache_discovery=False)
        service.users().drafts().create(
            userId="me",
            body={"message": {"raw": encoded}},
        ).execute()
        return f"Gmail draft created for {to_email.strip()}."
    except Exception as exc:
        logger.error("Gmail draft failed: %s", exc)
        return "Sorry, I could not create that Gmail draft."
