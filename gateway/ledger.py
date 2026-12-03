"""SQLite usage and internal cost ledger for the Inference Lab gateway."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3
from threading import Lock


SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp_utc TEXT NOT NULL,
    request_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    team TEXT NOT NULL,
    model TEXT NOT NULL,
    endpoint TEXT NOT NULL,
    stream INTEGER NOT NULL,
    thinking_enabled INTEGER NOT NULL,
    status_code INTEGER NOT NULL,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    ttft_ms REAL,
    e2e_ms REAL,
    meets_slo INTEGER NOT NULL DEFAULT 0,
    estimated_cost_usd REAL NOT NULL DEFAULT 0.0,
    error TEXT
);
CREATE INDEX IF NOT EXISTS idx_requests_user_ts ON requests(user_id, timestamp_utc);
CREATE INDEX IF NOT EXISTS idx_requests_ts ON requests(timestamp_utc);
"""


class UsageLedger:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.executescript(SCHEMA)
            self._conn.commit()

    def close(self):
        with self._lock:
            self._conn.close()

    def tokens_used_today(self, user_id: str, *, now: datetime | None = None) -> int:
        now = now or datetime.now(timezone.utc)
        day_start = now.replace(hour=0, minute=0, second=0, microsecond=0).isoformat()
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(SUM(input_tokens + output_tokens), 0) AS total "
                "FROM requests WHERE user_id = ? AND timestamp_utc >= ? AND status_code = 200",
                (user_id, day_start),
            ).fetchone()
        return int(row["total"])

    def record(
        self,
        *,
        request_id: str,
        user_id: str,
        team: str,
        model: str,
        endpoint: str,
        stream: bool,
        thinking_enabled: bool,
        status_code: int,
        input_tokens: int = 0,
        output_tokens: int = 0,
        ttft_ms: float | None = None,
        e2e_ms: float | None = None,
        meets_slo: bool = False,
        estimated_cost_usd: float = 0.0,
        error: str | None = None,
        timestamp_utc: str | None = None,
    ):
        ts = timestamp_utc or datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._conn.execute(
                """INSERT INTO requests (
                    timestamp_utc, request_id, user_id, team, model, endpoint,
                    stream, thinking_enabled, status_code, input_tokens, output_tokens,
                    ttft_ms, e2e_ms, meets_slo, estimated_cost_usd, error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    ts, request_id, user_id, team, model, endpoint,
                    int(stream), int(thinking_enabled), int(status_code),
                    int(input_tokens), int(output_tokens),
                    ttft_ms, e2e_ms, int(meets_slo), float(estimated_cost_usd), error,
                ),
            )
            self._conn.commit()

    def summary(self, *, hours: float = 24.0, user_id: str | None = None) -> dict:
        cutoff = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()
        params: list = [cutoff]
        where = "WHERE timestamp_utc >= ?"
        if user_id:
            where += " AND user_id = ?"
            params.append(user_id)
        with self._lock:
            totals = dict(self._conn.execute(
                f"""SELECT
                    COUNT(*) AS requests_total,
                    COALESCE(SUM(CASE WHEN status_code = 200 THEN 1 ELSE 0 END), 0) AS requests_ok,
                    COALESCE(SUM(meets_slo), 0) AS slo_qualifying,
                    COALESCE(SUM(input_tokens), 0) AS input_tokens,
                    COALESCE(SUM(output_tokens), 0) AS output_tokens,
                    COALESCE(SUM(estimated_cost_usd), 0.0) AS estimated_cost_usd,
                    AVG(CASE WHEN status_code = 200 THEN ttft_ms END) AS mean_ttft_ms,
                    AVG(CASE WHEN status_code = 200 THEN e2e_ms END) AS mean_e2e_ms
                FROM requests {where}""",
                params,
            ).fetchone())
            by_user = [
                dict(row)
                for row in self._conn.execute(
                    f"""SELECT
                        user_id, team,
                        COUNT(*) AS requests_total,
                        COALESCE(SUM(CASE WHEN status_code = 200 THEN 1 ELSE 0 END), 0) AS requests_ok,
                        COALESCE(SUM(meets_slo), 0) AS slo_qualifying,
                        COALESCE(SUM(input_tokens), 0) AS input_tokens,
                        COALESCE(SUM(output_tokens), 0) AS output_tokens,
                        COALESCE(SUM(estimated_cost_usd), 0.0) AS estimated_cost_usd
                    FROM requests {where}
                    GROUP BY user_id, team
                    ORDER BY output_tokens DESC""",
                    params,
                ).fetchall()
            ]
        return dict(window_hours=hours, totals=totals, by_user=by_user)
