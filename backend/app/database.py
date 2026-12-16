"""SQLite persistence and Haversine duplicate-report filtering."""

from __future__ import annotations

import json
import math
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def haversine_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in meters between two GPS coordinates."""
    r = 6_371_000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lam = math.radians(lon2 - lon1)
    a = math.sin(d_phi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lam / 2.0) ** 2
    return 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


class ReportRepository:
    """Thread-safe SQLite store for GPS-tagged pothole and crack reports."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS reports (
                    id TEXT PRIMARY KEY,
                    defect_type TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    mask_area_pct REAL NOT NULL,
                    latitude REAL NOT NULL,
                    longitude REAL NOT NULL,
                    image_url TEXT NOT NULL,
                    detections_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "defect_type": row["defect_type"],
            "severity": row["severity"],
            "confidence": row["confidence"],
            "mask_area_pct": row["mask_area_pct"],
            "latitude": row["latitude"],
            "longitude": row["longitude"],
            "image_url": row["image_url"],
            "detections": json.loads(row["detections_json"]),
            "created_at": row["created_at"],
        }

    def list_reports(self, limit: int = 500) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM reports ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def count_reports(self) -> int:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM reports").fetchone()
        return int(row["cnt"]) if row else 0

    def find_recent_duplicate(
        self,
        latitude: float,
        longitude: float,
        defect_type: str,
        max_distance_m: float,
        cooldown_sec: float,
        now: datetime | None = None,
    ) -> dict[str, Any] | None:
        """Return matching recent report if within spatial + temporal dedup thresholds."""
        ref_time = now or datetime.now(timezone.utc)
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM reports WHERE defect_type = ? ORDER BY created_at DESC LIMIT 50",
                (defect_type,),
            ).fetchall()

        for row in rows:
            try:
                prev_time = datetime.fromisoformat(row["created_at"])
                if prev_time.tzinfo is None:
                    prev_time = prev_time.replace(tzinfo=timezone.utc)
            except ValueError:
                continue

            age_sec = abs((ref_time - prev_time).total_seconds())
            dist_m = haversine_meters(latitude, longitude, row["latitude"], row["longitude"])
            if age_sec <= cooldown_sec and dist_m <= max_distance_m:
                return {
                    "id": row["id"],
                    "distance_m": round(dist_m, 2),
                    "age_sec": round(age_sec, 2),
                }
        return None

    def create_report(
        self,
        defect_type: str,
        severity: str,
        confidence: float,
        mask_area_pct: float,
        latitude: float,
        longitude: float,
        image_url: str,
        detections: list[dict[str, Any]],
        created_at: str | None = None,
    ) -> dict[str, Any]:
        report_id = uuid.uuid4().hex[:12]
        ts = created_at or datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO reports (
                    id, defect_type, severity, confidence, mask_area_pct,
                    latitude, longitude, image_url, detections_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    report_id,
                    defect_type,
                    severity,
                    round(confidence, 4),
                    round(mask_area_pct, 3),
                    latitude,
                    longitude,
                    image_url,
                    json.dumps(detections),
                    ts,
                ),
            )
            conn.commit()
        return {
            "id": report_id,
            "defect_type": defect_type,
            "severity": severity,
            "confidence": round(confidence, 4),
            "mask_area_pct": round(mask_area_pct, 3),
            "latitude": latitude,
            "longitude": longitude,
            "image_url": image_url,
            "detections": detections,
            "created_at": ts,
        }

    def delete_report(self, report_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM reports WHERE id = ?", (report_id,))
            conn.commit()
            return cur.rowcount > 0

    def clear_reports(self) -> int:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM reports")
            conn.commit()
            return cur.rowcount

