"""SQLite Experiment & Paper Trade Journal (leaderboard + audit history)."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class ExperimentJournal:
    """Zero-dependency SQLite journal storing backtests, options runs, and AI decisions."""

    def __init__(self, db_path: str | Path = "data_cache/trading_journal.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with closing(self._connect()) as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS experiments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    run_type TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    strategy_name TEXT NOT NULL,
                    start_date TEXT NOT NULL,
                    end_date TEXT NOT NULL,
                    total_return_pct REAL NOT NULL,
                    sharpe_ratio REAL NOT NULL,
                    max_drawdown_pct REAL NOT NULL,
                    total_trades INTEGER NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def log_experiment(
        self,
        run_type: str,
        symbol: str,
        strategy_name: str,
        start_date: str,
        end_date: str,
        total_return_pct: float,
        sharpe_ratio: float = 0.0,
        max_drawdown_pct: float = 0.0,
        total_trades: int = 0,
        payload: dict[str, Any] | None = None,
    ) -> int:
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with closing(self._connect()) as conn:
            cur = conn.execute(
                """
                INSERT INTO experiments (
                    created_at, run_type, symbol, strategy_name,
                    start_date, end_date, total_return_pct, sharpe_ratio,
                    max_drawdown_pct, total_trades, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    run_type,
                    symbol.upper(),
                    strategy_name,
                    start_date,
                    end_date,
                    round(float(total_return_pct), 2),
                    round(float(sharpe_ratio), 2),
                    round(float(max_drawdown_pct), 2),
                    int(total_trades),
                    json.dumps(payload or {}, default=str),
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def list_experiments(
        self, limit: int = 50, run_type: str | None = None
    ) -> list[dict[str, Any]]:
        safe_limit = max(1, min(int(limit), 500))
        query = "SELECT * FROM experiments"
        params: list[Any] = []
        if run_type:
            query += " WHERE run_type = ?"
            params.append(run_type)
        query += " ORDER BY id DESC LIMIT ?"
        params.append(safe_limit)

        with closing(self._connect()) as conn:
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]

    def get_leaderboard(
        self, sort_by: str = "sharpe_ratio", limit: int = 20
    ) -> list[dict[str, Any]]:
        allowed_sorts = {"sharpe_ratio", "total_return_pct", "created_at"}
        col = sort_by if sort_by in allowed_sorts else "sharpe_ratio"
        safe_limit = max(1, min(int(limit), 500))
        with closing(self._connect()) as conn:
            rows = conn.execute(
                f"""
                SELECT id, created_at, run_type, symbol, strategy_name,
                       start_date, end_date, total_return_pct, sharpe_ratio,
                       max_drawdown_pct, total_trades
                FROM experiments
                ORDER BY {col} DESC
                LIMIT ?
                """,
                (safe_limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def delete_experiment(self, experiment_id: int) -> bool:
        with closing(self._connect()) as conn:
            cur = conn.execute("DELETE FROM experiments WHERE id = ?", (int(experiment_id),))
            conn.commit()
            return cur.rowcount > 0
