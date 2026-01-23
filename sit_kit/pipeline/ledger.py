from dataclasses import dataclass
from pathlib import Path
import sqlite3
import time

@dataclass
class Ledger:
    path: Path

    def __post_init__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.path) as con:
            con.execute("""
                CREATE TABLE IF NOT EXISTS tasks(
                    dataset    TEXT,
                    id         TEXT,
                    clip       TEXT,
                    stage      TEXT,
                    tool       TEXT,
                    version    TEXT,
                    input_hash TEXT,
                    status     TEXT,
                    artifact   TEXT,
                    created_at REAL,
                    updated_at REAL,
                    PRIMARY KEY(dataset,id,clip,stage,tool,version,input_hash)
                )
            """)

    # ---- helpers -------------------------------------------------------------

    @staticmethod
    def _normalize_keys(row: dict) -> dict:
        # accept id_ or id; store as 'id' for DB
        if "id_" in row and "id" not in row:
            row = {**row, "id": row["id_"]}
            row.pop("id_", None)
        return row

    @staticmethod
    def _require(row: dict, keys: list[str]) -> None:
        missing = [k for k in keys if k not in row]
        if missing:
            raise KeyError(f"Ledger missing required keys: {missing}. Got: {sorted(row.keys())}")

    # ---- API ----------------------------------------------------------------

    def upsert(self, **row):
        row = self._normalize_keys(row)
        self._require(row, ["dataset", "id", "clip", "stage", "tool", "version", "input_hash"])
        row.setdefault("created_at", time.time())
        row["updated_at"] = time.time()

        cols = ",".join(row.keys())
        qmarks = ",".join(["?"] * len(row))
        with sqlite3.connect(self.path) as con:
            con.execute(
                f"INSERT INTO tasks({cols}) VALUES({qmarks}) "
                f"ON CONFLICT(dataset,id,clip,stage,tool,version,input_hash) "
                f"DO UPDATE SET "
                f"status=excluded.status, artifact=excluded.artifact, updated_at=excluded.updated_at",
                tuple(row.values()),
            )

    def get(self, **row):
        row = self._normalize_keys(row)
        self._require(row, ["dataset", "id", "clip", "stage", "tool", "version", "input_hash"])
        with sqlite3.connect(self.path) as con:
            cur = con.execute(
                """SELECT status, artifact FROM tasks WHERE
                   dataset=? AND id=? AND clip=? AND stage=? AND tool=? AND version=? AND input_hash=?""",
                (row["dataset"], row["id"], row["clip"], row["stage"], row["tool"], row["version"], row["input_hash"]),
            )
            return cur.fetchone()  # -> (status, artifact) | None

    def query(self, sql: str, params: tuple = ()):
        """Return list of rows (tuples) from SELECT queries."""
        with sqlite3.connect(self.path) as con:
            cur = con.execute(sql, params)
            return cur.fetchall()
