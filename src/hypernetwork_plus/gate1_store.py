"""CPU-only deterministic schedule and transactional checkpoint ledger."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
import sqlite3


def canonical_json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def hash_object(obj):
    return hashlib.sha256(canonical_json(obj).encode()).hexdigest()


def schedule(problems, bank, seed):
    """Randomise problem order; rotate a random bank permutation within each
    family, so each intervention occupies each position nearly equally often.
    Every problem receives every intervention exactly once.
    """
    ids = [p["id"] for p in problems]
    actions = [a["id"] for a in bank]
    if len(ids) != len(set(ids)) or len(actions) != len(set(actions)) or not ids or not actions:
        raise ValueError("Empty or duplicate problem/intervention IDs")
    rng = random.Random(seed)
    ordered = list(problems)
    rng.shuffle(ordered)
    orders, offsets = {}, defaultdict(int)
    plan = []
    for p in ordered:
        family = p["family"]
        if family not in orders:
            order = actions.copy()
            rng.shuffle(order)
            orders[family] = order
        order = orders[family]
        j = offsets[family] % len(order)
        offsets[family] += 1
        plan.extend((p["id"], a) for a in order[j:]+order[:j])
    if len(set(plan)) != len(ids)*len(actions):
        raise RuntimeError("Invalid Cartesian schedule")
    return plan


class Ledger:
    def __init__(self, path, config, plan, resume=False):
        path = Path(path)
        if path.exists() != resume:
            raise FileExistsError("Use --resume only for an existing ledger; new run requires a new directory")
        self.db = sqlite3.connect(path)
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("PRAGMA journal_mode=DELETE")
        self.db.execute("PRAGMA foreign_keys=ON")
        config_text = canonical_json(config)
        if not resume:
            with self.db:
                self.db.execute("CREATE TABLE config (id INTEGER PRIMARY KEY CHECK(id=1), content TEXT NOT NULL, sha256 TEXT NOT NULL)")
                self.db.execute("CREATE TABLE plan (ordinal INTEGER PRIMARY KEY, problem TEXT NOT NULL, action TEXT NOT NULL, UNIQUE(problem, action))")
                self.db.execute("CREATE TABLE results (ordinal INTEGER PRIMARY KEY REFERENCES plan(ordinal), payload TEXT NOT NULL, seconds REAL NOT NULL CHECK(seconds>=0))")
                self.db.execute("CREATE TABLE sessions (id INTEGER PRIMARY KEY, started TEXT NOT NULL, metadata TEXT NOT NULL, active_seconds REAL NOT NULL CHECK(active_seconds>=0), end_status TEXT)")
                self.db.execute("INSERT INTO config VALUES (1,?,?)", (config_text, hash_object(config)))
                self.db.executemany("INSERT INTO plan VALUES (?,?,?)", ((i,p,a) for i,(p,a) in enumerate(plan)))
        else:
            existing = self.db.execute("SELECT content,sha256 FROM config WHERE id=1").fetchone()
            if existing != (config_text, hash_object(config)):
                raise RuntimeError("Resume configuration mismatch; do not mix experiments")
            stored = self.db.execute("SELECT problem,action FROM plan ORDER BY ordinal").fetchall()
            if stored != list(plan):
                raise RuntimeError("Resume schedule mismatch")
        self.plan = list(plan)
        self.completed = {i for (i,) in self.db.execute("SELECT ordinal FROM results")}
        # Validate persisted identity, even if the database was copied or edited.
        for ordinal, payload in self.db.execute("SELECT ordinal,payload FROM results"):
            row = json.loads(payload)
            if not 0 <= ordinal < len(self.plan) or (row["id"],row["intervention_id"]) != self.plan[ordinal] or row["ordinal"] != ordinal:
                raise RuntimeError("Corrupt ledger identity")
        if self.db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise RuntimeError("Ledger integrity failure")

    def add_session(self, started, metadata, active_seconds=0.0):
        with self.db:
            c = self.db.execute("INSERT INTO sessions(started,metadata,active_seconds) VALUES (?,?,?)", (started, canonical_json(metadata), active_seconds))
        return c.lastrowid

    def pending(self):
        return (i for i in range(len(self.plan)) if i not in self.completed)

    def record(self, ordinal, row, seconds, session=None, active_seconds=None):
        if ordinal in self.completed:
            raise ValueError("Duplicate result")
        if (row["id"], row["intervention_id"]) != self.plan[ordinal] or row["ordinal"] != ordinal:
            raise ValueError("Result does not match schedule")
        with self.db:
            self.db.execute("INSERT INTO results VALUES (?,?,?)", (ordinal, canonical_json(row), seconds))
            if session is not None:
                self.db.execute("UPDATE sessions SET active_seconds=? WHERE id=?", (active_seconds, session))
        self.completed.add(ordinal)

    def spent(self):
        return self.db.execute("SELECT COALESCE(SUM(seconds),0) FROM results").fetchone()[0]

    def active_spent(self):
        return self.db.execute("SELECT COALESCE(SUM(active_seconds),0) FROM sessions").fetchone()[0]

    def finish_session(self, session, active_seconds, status):
        with self.db:
            self.db.execute("UPDATE sessions SET active_seconds=?, end_status=? WHERE id=?", (active_seconds, status, session))

    def rows(self):
        return [json.loads(v) for (v,) in self.db.execute("SELECT payload FROM results ORDER BY ordinal")]

    def require_complete(self):
        if len(self.completed) != len(self.plan) or set(self.completed) != set(range(len(self.plan))):
            raise RuntimeError(f"Incomplete response matrix: {len(self.completed)}/{len(self.plan)}")

    def close(self):
        self.db.close()


def matrix(rows, problems, bank):
    """Build strict binary correctness matrix; reject missing or duplicate cells."""
    lookup = {}
    for row in rows:
        key = row["id"], row["intervention_id"]
        if key in lookup:
            raise ValueError("Duplicate matrix cell")
        lookup[key] = int(row["correct"])
    expected = {(p["id"], a["id"]) for p in problems for a in bank}
    if expected != set(lookup):
        raise ValueError("Incomplete or unexpected matrix cells")
    return [[lookup[p["id"], a["id"]] for a in bank] for p in problems]
