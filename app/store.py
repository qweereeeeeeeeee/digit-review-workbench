"""One SQLite connection per operation; JSON snapshots keep reports reproducible."""
import json
import sqlite3
from pathlib import Path

class Store:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.db = self.root / 'records.db'
        with self.connect() as db:
            db.execute('CREATE TABLE IF NOT EXISTS records (id TEXT PRIMARY KEY, payload TEXT NOT NULL)')

    def connect(self):
        return sqlite3.connect(self.db, timeout=10)

    def save(self, record):
        with self.connect() as db:
            db.execute('INSERT INTO records VALUES (?, ?)', (record['id'], json.dumps(record, ensure_ascii=False)))

    def update(self, record):
        with self.connect() as db:
            db.execute("UPDATE records SET payload=? WHERE id=?", (json.dumps(record, ensure_ascii=False), record["id"]))

    def get(self, key):
        with self.connect() as db:
            row = db.execute('SELECT payload FROM records WHERE id=?', (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def recent(self):
        with self.connect() as db:
            rows = db.execute('SELECT payload FROM records ORDER BY rowid DESC LIMIT 50').fetchall()
        return [json.loads(r[0]) for r in rows]


def compare(before, after):
    a, b = before['counts'], after['counts']
    return {key: b.get(key, 0) - a.get(key, 0) for key in sorted(a.keys() | b.keys())}
