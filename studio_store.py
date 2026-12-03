"""Persistent Cutliner catalog. Media and execution evidence stay on disk."""

from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3
import time


SCHEMA_VERSION = 6
SCHEMA = (
    "CREATE TABLE IF NOT EXISTS studio_schema (version INTEGER PRIMARY KEY)",
    """CREATE TABLE IF NOT EXISTS studio_media (
          id TEXT PRIMARY KEY, path TEXT NOT NULL, role TEXT NOT NULL CHECK (role IN ('source','artifact')),
          favorite INTEGER NOT NULL CHECK(favorite IN (0,1)),
          updated_at DOUBLE PRECISION NOT NULL, payload TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS studio_runs (
          id TEXT PRIMARY KEY, media_id TEXT NOT NULL, path TEXT NOT NULL,
          updated_at DOUBLE PRECISION NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS studio_jobs (
          id TEXT PRIMARY KEY, status TEXT NOT NULL, started DOUBLE PRECISION NOT NULL, payload TEXT NOT NULL)""",
    "CREATE INDEX IF NOT EXISTS studio_media_order ON studio_media(role, favorite, updated_at)",
    "CREATE INDEX IF NOT EXISTS studio_runs_media ON studio_runs(media_id, updated_at)",
    "CREATE INDEX IF NOT EXISTS studio_jobs_order ON studio_jobs(started)",
    """CREATE TABLE IF NOT EXISTS studio_agent_events (
          job_id TEXT NOT NULL REFERENCES studio_jobs(id), seq BIGINT NOT NULL CHECK (seq > 0),
          payload TEXT NOT NULL, PRIMARY KEY (job_id, seq))""",
    """CREATE TABLE IF NOT EXISTS studio_edit_projects (
          id TEXT PRIMARY KEY, media_id TEXT NOT NULL UNIQUE, revision BIGINT NOT NULL,
          event_seq BIGINT NOT NULL, payload TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS studio_edit_revisions (
          project_id TEXT NOT NULL REFERENCES studio_edit_projects(id), revision BIGINT NOT NULL,
          payload TEXT NOT NULL, PRIMARY KEY (project_id, revision))""",
    """CREATE TABLE IF NOT EXISTS studio_edit_events (
          project_id TEXT NOT NULL REFERENCES studio_edit_projects(id), seq BIGINT NOT NULL,
          payload TEXT NOT NULL, PRIMARY KEY (project_id, seq))""",
    """CREATE TABLE IF NOT EXISTS studio_edit_evidence (
          project_id TEXT NOT NULL REFERENCES studio_edit_projects(id), fingerprint TEXT NOT NULL,
          payload TEXT NOT NULL, PRIMARY KEY (project_id, fingerprint))""",
    """CREATE TABLE IF NOT EXISTS studio_edit_requests (
          project_id TEXT NOT NULL REFERENCES studio_edit_projects(id), request_id TEXT NOT NULL,
          fingerprint TEXT NOT NULL, PRIMARY KEY (project_id, request_id))""",
)

PROJECT_TABLE_V4 = """CREATE TABLE studio_edit_projects (
    id TEXT PRIMARY KEY, media_id TEXT NOT NULL, revision BIGINT NOT NULL,
    event_seq BIGINT NOT NULL, payload TEXT NOT NULL,
    is_default INTEGER NOT NULL DEFAULT 1 CHECK(is_default IN (0,1)), create_key TEXT)"""

SESSION_SCHEMA = (
    """CREATE UNIQUE INDEX IF NOT EXISTS studio_default_project ON studio_edit_projects(media_id)
       WHERE is_default=1""",
    """CREATE UNIQUE INDEX IF NOT EXISTS studio_project_creation ON studio_edit_projects(media_id,create_key)""",
    """CREATE INDEX IF NOT EXISTS studio_project_media ON studio_edit_projects(media_id,id)""",
    """CREATE TABLE IF NOT EXISTS studio_chat_turns (
       project_id TEXT NOT NULL REFERENCES studio_edit_projects(id), seq BIGINT NOT NULL,
       request_id TEXT NOT NULL, payload TEXT NOT NULL,
       PRIMARY KEY(project_id,seq), UNIQUE(project_id,request_id))""",
    """CREATE TABLE IF NOT EXISTS studio_project_memory (
       project_id TEXT NOT NULL REFERENCES studio_edit_projects(id), id TEXT NOT NULL,
       memory_key TEXT NOT NULL, state TEXT NOT NULL,
       updated_at DOUBLE PRECISION NOT NULL, payload TEXT NOT NULL,
       PRIMARY KEY(project_id,id))""",
    """CREATE INDEX IF NOT EXISTS studio_project_memory_lookup
       ON studio_project_memory(project_id,state,updated_at)""",
)

TASK_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS studio_agent_tasks (
       project_id TEXT NOT NULL REFERENCES studio_edit_projects(id), id TEXT NOT NULL,
       revision BIGINT NOT NULL, payload TEXT NOT NULL,
       PRIMARY KEY(project_id,id))""",
)

ARCHIVE_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS studio_clip_archives (
       project_id TEXT NOT NULL REFERENCES studio_edit_projects(id), id TEXT NOT NULL,
       payload TEXT NOT NULL, PRIMARY KEY(project_id,id))""",
    """CREATE TABLE IF NOT EXISTS studio_clip_changes (
       project_id TEXT NOT NULL, event_seq BIGINT NOT NULL, archive_id TEXT NOT NULL,
       payload TEXT NOT NULL, PRIMARY KEY(project_id,event_seq,archive_id),
       FOREIGN KEY(project_id,archive_id) REFERENCES studio_clip_archives(project_id,id))""",
    """CREATE TABLE IF NOT EXISTS studio_project_wiki (
       project_id TEXT NOT NULL REFERENCES studio_edit_projects(id), page_id TEXT NOT NULL,
       turn_seq BIGINT NOT NULL, payload TEXT NOT NULL, PRIMARY KEY(project_id,page_id))""",
)


def migrate_project_identity(connection, backend):
    if backend == "postgresql":
        connection.execute("ALTER TABLE studio_edit_projects DROP CONSTRAINT studio_edit_projects_media_id_key")
        connection.execute("ALTER TABLE studio_edit_projects ADD COLUMN is_default INTEGER NOT NULL DEFAULT 1 CHECK(is_default IN (0,1))")
        connection.execute("ALTER TABLE studio_edit_projects ADD COLUMN create_key TEXT")
        return
    # Do not rename the original table: SQLite would redirect its child FKs.
    connection.execute(PROJECT_TABLE_V4.replace("studio_edit_projects", "studio_edit_projects_v4", 1))
    connection.execute("""INSERT INTO studio_edit_projects_v4 (id,media_id,revision,event_seq,payload)
                          SELECT id,media_id,revision,event_seq,payload FROM studio_edit_projects""")
    connection.execute("DROP TABLE studio_edit_projects")
    connection.execute("ALTER TABLE studio_edit_projects_v4 RENAME TO studio_edit_projects")
    for table in ("studio_edit_revisions", "studio_edit_events", "studio_edit_requests", "studio_edit_evidence"):
        if connection.execute(f"PRAGMA foreign_key_check({table})").fetchone():
            raise ValueError("剪辑项目迁移后引用校验失败")


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


class StudioStore:
    def __init__(self, sqlite_path: Path, database_url: str = ""):
        self.path = Path(sqlite_path)
        self._dsn = database_url.strip()
        self.backend = "postgresql" if self._dsn else "sqlite"

    @contextmanager
    def connection(self):
        if self.backend == "postgresql":
            import psycopg
            connection = psycopg.connect(self._dsn, connect_timeout=5, application_name="cutliner")
        else:
            connection = sqlite3.connect(self.path, timeout=10)
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def execute(self, connection, sql, parameters=()):
        return connection.execute(sql.replace("?", "%s") if self.backend == "postgresql" else sql, parameters)

    def initialize(self):
        if self.backend == "sqlite":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as connection:
            if self.backend == "sqlite":
                connection.execute("PRAGMA journal_mode = WAL")
                connection.execute("BEGIN IMMEDIATE")
            else:
                # Prevent concurrent first launches from racing on schema creation.
                connection.execute("SELECT pg_advisory_xact_lock(308118661)")
            connection.execute(SCHEMA[0])
            version = connection.execute("SELECT MAX(version) FROM studio_schema").fetchone()[0]
            if version is not None and version > SCHEMA_VERSION:
                raise ValueError("Database schema is newer than this Cutliner version")
            if version != SCHEMA_VERSION:
                if version is None or version < 4:
                    for statement in SCHEMA[1:]:
                        connection.execute(statement)
                    migrate_project_identity(connection, self.backend)
                    for statement in SESSION_SCHEMA:
                        connection.execute(statement)
                for statement in (*TASK_SCHEMA, *ARCHIVE_SCHEMA):
                    connection.execute(statement)
                if version is not None:
                    from studio_clip_archive import seed_legacy_archives
                    seed_legacy_archives(self, connection)
                self.execute(connection, "INSERT INTO studio_schema (version) VALUES (?) ON CONFLICT DO NOTHING",
                             (SCHEMA_VERSION,))

    def write_media(self, connection, record):
        self.execute(connection, """INSERT INTO studio_media (id,path,role,favorite,updated_at,payload)
                VALUES (?,?,?,?,?,?) ON CONFLICT (id) DO UPDATE SET path=excluded.path, role=excluded.role,
                favorite=excluded.favorite, updated_at=excluded.updated_at,payload=excluded.payload""",
            (record["id"], record["path"], record["role"], int(record["favorite"]), record["updated_at"], encode(record)))

    def save_media(self, record):
        with self.connection() as connection:
            self.write_media(connection, record)

    def media(self):
        with self.connection() as connection:
            return [json.loads(row[0]) for row in connection.execute(
                "SELECT payload FROM studio_media ORDER BY favorite DESC, updated_at DESC, id").fetchall()]

    def save_run(self, record):
        with self.connection() as connection:
            self.execute(connection, """INSERT INTO studio_runs (id,media_id,path,updated_at) VALUES (?,?,?,?)
                ON CONFLICT (id) DO UPDATE SET media_id=excluded.media_id,path=excluded.path,updated_at=excluded.updated_at""",
                (record["id"], record["media_id"], record["path"], record["updated_at"]))

    def run_paths(self):
        with self.connection() as connection:
            return [Path(row[0]) for row in connection.execute(
                "SELECT path FROM studio_runs ORDER BY updated_at DESC, id").fetchall()]

    def save_job(self, record, *, preserve_existing=False, agent_event=None):
        # Source media and artifact versions are rebound from audit files at
        # startup. Do not duplicate a growing run projection in job storage.
        payload = {k: v for k, v in record.items() if k != "run"}
        if isinstance(payload.get("result"), dict):
            payload["result"] = {k: v for k, v in payload["result"].items() if k != "run"}
        conflict = ("DO NOTHING" if preserve_existing else
                    "DO UPDATE SET status=excluded.status, started=excluded.started, payload=excluded.payload")
        with self.connection() as connection:
            self.execute(connection, f"INSERT INTO studio_jobs (id,status,started,payload) VALUES (?,?,?,?) ON CONFLICT (id) {conflict}",
                         (record["id"], record["status"], record.get("started", time.time()), encode(payload)))
            if agent_event is not None:
                # Commit the durable event and its current job projection together.
                self.execute(connection, "INSERT INTO studio_agent_events (job_id,seq,payload) VALUES (?,?,?)",
                             (record["id"], agent_event["seq"], encode(agent_event)))

    def agent_events(self, job_id, *, after=0, limit=100):
        with self.connection() as connection:
            rows = self.execute(connection, """SELECT payload FROM studio_agent_events
                WHERE job_id=? AND seq>? ORDER BY seq LIMIT ?""", (job_id, after, limit + 1)).fetchall()
        events = [json.loads(row[0]) for row in rows[:limit]]
        return {"events": events, "next_cursor": events[-1]["seq"] if events else after, "has_more": len(rows) > limit}

    def jobs(self):
        with self.connection() as connection:
            return [json.loads(row[0]) for row in connection.execute(
                "SELECT payload FROM studio_jobs ORDER BY started, id").fetchall()]
