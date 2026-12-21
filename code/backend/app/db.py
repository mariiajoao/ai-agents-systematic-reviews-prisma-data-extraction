from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base

from . import config

config.ensure_dirs()

connect_args = {"check_same_thread": False, "timeout": 60} if config.DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(config.DATABASE_URL, connect_args=connect_args, future=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
Base = declarative_base()

if config.DATABASE_URL.startswith("sqlite"):
    from sqlalchemy import event

    @event.listens_for(engine, "connect")
    def _configure_sqlite(connection, _):
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA foreign_keys=ON")


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def new_session():
    return SessionLocal()


def run_lightweight_migrations() -> None:
    if not config.DATABASE_URL.startswith("sqlite"):
        return

    import logging
    logger = logging.getLogger("db.migrate")

    with engine.connect() as conn:
        for table in Base.metadata.sorted_tables:
            existing_cols = {
                row[1] for row in conn.exec_driver_sql(f'PRAGMA table_info("{table.name}")').fetchall()
            }
            if not existing_cols:
                continue

            for col in table.columns:
                if col.name in existing_cols:
                    continue

                col_type = col.type.compile(engine.dialect)
                default_clause = ""
                default = getattr(col, "default", None)
                if default is not None and getattr(default, "is_scalar", False):
                    arg = default.arg
                    if isinstance(arg, bool):
                        default_clause = f" DEFAULT {int(arg)}"
                    elif isinstance(arg, (int, float)):
                        default_clause = f" DEFAULT {arg}"
                    elif isinstance(arg, str):
                        escaped = arg.replace("'", "''")
                        default_clause = f" DEFAULT '{escaped}'"

                logger.info("Migrating table '%s': adding missing column '%s'.", table.name, col.name)
                conn.exec_driver_sql(
                    f'ALTER TABLE "{table.name}" ADD COLUMN "{col.name}" {col_type}{default_clause}'
                )
                conn.commit()
