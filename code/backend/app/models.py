import datetime
import uuid

from sqlalchemy import (
    Column, String, Text, DateTime, ForeignKey, Integer, Boolean
)
from sqlalchemy.orm import relationship

from .db import Base


def gen_id() -> str:
    return uuid.uuid4().hex[:12]


def now() -> datetime.datetime:
    # Existing SQLite columns store naive UTC timestamps.
    return datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)


class Project(Base):
    __tablename__ = "projects"

    id = Column(String, primary_key=True, default=gen_id)
    name = Column(String, nullable=False)
    description = Column(Text, default="")
    created_at = Column(DateTime, default=now)

    runs = relationship(
        "Run", back_populates="project", cascade="all, delete-orphan",
        order_by="desc(Run.created_at)",
    )


class Run(Base):
    __tablename__ = "runs"

    id = Column(String, primary_key=True, default=gen_id)
    project_id = Column(String, ForeignKey("projects.id"), nullable=False)
    name = Column(String, nullable=False)

    status = Column(String, default="created")

    model_name = Column(String, default="qwen2.5:14b")
    base_url = Column(String, default="http://ollama:11434")

    schema_json = Column(Text, nullable=False)

    created_at = Column(DateTime, default=now)
    started_at = Column(DateTime, nullable=True)
    finished_at = Column(DateTime, nullable=True)

    project = relationship("Project", back_populates="runs")
    documents = relationship(
        "Document", back_populates="run", cascade="all, delete-orphan",
        order_by="Document.position",
    )


class Document(Base):
    __tablename__ = "documents"

    id = Column(String, primary_key=True, default=gen_id)
    run_id = Column(String, ForeignKey("runs.id"), nullable=False)
    position = Column(Integer, default=0)

    original_filename = Column(String, nullable=False)
    slug = Column(String, nullable=False, default="document")

    status = Column(String, default="queued")
    current_stage = Column(String, default="")
    stage_error = Column(Text, default="")

    page_count = Column(Integer, nullable=True)
    file_size_bytes = Column(Integer, nullable=True)

    attempts = Column(Integer, default=0)
    processing_owner = Column(String, nullable=True)
    lease_until = Column(DateTime, nullable=True)

    created_at = Column(DateTime, default=now)
    updated_at = Column(DateTime, default=now)

    run = relationship("Run", back_populates="documents")
