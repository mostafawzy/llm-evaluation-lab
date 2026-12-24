"""SQLite (or any SQLAlchemy URL) persistence for run reports and human review labels."""

from __future__ import annotations

import builtins
import os
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import Engine
from sqlmodel import Field, Session, SQLModel, create_engine, desc, select

from .report import RunReport


class RunRow(SQLModel, table=True):
    __tablename__ = "runs"

    id: str = Field(primary_key=True)
    name: str = Field(index=True)
    status: str
    source: str
    model: str
    provider: str
    dataset: str
    created_at: datetime = Field(index=True)
    report_json: str


class HumanLabelRow(SQLModel, table=True):
    __tablename__ = "human_labels"

    run_id: str = Field(primary_key=True, index=True)
    variant: str = Field(primary_key=True)
    case_id: str = Field(primary_key=True)
    passed: bool
    unsupported_claim: bool = False
    reason: str = ""
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


def default_url() -> str:
    url = os.environ.get("EVALLAB_DATABASE_URL")
    if url:
        return url
    path = Path(os.environ.get("EVALLAB_DB", "runs/evallab.db"))
    path.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{path}"


class Store:
    def __init__(self, url: str | None = None):
        self.engine: Engine = create_engine(url or default_url())
        SQLModel.metadata.create_all(self.engine)

    def save(self, report: RunReport) -> None:
        row = RunRow(
            id=report.id,
            name=report.name,
            status=report.status,
            source=report.source,
            model=report.model,
            provider=report.provider,
            dataset=report.dataset,
            created_at=report.created_at,
            report_json=report.model_dump_json(),
        )
        with Session(self.engine) as session:
            session.merge(row)
            session.commit()

    def get(self, run_id: str) -> RunReport | None:
        with Session(self.engine) as session:
            row = session.get(RunRow, run_id)
            return RunReport.model_validate_json(row.report_json) if row else None

    def list(self, limit: int = 100) -> list[RunRow]:
        with Session(self.engine) as session:
            query = select(RunRow).order_by(desc(RunRow.created_at)).limit(limit)
            return list(session.exec(query))

    def delete(self, run_id: str) -> bool:
        with Session(self.engine) as session:
            row = session.get(RunRow, run_id)
            if row is None:
                return False
            for label in session.exec(select(HumanLabelRow).where(HumanLabelRow.run_id == run_id)):
                session.delete(label)
            session.delete(row)
            session.commit()
            return True

    def save_label(
        self,
        run_id: str,
        variant: str,
        case_id: str,
        passed: bool,
        unsupported_claim: bool = False,
        reason: str = "",
    ) -> HumanLabelRow:
        row = HumanLabelRow(
            run_id=run_id,
            variant=variant,
            case_id=case_id,
            passed=passed,
            unsupported_claim=unsupported_claim,
            reason=reason,
            updated_at=datetime.now(UTC),
        )
        with Session(self.engine) as session:
            merged = session.merge(row)
            session.commit()
            session.refresh(merged)
            return merged

    def list_labels(self, run_id: str, variant: str | None = None) -> builtins.list[HumanLabelRow]:
        with Session(self.engine) as session:
            query = select(HumanLabelRow).where(HumanLabelRow.run_id == run_id)
            if variant is not None:
                query = query.where(HumanLabelRow.variant == variant)
            return builtins.list(session.exec(query))
