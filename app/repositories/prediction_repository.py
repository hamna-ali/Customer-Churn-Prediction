"""Repository for database CRUD operations on prediction_records."""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple, Union

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import PredictionRecord

logger = logging.getLogger("churn.api.repository")


class PredictionRepository:
    """Async repository managing transactional persistence for prediction records."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create(self, data: Dict[str, Any]) -> PredictionRecord:
        """Persist a single prediction record within transaction."""
        record = PredictionRecord(
            id=data.get("id") or uuid.uuid4(),
            customer_id=data.get("customer_id"),
            churn_probability=data["churn_probability"],
            decision_threshold=data["decision_threshold"],
            churn_prediction=data["churn_prediction"],
            risk_tier=data["risk_tier"],
            model_version=data.get("model_version", "1.0.0"),
            explanation=data.get("explanation"),
            request_id=data.get("request_id"),
            created_at=data.get("created_at") or datetime.now(timezone.utc),
        )
        self.session.add(record)
        await self.session.commit()
        await self.session.refresh(record)
        return record

    async def create_batch(self, records_data: List[Dict[str, Any]]) -> List[PredictionRecord]:
        """Persist multiple prediction records in a single atomic database transaction."""
        if not records_data:
            return []

        records = [
            PredictionRecord(
                id=d.get("id") or uuid.uuid4(),
                customer_id=d.get("customer_id"),
                churn_probability=d["churn_probability"],
                decision_threshold=d["decision_threshold"],
                churn_prediction=d["churn_prediction"],
                risk_tier=d["risk_tier"],
                model_version=d.get("model_version", "1.0.0"),
                explanation=d.get("explanation"),
                request_id=d.get("request_id"),
                created_at=d.get("created_at") or datetime.now(timezone.utc),
            )
            for d in records_data
        ]

        self.session.add_all(records)
        await self.session.commit()
        for r in records:
            await self.session.refresh(r)
        return records

    async def get_by_id(self, record_id: Union[uuid.UUID, str]) -> Optional[PredictionRecord]:
        """Retrieve a prediction record by its UUID primary key."""
        if isinstance(record_id, str):
            try:
                record_id = uuid.UUID(record_id)
            except ValueError:
                return None

        stmt = select(PredictionRecord).where(PredictionRecord.id == record_id)
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_customer_id(
        self,
        customer_id: str,
        page: int = 1,
        page_size: int = 20,
    ) -> Tuple[List[PredictionRecord], int]:
        """Retrieve historical predictions for a given customer sorted newest-first."""
        offset = max(0, (page - 1) * page_size)

        # Count total records for this customer
        count_stmt = select(func.count(PredictionRecord.id)).where(
            PredictionRecord.customer_id == customer_id
        )
        total_count = (await self.session.execute(count_stmt)).scalar() or 0

        # Query paginated rows
        stmt = (
            select(PredictionRecord)
            .where(PredictionRecord.customer_id == customer_id)
            .order_by(PredictionRecord.created_at.desc())
            .offset(offset)
            .limit(page_size)
        )
        result = await self.session.execute(stmt)
        items = list(result.scalars().all())
        return items, total_count

    async def list_predictions(
        self,
        page: int = 1,
        page_size: int = 20,
        customer_id: Optional[str] = None,
        churn_prediction: Optional[int] = None,
        risk_tier: Optional[str] = None,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        sort_order: str = "desc",
    ) -> Tuple[List[PredictionRecord], int]:
        """Retrieve filtered and paginated prediction records with total count."""
        offset = max(0, (page - 1) * page_size)

        query = select(PredictionRecord)
        count_query = select(func.count(PredictionRecord.id))

        # Dynamic parameterized filters
        filters = []
        if customer_id:
            filters.append(PredictionRecord.customer_id == customer_id)
        if churn_prediction is not None:
            filters.append(PredictionRecord.churn_prediction == churn_prediction)
        if risk_tier:
            filters.append(PredictionRecord.risk_tier == risk_tier)
        if start_date:
            filters.append(PredictionRecord.created_at >= start_date)
        if end_date:
            filters.append(PredictionRecord.created_at <= end_date)

        if filters:
            query = query.where(*filters)
            count_query = count_query.where(*filters)

        # Apply sorting
        if sort_order.lower() == "asc":
            query = query.order_by(PredictionRecord.created_at.asc())
        else:
            query = query.order_by(PredictionRecord.created_at.desc())

        # Total matching records count
        total_count = (await self.session.execute(count_query)).scalar() or 0

        # Apply pagination limit and offset
        query = query.offset(offset).limit(page_size)
        result = await self.session.execute(query)
        items = list(result.scalars().all())

        return items, total_count
