"""Database session lifecycle, async engine, and FastAPI session dependency."""

from __future__ import annotations

import logging
from typing import AsyncGenerator, Optional

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.config import Settings, get_settings

logger = logging.getLogger("churn.api.db")

_async_engine: Optional[AsyncEngine] = None
_async_session_factory: Optional[async_sessionmaker[AsyncSession]] = None


def get_async_engine(settings: Optional[Settings] = None) -> AsyncEngine:
    """Create or return the global application-level async SQLAlchemy engine."""
    global _async_engine, _async_session_factory
    if _async_engine is None:
        cfg = settings or get_settings()
        db_url = cfg.database_url

        # Safely log masked host without credentials
        masked_host = db_url.split("@")[-1] if "@" in db_url else "local"
        logger.info(f"Initializing AsyncEngine for database on {masked_host}...")

        # SQLite async connection args vs PostgreSQL connection pool args
        if db_url.startswith("sqlite"):
            _async_engine = create_async_engine(
                db_url,
                echo=cfg.db_echo,
                future=True,
            )
        else:
            _async_engine = create_async_engine(
                db_url,
                echo=cfg.db_echo,
                pool_size=cfg.db_pool_size,
                max_overflow=cfg.db_max_overflow,
                pool_timeout=cfg.db_pool_timeout,
                pool_pre_ping=True,  # Proactively test connections before checkout
                future=True,
            )

        _async_session_factory = async_sessionmaker(
            bind=_async_engine,
            class_=AsyncSession,
            expire_on_commit=False,
            autoflush=False,
        )

    return _async_engine


def get_async_session_factory(
    settings: Optional[Settings] = None,
) -> async_sessionmaker[AsyncSession]:
    """Retrieve the global async sessionmaker factory."""
    global _async_session_factory
    if _async_session_factory is None:
        get_async_engine(settings)
    assert _async_session_factory is not None
    return _async_session_factory


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI request-scoped database session dependency.

    Guarantees proper session closure and rollback upon exception.
    """
    session_factory = get_async_session_factory()
    async with session_factory() as session:
        try:
            yield session
        except Exception as exc:
            logger.error(f"Rolling back database session due to unhandled exception: {exc}")
            await session.rollback()
            raise


async def check_db_connectivity(settings: Optional[Settings] = None) -> bool:
    """Verify database availability with a lightweight ping query.

    Returns True if database is reachable, False otherwise.
    """
    try:
        engine = get_async_engine(settings)
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1;"))
        return True
    except Exception as exc:
        logger.warning(f"Database connectivity check failed: {exc}")
        return False


async def close_db_engine() -> None:
    """Gracefully dispose of all connection pool sockets on application shutdown."""
    global _async_engine, _async_session_factory
    if _async_engine is not None:
        logger.info("Disposing database AsyncEngine connection pool...")
        await _async_engine.dispose()
        _async_engine = None
        _async_session_factory = None
