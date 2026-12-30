"""SQLAlchemy 2.x Declarative Base for VisionLogix models."""

from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    """Shared base class for all VisionLogix PostgreSQL ORM models."""
    pass
