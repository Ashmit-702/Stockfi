"""
db.py - Database setup using SQLAlchemy
Supports SQLite (dev) and PostgreSQL (Render production)
"""

import os
from datetime import datetime, timezone

from dotenv import load_dotenv
from sqlalchemy import Column, DateTime, Float, Integer, String, Text, create_engine, inspect, text
from sqlalchemy.orm import declarative_base, sessionmaker

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./sentifi.db")

# Render gives postgres:// but SQLAlchemy needs postgresql://
if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql://", 1)

engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
    connect_args={"check_same_thread": False} if "sqlite" in DATABASE_URL else {},
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class SentimentRecord(Base):
    __tablename__ = "sentiment_records"

    id = Column(Integer, primary_key=True, index=True)
    ticker = Column(String(10), index=True, nullable=False)
    source = Column(String(20), nullable=False)        # 'news' or 'twitter'
    text = Column(Text, nullable=False)
    score = Column(Float, nullable=False)              # -1.0 to 1.0
    label = Column(String(10), nullable=False)         # positive/negative/neutral
    confidence = Column(Float, nullable=False)
    created_at = Column(DateTime, default=_utcnow)     # when the story was published


class SignalRecord(Base):
    __tablename__ = "signal_records"

    id = Column(Integer, primary_key=True, index=True)
    ticker = Column(String(10), index=True, nullable=False)
    signal = Column(String(10), nullable=False)        # BUY / SELL / HOLD
    avg_score = Column(Float, nullable=False)
    weighted_score = Column(Float, nullable=False)
    post_count = Column(Integer, nullable=False)
    news_score = Column("reddit_score", Float, nullable=True)  # column name kept for existing databases
    twitter_score = Column(Float, nullable=True)
    conviction = Column(Float, nullable=True)          # -100 to 100
    price = Column(Float, nullable=True)
    model = Column(String(20), nullable=True)
    created_at = Column(DateTime, default=_utcnow)


def init_db():
    Base.metadata.create_all(bind=engine)
    # Databases created by version 1 lack the newer nullable columns.
    table = SignalRecord.__table__
    present = {c["name"] for c in inspect(engine).get_columns(table.name)}
    with engine.begin() as conn:
        for column in table.columns:
            if column.name not in present:
                kind = column.type.compile(engine.dialect)
                conn.execute(text(f"ALTER TABLE {table.name} ADD COLUMN {column.name} {kind}"))


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
