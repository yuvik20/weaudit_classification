from datetime import datetime
from apps.db.control_base import ControlBase
from sqlalchemy import Column, Integer, String, DateTime, Boolean, Text


class Tenant(ControlBase):
    __tablename__ = "tenants"
    __table_args__ = {"schema": "platform"}

    id = Column(Integer, primary_key=True)
    company_name = Column(String(200), nullable=False)
    slug = Column(String(120), nullable=False, unique=True)
    db_url = Column(Text, nullable=False)
    is_active = Column(Boolean, nullable=False, default=True)
    created_at = Column(DateTime, nullable=False, default=datetime.utcnow)
    updated_at = Column(DateTime, nullable=False, default=datetime.utcnow, onupdate=datetime.utcnow)
