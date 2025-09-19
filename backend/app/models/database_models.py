"""
SQLAlchemy database models for the Financial Advisor system
"""
from sqlalchemy import Column, Integer, String, Float, DateTime, Text, Boolean, JSON, ForeignKey
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from datetime import datetime
from typing import Optional

from ..config.database import Base


class User(Base):
    """User model for storing user profiles and authentication"""
    __tablename__ = "users"
    
    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(50), unique=True, index=True, nullable=False)
    email = Column(String(100), unique=True, index=True, nullable=False)
    hashed_password = Column(String(255), nullable=False)
    full_name = Column(String(100))
    age = Column(Integer)
    income = Column(Float)
    risk_tolerance = Column(String(20))  # conservative, moderate, aggressive
    investment_experience = Column(String(20))  # beginner, intermediate, advanced
    financial_goals = Column(JSON)  # List of financial goals
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())
    
    # Relationships
    conversations = relationship("Conversation", back_populates="user")
    investments = relationship("Investment", back_populates="user")
    goals = relationship("FinancialGoal", back_populates="user")
    ml_predictions = relationship("MLPrediction", back_populates="user")


class Conversation(Base):
    """Conversation history for agent memory"""
    __tablename__ = "conversations"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    session_id = Column(String(100), index=True)
    message_type = Column(String(20))  # user, assistant, system
    content = Column(Text, nullable=False)
    metadata = Column(JSON)  # Additional context, tool usage, etc.
    timestamp = Column(DateTime(timezone=True), server_default=func.now())
    
    # Relationships
    user = relationship("User", back_populates="conversations")


class Investment(Base):
    """User investment portfolio tracking"""
    __tablename__ = "investments"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    symbol = Column(String(10), nullable=False)
    company_name = Column(String(100))
    shares = Column(Float, nullable=False)
    purchase_price = Column(Float, nullable=False)
    current_price = Column(Float)
    purchase_date = Column(DateTime(timezone=True), nullable=False)
    sector = Column(String(50))
    investment_type = Column(String(20))  # stock, etf, bond, etc.
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())
    
    # Relationships
    user = relationship("User", back_populates="investments")


class FinancialGoal(Base):
    """User financial goals and progress tracking"""
    __tablename__ = "financial_goals"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    goal_type = Column(String(50), nullable=False)  # retirement, house, education, etc.
    title = Column(String(100), nullable=False)
    description = Column(Text)
    target_amount = Column(Float, nullable=False)
    current_amount = Column(Float, default=0.0)
    target_date = Column(DateTime(timezone=True))
    priority = Column(String(20))  # high, medium, low
    status = Column(String(20), default="active")  # active, completed, paused
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())
    
    # Relationships
    user = relationship("User", back_populates="goals")


class MLPrediction(Base):
    """ML model predictions and results storage"""
    __tablename__ = "ml_predictions"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    model_type = Column(String(50), nullable=False)  # insurance, clustering, timeseries, etc.
    model_version = Column(String(20))
    input_features = Column(JSON, nullable=False)
    prediction_result = Column(JSON, nullable=False)
    confidence_score = Column(Float)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    
    # Relationships
    user = relationship("User", back_populates="ml_predictions")


class MarketData(Base):
    """Market data cache from Alpha Vantage"""
    __tablename__ = "market_data"
    
    id = Column(Integer, primary_key=True, index=True)
    symbol = Column(String(10), nullable=False, index=True)
    data_type = Column(String(50), nullable=False)  # daily, intraday, news, etc.
    data_content = Column(JSON, nullable=False)
    source = Column(String(50), default="alpha_vantage")
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    expires_at = Column(DateTime(timezone=True))


class AgentMemory(Base):
    """Agent memory for learning user preferences and patterns"""
    __tablename__ = "agent_memory"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    memory_type = Column(String(50), nullable=False)  # preference, pattern, insight, etc.
    key = Column(String(100), nullable=False)
    value = Column(JSON, nullable=False)
    confidence = Column(Float, default=1.0)
    usage_count = Column(Integer, default=1)
    last_used = Column(DateTime(timezone=True), server_default=func.now())
    created_at = Column(DateTime(timezone=True), server_default=func.now())
