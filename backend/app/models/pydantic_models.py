"""
Pydantic models for API request/response validation
"""
from pydantic import BaseModel, Field, EmailStr, validator
from typing import Optional, List, Dict, Any, Union
from datetime import datetime
from enum import Enum


# Enums for validation
class RiskTolerance(str, Enum):
    CONSERVATIVE = "conservative"
    MODERATE = "moderate"
    AGGRESSIVE = "aggressive"


class InvestmentExperience(str, Enum):
    BEGINNER = "beginner"
    INTERMEDIATE = "intermediate"
    ADVANCED = "advanced"


class MessageType(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class GoalStatus(str, Enum):
    ACTIVE = "active"
    COMPLETED = "completed"
    PAUSED = "paused"


class Priority(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


# User Models
class UserBase(BaseModel):
    username: str = Field(..., min_length=3, max_length=50)
    email: EmailStr
    full_name: Optional[str] = Field(None, max_length=100)
    age: Optional[int] = Field(None, ge=18, le=120)
    income: Optional[float] = Field(None, ge=0)
    risk_tolerance: Optional[RiskTolerance] = None
    investment_experience: Optional[InvestmentExperience] = None
    financial_goals: Optional[List[str]] = None


class UserCreate(UserBase):
    password: str = Field(..., min_length=8)


class UserUpdate(BaseModel):
    full_name: Optional[str] = Field(None, max_length=100)
    age: Optional[int] = Field(None, ge=18, le=120)
    income: Optional[float] = Field(None, ge=0)
    risk_tolerance: Optional[RiskTolerance] = None
    investment_experience: Optional[InvestmentExperience] = None
    financial_goals: Optional[List[str]] = None


class UserResponse(UserBase):
    id: int
    is_active: bool
    created_at: datetime
    updated_at: Optional[datetime] = None
    
    class Config:
        from_attributes = True


# Chat and Agent Models
class ChatMessage(BaseModel):
    message: str = Field(..., min_length=1, max_length=5000)
    session_id: Optional[str] = None
    context: Optional[Dict[str, Any]] = None


class AgentResponse(BaseModel):
    response: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    reasoning: Optional[str] = None
    tools_used: List[str] = []
    recommendations: Optional[List[str]] = None
    session_id: str
    timestamp: datetime


class ConversationHistory(BaseModel):
    id: int
    message_type: MessageType
    content: str
    metadata: Optional[Dict[str, Any]] = None
    timestamp: datetime
    
    class Config:
        from_attributes = True


# Investment Models
class InvestmentBase(BaseModel):
    symbol: str = Field(..., min_length=1, max_length=10)
    company_name: Optional[str] = Field(None, max_length=100)
    shares: float = Field(..., gt=0)
    purchase_price: float = Field(..., gt=0)
    purchase_date: datetime
    sector: Optional[str] = Field(None, max_length=50)
    investment_type: Optional[str] = Field(None, max_length=20)


class InvestmentCreate(InvestmentBase):
    pass


class InvestmentUpdate(BaseModel):
    shares: Optional[float] = Field(None, gt=0)
    current_price: Optional[float] = Field(None, gt=0)
    sector: Optional[str] = Field(None, max_length=50)
    investment_type: Optional[str] = Field(None, max_length=20)


class InvestmentResponse(InvestmentBase):
    id: int
    user_id: int
    current_price: Optional[float] = None
    created_at: datetime
    updated_at: Optional[datetime] = None
    
    class Config:
        from_attributes = True


# Financial Goal Models
class FinancialGoalBase(BaseModel):
    goal_type: str = Field(..., max_length=50)
    title: str = Field(..., min_length=1, max_length=100)
    description: Optional[str] = None
    target_amount: float = Field(..., gt=0)
    current_amount: float = Field(default=0.0, ge=0)
    target_date: Optional[datetime] = None
    priority: Optional[Priority] = None


class FinancialGoalCreate(FinancialGoalBase):
    pass


class FinancialGoalUpdate(BaseModel):
    title: Optional[str] = Field(None, min_length=1, max_length=100)
    description: Optional[str] = None
    target_amount: Optional[float] = Field(None, gt=0)
    current_amount: Optional[float] = Field(None, ge=0)
    target_date: Optional[datetime] = None
    priority: Optional[Priority] = None
    status: Optional[GoalStatus] = None


class FinancialGoalResponse(FinancialGoalBase):
    id: int
    user_id: int
    status: GoalStatus
    created_at: datetime
    updated_at: Optional[datetime] = None
    
    class Config:
        from_attributes = True


# ML Prediction Models
class InsurancePredictionInput(BaseModel):
    age: int = Field(..., ge=18, le=120)
    income: float = Field(..., gt=0)
    health_score: float = Field(..., ge=0, le=100)
    plan_type: str = Field(..., max_length=50)


class SpenderClassificationInput(BaseModel):
    income: float = Field(..., gt=0)
    expenses: float = Field(..., ge=0)
    savings_rate: float = Field(..., ge=0, le=1)


class MLPredictionResponse(BaseModel):
    model_type: str
    prediction_result: Dict[str, Any]
    confidence_score: Optional[float] = None
    input_features: Dict[str, Any]
    created_at: datetime
    
    class Config:
        from_attributes = True


# Market Data Models
class MarketDataRequest(BaseModel):
    symbol: str = Field(..., min_length=1, max_length=10)
    data_type: str = Field(..., max_length=50)  # daily, intraday, news, etc.


class MarketDataResponse(BaseModel):
    symbol: str
    data_type: str
    data_content: Dict[str, Any]
    source: str
    created_at: datetime
    expires_at: Optional[datetime] = None
    
    class Config:
        from_attributes = True


# Agent Memory Models
class AgentMemoryCreate(BaseModel):
    memory_type: str = Field(..., max_length=50)
    key: str = Field(..., max_length=100)
    value: Dict[str, Any]
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class AgentMemoryResponse(BaseModel):
    id: int
    user_id: int
    memory_type: str
    key: str
    value: Dict[str, Any]
    confidence: float
    usage_count: int
    last_used: datetime
    created_at: datetime
    
    class Config:
        from_attributes = True


# System Models
class HealthCheckResponse(BaseModel):
    status: str
    database: bool
    vector_store: bool
    llm_service: bool
    timestamp: datetime


class ModelConfigUpdate(BaseModel):
    model_name: Optional[str] = None
    temperature: Optional[float] = Field(None, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(None, ge=0.0, le=1.0)
    top_k: Optional[int] = Field(None, ge=1, le=100)
    max_tokens: Optional[int] = Field(None, ge=1, le=2048)


class StockUniverseResponse(BaseModel):
    approved_stocks: List[str]
    sectors: Dict[str, List[str]]
    total_count: int
    last_updated: str


# Error Models
class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.now)
