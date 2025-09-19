"""
FastAPI Main Application for Financial Advisor Agentic Backend
"""
from fastapi import FastAPI, HTTPException, Depends, BackgroundTasks, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session
from typing import Dict, List, Optional, Any
import logging
from datetime import datetime
import uuid

from .config.settings import settings
from .config.database import get_db, create_tables
from .models.pydantic_models import (
    ChatMessage, AgentResponse, UserCreate, UserResponse, UserUpdate,
    InvestmentCreate, InvestmentResponse, FinancialGoalCreate, FinancialGoalResponse,
    InsurancePredictionInput, SpenderClassificationInput, MLPredictionResponse,
    MarketDataRequest, MarketDataResponse, ModelConfigUpdate, HealthCheckResponse,
    StockUniverseResponse, ErrorResponse
)
from .models.database_models import User, Investment, FinancialGoal, Conversation
from .agents.financial_agent import financial_agent
from .services.llm_service import llm_service
from .services.rag_service import rag_service
from .services.ml_service import ml_service
from .services.text_to_sql_service import text_to_sql_service
from .services.agent_memory_service import agent_memory_service
from .utils.stock_universe import stock_universe

# Configure logging
logging.basicConfig(level=getattr(logging, settings.log_level))
logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title="Financial Advisor Agentic API",
    description="Autonomous AI Financial Advisor with LangGraph, RAG, and ML capabilities",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Create database tables on startup
@app.on_event("startup")
async def startup_event():
    """Initialize the application"""
    try:
        create_tables()
        logger.info("Application started successfully")
    except Exception as e:
        logger.error(f"Error during startup: {e}")
        raise


# Health Check Endpoints
@app.get("/health", response_model=HealthCheckResponse)
async def health_check():
    """Health check endpoint"""
    try:
        db_healthy = True  # Add actual database health check
        vector_store_healthy = rag_service.health_check()
        llm_healthy = llm_service.health_check()
        
        overall_status = "healthy" if all([db_healthy, vector_store_healthy, llm_healthy]) else "unhealthy"
        
        return HealthCheckResponse(
            status=overall_status,
            database=db_healthy,
            vector_store=vector_store_healthy,
            llm_service=llm_healthy,
            timestamp=datetime.now()
        )
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(status_code=500, detail="Health check failed")


# Agent Chat Endpoints
@app.post("/agent/chat", response_model=AgentResponse)
async def agent_chat(
    message: ChatMessage,
    user_id: int = 1,  # Default user for demo
    db: Session = Depends(get_db)
):
    """Main agentic chat endpoint"""
    try:
        # Generate session ID if not provided
        session_id = message.session_id or str(uuid.uuid4())
        
        # Store user message in conversation history
        user_conversation = Conversation(
            user_id=user_id,
            session_id=session_id,
            message_type="user",
            content=message.message,
            metadata=message.context or {},
            timestamp=datetime.now()
        )
        db.add(user_conversation)
        db.commit()
        
        # Process query through the agent
        agent_result = await financial_agent.process_query(
            user_id=user_id,
            user_query=message.message,
            session_id=session_id,
            user_context=message.context
        )
        
        # Store agent response in conversation history
        agent_conversation = Conversation(
            user_id=user_id,
            session_id=session_id,
            message_type="assistant",
            content=agent_result["response"],
            metadata={
                "confidence": agent_result.get("confidence", 0.0),
                "tools_used": agent_result.get("tools_used", []),
                "workflow_trace": agent_result.get("workflow_trace", {})
            },
            timestamp=datetime.now()
        )
        db.add(agent_conversation)
        db.commit()
        
        return AgentResponse(
            response=agent_result["response"],
            confidence=agent_result.get("confidence", 0.0),
            reasoning=agent_result.get("reasoning", ""),
            tools_used=agent_result.get("tools_used", []),
            recommendations=agent_result.get("recommendations", []),
            session_id=session_id,
            timestamp=agent_result.get("timestamp", datetime.now())
        )
        
    except Exception as e:
        logger.error(f"Error in agent chat: {e}")
        raise HTTPException(status_code=500, detail=f"Agent processing failed: {str(e)}")


@app.get("/agent/memory/{user_id}")
async def get_agent_memory(user_id: int, memory_type: Optional[str] = None):
    """Get agent memory for a user"""
    try:
        memories = await agent_memory_service.retrieve_memory(
            user_id=user_id,
            memory_type=memory_type,
            limit=50
        )
        return {"memories": memories, "count": len(memories)}
    except Exception as e:
        logger.error(f"Error retrieving agent memory: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve agent memory")


@app.get("/agent/context/{user_id}")
async def get_user_context(user_id: int):
    """Get user context for agent interactions"""
    try:
        context = await agent_memory_service.get_user_context(user_id)
        return context
    except Exception as e:
        logger.error(f"Error getting user context: {e}")
        raise HTTPException(status_code=500, detail="Failed to get user context")


# ML Prediction Endpoints
@app.post("/ml/insurance", response_model=MLPredictionResponse)
async def predict_insurance(input_data: InsurancePredictionInput):
    """Predict insurance premium"""
    try:
        result = await ml_service.predict_insurance_premium(
            age=input_data.age,
            income=input_data.income,
            health_score=input_data.health_score,
            plan_type=input_data.plan_type
        )
        
        if "error" in result:
            raise HTTPException(status_code=400, detail=result["error"])
        
        return MLPredictionResponse(**result)
    except Exception as e:
        logger.error(f"Error in insurance prediction: {e}")
        raise HTTPException(status_code=500, detail="Insurance prediction failed")


@app.post("/ml/spender-classification", response_model=MLPredictionResponse)
async def classify_spender(input_data: SpenderClassificationInput):
    """Classify user spending behavior"""
    try:
        result = await ml_service.classify_spender_type(
            income=input_data.income,
            expenses=input_data.expenses,
            savings_rate=input_data.savings_rate
        )
        
        if "error" in result:
            raise HTTPException(status_code=400, detail=result["error"])
        
        return MLPredictionResponse(**result)
    except Exception as e:
        logger.error(f"Error in spender classification: {e}")
        raise HTTPException(status_code=500, detail="Spender classification failed")


@app.post("/ml/stock-forecast")
async def forecast_stock(symbol: str, days_ahead: int = 30):
    """Forecast stock price"""
    try:
        # Get historical data (placeholder - in real implementation, get from database)
        historical_data = [100.0, 101.5, 99.8, 102.3, 104.1]  # Sample data
        
        result = await ml_service.forecast_stock_price(
            symbol=symbol,
            historical_data=historical_data,
            days_ahead=days_ahead
        )
        
        if "error" in result:
            raise HTTPException(status_code=400, detail=result["error"])
        
        return result
    except Exception as e:
        logger.error(f"Error in stock forecasting: {e}")
        raise HTTPException(status_code=500, detail="Stock forecasting failed")


# Market Data Endpoints
@app.get("/market/stock/{symbol}")
async def get_stock_data(symbol: str, data_type: str = "daily"):
    """Get stock market data"""
    try:
        result = await rag_service.get_stock_data(symbol, data_type)
        
        if "error" in result:
            raise HTTPException(status_code=400, detail=result["error"])
        
        return result
    except Exception as e:
        logger.error(f"Error getting stock data: {e}")
        raise HTTPException(status_code=500, detail="Failed to get stock data")


@app.get("/market/company/{symbol}")
async def get_company_overview(symbol: str):
    """Get company overview"""
    try:
        result = await rag_service.get_company_overview(symbol)
        
        if "error" in result:
            raise HTTPException(status_code=400, detail=result["error"])
        
        return result
    except Exception as e:
        logger.error(f"Error getting company overview: {e}")
        raise HTTPException(status_code=500, detail="Failed to get company overview")


@app.get("/market/news")
async def get_financial_news(symbol: Optional[str] = None, topics: Optional[str] = None):
    """Get financial news"""
    try:
        topics_list = topics.split(",") if topics else None
        result = await rag_service.get_financial_news(symbol, topics_list)
        
        if "error" in result:
            raise HTTPException(status_code=400, detail=result["error"])
        
        return result
    except Exception as e:
        logger.error(f"Error getting financial news: {e}")
        raise HTTPException(status_code=500, detail="Failed to get financial news")


@app.get("/market/sectors")
async def get_sector_performance():
    """Get sector performance data"""
    try:
        result = await rag_service.get_sector_performance()
        
        if "error" in result:
            raise HTTPException(status_code=400, detail=result["error"])
        
        return result
    except Exception as e:
        logger.error(f"Error getting sector performance: {e}")
        raise HTTPException(status_code=500, detail="Failed to get sector performance")


# Stock Universe Endpoints
@app.get("/stocks/universe", response_model=StockUniverseResponse)
async def get_stock_universe():
    """Get approved stock universe"""
    try:
        approved_stocks = stock_universe.get_approved_stocks()
        sectors = {}
        
        for sector in stock_universe.get_all_sectors():
            sectors[sector] = stock_universe.get_stocks_by_sector(sector)
        
        stats = stock_universe.get_universe_stats()
        
        return StockUniverseResponse(
            approved_stocks=approved_stocks,
            sectors=sectors,
            total_count=len(approved_stocks),
            last_updated=stats.get("last_updated", "Unknown")
        )
    except Exception as e:
        logger.error(f"Error getting stock universe: {e}")
        raise HTTPException(status_code=500, detail="Failed to get stock universe")


@app.post("/stocks/validate")
async def validate_stocks(symbols: List[str]):
    """Validate stock symbols against approved universe"""
    try:
        result = stock_universe.validate_stock_list(symbols)
        return result
    except Exception as e:
        logger.error(f"Error validating stocks: {e}")
        raise HTTPException(status_code=500, detail="Stock validation failed")


@app.get("/stocks/sector/{sector}")
async def get_stocks_by_sector(sector: str):
    """Get stocks in a specific sector"""
    try:
        stocks = stock_universe.get_stocks_by_sector(sector)
        if not stocks:
            available_sectors = stock_universe.get_all_sectors()
            raise HTTPException(
                status_code=404, 
                detail=f"Sector '{sector}' not found. Available sectors: {available_sectors}"
            )
        
        return {"sector": sector, "stocks": stocks, "count": len(stocks)}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting stocks by sector: {e}")
        raise HTTPException(status_code=500, detail="Failed to get stocks by sector")


# Text-to-SQL Endpoints
@app.post("/sql/query")
async def execute_natural_language_query(
    query: str, 
    user_id: Optional[int] = None, 
    limit: int = 100
):
    """Execute natural language database query"""
    try:
        result = await text_to_sql_service.execute_natural_language_query(
            query, user_id, limit
        )
        
        if "error" in result:
            raise HTTPException(status_code=400, detail=result["error"])
        
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error executing natural language query: {e}")
        raise HTTPException(status_code=500, detail="Query execution failed")


@app.post("/sql/convert")
async def convert_to_sql(query: str, user_id: Optional[int] = None):
    """Convert natural language to SQL"""
    try:
        result = await text_to_sql_service.natural_language_to_sql(query, user_id)
        
        if "error" in result:
            raise HTTPException(status_code=400, detail=result["error"])
        
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error converting to SQL: {e}")
        raise HTTPException(status_code=500, detail="SQL conversion failed")


@app.get("/sql/suggestions")
async def get_query_suggestions(user_id: Optional[int] = None):
    """Get suggested database queries"""
    try:
        user_context = None
        if user_id:
            user_context = await agent_memory_service.get_user_context(user_id)
        
        suggestions = await text_to_sql_service.get_query_suggestions(user_context)
        return {"suggestions": suggestions}
    except Exception as e:
        logger.error(f"Error getting query suggestions: {e}")
        raise HTTPException(status_code=500, detail="Failed to get query suggestions")


# LLM Management Endpoints
@app.post("/llm/config")
async def update_llm_config(config: ModelConfigUpdate):
    """Update LLM configuration"""
    try:
        config_dict = config.dict(exclude_unset=True)
        
        if config.model_name:
            success = llm_service.switch_model(config.model_name)
            if not success:
                raise HTTPException(status_code=400, detail="Failed to switch model")
        
        # Update other parameters
        updated_config = llm_service.update_config(**config_dict)
        
        return {"message": "Configuration updated successfully", "updated_config": updated_config}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error updating LLM config: {e}")
        raise HTTPException(status_code=500, detail="Failed to update LLM configuration")


@app.get("/llm/info")
async def get_llm_info():
    """Get current LLM information"""
    try:
        info = llm_service.get_model_info()
        return info
    except Exception as e:
        logger.error(f"Error getting LLM info: {e}")
        raise HTTPException(status_code=500, detail="Failed to get LLM information")


# Analytics Endpoints
@app.get("/analytics/memory-stats")
async def get_memory_stats(user_id: Optional[int] = None):
    """Get agent memory statistics"""
    try:
        stats = agent_memory_service.get_memory_stats(user_id)
        return stats
    except Exception as e:
        logger.error(f"Error getting memory stats: {e}")
        raise HTTPException(status_code=500, detail="Failed to get memory statistics")


@app.get("/analytics/ml-models")
async def get_ml_model_info():
    """Get ML model information"""
    try:
        info = ml_service.get_model_info()
        return info
    except Exception as e:
        logger.error(f"Error getting ML model info: {e}")
        raise HTTPException(status_code=500, detail="Failed to get ML model information")


# User Management Endpoints (Basic)
@app.post("/users", response_model=UserResponse)
async def create_user(user: UserCreate, db: Session = Depends(get_db)):
    """Create a new user"""
    try:
        # Check if user already exists
        existing_user = db.query(User).filter(User.email == user.email).first()
        if existing_user:
            raise HTTPException(status_code=400, detail="User with this email already exists")
        
        # Create new user (password hashing should be implemented)
        db_user = User(
            username=user.username,
            email=user.email,
            hashed_password=user.password,  # Should be hashed
            full_name=user.full_name,
            age=user.age,
            income=user.income,
            risk_tolerance=user.risk_tolerance,
            investment_experience=user.investment_experience,
            financial_goals=user.financial_goals
        )
        
        db.add(db_user)
        db.commit()
        db.refresh(db_user)
        
        return UserResponse.from_orm(db_user)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error creating user: {e}")
        raise HTTPException(status_code=500, detail="Failed to create user")


@app.get("/users/{user_id}", response_model=UserResponse)
async def get_user(user_id: int, db: Session = Depends(get_db)):
    """Get user by ID"""
    try:
        user = db.query(User).filter(User.id == user_id).first()
        if not user:
            raise HTTPException(status_code=404, detail="User not found")
        
        return UserResponse.from_orm(user)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting user: {e}")
        raise HTTPException(status_code=500, detail="Failed to get user")


# Error handlers
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler"""
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error="Internal server error",
            detail=str(exc),
            timestamp=datetime.now()
        ).dict()
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.api_reload
    )
