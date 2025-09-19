"""
API Client for communicating with the FastAPI backend
"""
import requests
import streamlit as st
from typing import Dict, List, Optional, Any
import logging
from datetime import datetime

logger = logging.getLogger(__name__)


class APIClient:
    """Client for making API requests to the backend"""
    
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()
        self.session.headers.update({
            "Content-Type": "application/json",
            "Accept": "application/json"
        })
    
    def _make_request(self, method: str, endpoint: str, data: Optional[Dict] = None, params: Optional[Dict] = None) -> Optional[Dict]:
        """Make HTTP request to the API"""
        url = f"{self.base_url}{endpoint}"
        
        try:
            if method.upper() == "GET":
                response = self.session.get(url, params=params)
            elif method.upper() == "POST":
                response = self.session.post(url, json=data, params=params)
            elif method.upper() == "PUT":
                response = self.session.put(url, json=data, params=params)
            elif method.upper() == "DELETE":
                response = self.session.delete(url, params=params)
            else:
                raise ValueError(f"Unsupported HTTP method: {method}")
            
            response.raise_for_status()
            return response.json()
            
        except requests.exceptions.ConnectionError:
            st.error("❌ Cannot connect to backend server. Please ensure the API is running.")
            return None
        except requests.exceptions.HTTPError as e:
            if response.status_code == 422:
                st.error(f"❌ Validation Error: {response.json().get('detail', 'Invalid request data')}")
            elif response.status_code == 500:
                st.error("❌ Server Error: Internal server error occurred")
            else:
                st.error(f"❌ HTTP Error {response.status_code}: {e}")
            return None
        except requests.exceptions.RequestException as e:
            st.error(f"❌ Request Error: {e}")
            return None
        except Exception as e:
            st.error(f"❌ Unexpected Error: {e}")
            return None
    
    def get(self, endpoint: str, params: Optional[Dict] = None) -> Optional[Dict]:
        """Make GET request"""
        return self._make_request("GET", endpoint, params=params)
    
    def post(self, endpoint: str, data: Optional[Dict] = None, params: Optional[Dict] = None) -> Optional[Dict]:
        """Make POST request"""
        return self._make_request("POST", endpoint, data=data, params=params)
    
    def put(self, endpoint: str, data: Optional[Dict] = None, params: Optional[Dict] = None) -> Optional[Dict]:
        """Make PUT request"""
        return self._make_request("PUT", endpoint, data=data, params=params)
    
    def delete(self, endpoint: str, params: Optional[Dict] = None) -> Optional[Dict]:
        """Make DELETE request"""
        return self._make_request("DELETE", endpoint, params=params)
    
    # Agent endpoints
    def chat_with_agent(self, message: str, user_id: int = 1, session_id: Optional[str] = None, context: Optional[Dict] = None) -> Optional[Dict]:
        """Send message to the agent"""
        data = {
            "message": message,
            "session_id": session_id,
            "context": context
        }
        return self.post(f"/agent/chat?user_id={user_id}", data)
    
    def get_agent_memory(self, user_id: int, memory_type: Optional[str] = None) -> Optional[Dict]:
        """Get agent memory for user"""
        params = {"memory_type": memory_type} if memory_type else None
        return self.get(f"/agent/memory/{user_id}", params)
    
    def get_user_context(self, user_id: int) -> Optional[Dict]:
        """Get user context"""
        return self.get(f"/agent/context/{user_id}")
    
    # ML endpoints
    def predict_insurance(self, age: int, income: float, health_score: float, plan_type: str) -> Optional[Dict]:
        """Predict insurance premium"""
        data = {
            "age": age,
            "income": income,
            "health_score": health_score,
            "plan_type": plan_type
        }
        return self.post("/ml/insurance", data)
    
    def classify_spender(self, income: float, expenses: float, savings_rate: float) -> Optional[Dict]:
        """Classify spender type"""
        data = {
            "income": income,
            "expenses": expenses,
            "savings_rate": savings_rate
        }
        return self.post("/ml/spender-classification", data)
    
    def forecast_stock(self, symbol: str, days_ahead: int = 30) -> Optional[Dict]:
        """Forecast stock price"""
        params = {"symbol": symbol, "days_ahead": days_ahead}
        return self.post("/ml/stock-forecast", params=params)
    
    # Market data endpoints
    def get_stock_data(self, symbol: str, data_type: str = "daily") -> Optional[Dict]:
        """Get stock market data"""
        params = {"data_type": data_type}
        return self.get(f"/market/stock/{symbol}", params)
    
    def get_company_overview(self, symbol: str) -> Optional[Dict]:
        """Get company overview"""
        return self.get(f"/market/company/{symbol}")
    
    def get_financial_news(self, symbol: Optional[str] = None, topics: Optional[str] = None) -> Optional[Dict]:
        """Get financial news"""
        params = {}
        if symbol:
            params["symbol"] = symbol
        if topics:
            params["topics"] = topics
        return self.get("/market/news", params)
    
    def get_sector_performance(self) -> Optional[Dict]:
        """Get sector performance"""
        return self.get("/market/sectors")
    
    # Stock universe endpoints
    def get_stock_universe(self) -> Optional[Dict]:
        """Get approved stock universe"""
        return self.get("/stocks/universe")
    
    def validate_stocks(self, symbols: List[str]) -> Optional[Dict]:
        """Validate stock symbols"""
        return self.post("/stocks/validate", symbols)
    
    def get_stocks_by_sector(self, sector: str) -> Optional[Dict]:
        """Get stocks by sector"""
        return self.get(f"/stocks/sector/{sector}")
    
    # Text-to-SQL endpoints
    def execute_natural_language_query(self, query: str, user_id: Optional[int] = None, limit: int = 100) -> Optional[Dict]:
        """Execute natural language database query"""
        params = {"query": query, "limit": limit}
        if user_id:
            params["user_id"] = user_id
        return self.post("/sql/query", params=params)
    
    def convert_to_sql(self, query: str, user_id: Optional[int] = None) -> Optional[Dict]:
        """Convert natural language to SQL"""
        params = {"query": query}
        if user_id:
            params["user_id"] = user_id
        return self.post("/sql/convert", params=params)
    
    def get_query_suggestions(self, user_id: Optional[int] = None) -> Optional[Dict]:
        """Get query suggestions"""
        params = {"user_id": user_id} if user_id else None
        return self.get("/sql/suggestions", params)
    
    # LLM management endpoints
    def update_llm_config(self, config: Dict[str, Any]) -> Optional[Dict]:
        """Update LLM configuration"""
        return self.post("/llm/config", config)
    
    def get_llm_info(self) -> Optional[Dict]:
        """Get LLM information"""
        return self.get("/llm/info")
    
    # Analytics endpoints
    def get_memory_stats(self, user_id: Optional[int] = None) -> Optional[Dict]:
        """Get memory statistics"""
        params = {"user_id": user_id} if user_id else None
        return self.get("/analytics/memory-stats", params)
    
    def get_ml_model_info(self) -> Optional[Dict]:
        """Get ML model information"""
        return self.get("/analytics/ml-models")
    
    # User management endpoints
    def create_user(self, user_data: Dict[str, Any]) -> Optional[Dict]:
        """Create new user"""
        return self.post("/users", user_data)
    
    def get_user(self, user_id: int) -> Optional[Dict]:
        """Get user by ID"""
        return self.get(f"/users/{user_id}")
    
    # Health check
    def health_check(self) -> Optional[Dict]:
        """Check system health"""
        return self.get("/health")
