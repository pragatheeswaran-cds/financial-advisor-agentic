"""
Session State Management for Streamlit Frontend
"""
import streamlit as st
from typing import Dict, Any, Optional
from datetime import datetime
import uuid


class SessionStateManager:
    """Manages Streamlit session state for the application"""
    
    def __init__(self):
        self.default_values = {
            "user_id": 1,
            "session_id": None,
            "chat_history": [],
            "agent_workflow_trace": {},
            "current_recommendations": [],
            "user_context": {},
            "selected_stocks": [],
            "dashboard_data": {},
            "agent_insights": {},
            "last_activity": None,
            "navigation": "🏠 Home"
        }
    
    def initialize_session_state(self):
        """Initialize session state with default values"""
        for key, default_value in self.default_values.items():
            if key not in st.session_state:
                if key == "session_id":
                    st.session_state[key] = str(uuid.uuid4())
                else:
                    st.session_state[key] = default_value
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get value from session state"""
        return st.session_state.get(key, default)
    
    def set(self, key: str, value: Any):
        """Set value in session state"""
        st.session_state[key] = value
        st.session_state["last_activity"] = datetime.now()
    
    def update(self, updates: Dict[str, Any]):
        """Update multiple values in session state"""
        for key, value in updates.items():
            st.session_state[key] = value
        st.session_state["last_activity"] = datetime.now()
    
    def clear(self, keys: Optional[list] = None):
        """Clear specific keys or all session state"""
        if keys:
            for key in keys:
                if key in st.session_state:
                    del st.session_state[key]
        else:
            # Clear all except navigation
            keys_to_keep = ["navigation"]
            for key in list(st.session_state.keys()):
                if key not in keys_to_keep:
                    del st.session_state[key]
            self.initialize_session_state()
    
    def add_chat_message(self, role: str, content: str, metadata: Optional[Dict] = None):
        """Add message to chat history"""
        message = {
            "role": role,
            "content": content,
            "timestamp": datetime.now(),
            "metadata": metadata or {}
        }
        
        if "chat_history" not in st.session_state:
            st.session_state["chat_history"] = []
        
        st.session_state["chat_history"].append(message)
        st.session_state["last_activity"] = datetime.now()
    
    def get_chat_history(self, limit: Optional[int] = None) -> list:
        """Get chat history with optional limit"""
        history = st.session_state.get("chat_history", [])
        if limit:
            return history[-limit:]
        return history
    
    def clear_chat_history(self):
        """Clear chat history"""
        st.session_state["chat_history"] = []
    
    def update_agent_workflow_trace(self, trace: Dict[str, Any]):
        """Update agent workflow trace"""
        st.session_state["agent_workflow_trace"] = trace
        st.session_state["last_activity"] = datetime.now()
    
    def get_agent_workflow_trace(self) -> Dict[str, Any]:
        """Get agent workflow trace"""
        return st.session_state.get("agent_workflow_trace", {})
    
    def update_recommendations(self, recommendations: list):
        """Update current recommendations"""
        st.session_state["current_recommendations"] = recommendations
        st.session_state["last_activity"] = datetime.now()
    
    def get_recommendations(self) -> list:
        """Get current recommendations"""
        return st.session_state.get("current_recommendations", [])
    
    def update_user_context(self, context: Dict[str, Any]):
        """Update user context"""
        st.session_state["user_context"] = context
        st.session_state["last_activity"] = datetime.now()
    
    def get_user_context(self) -> Dict[str, Any]:
        """Get user context"""
        return st.session_state.get("user_context", {})
    
    def add_selected_stock(self, symbol: str):
        """Add stock to selected stocks"""
        if "selected_stocks" not in st.session_state:
            st.session_state["selected_stocks"] = []
        
        if symbol not in st.session_state["selected_stocks"]:
            st.session_state["selected_stocks"].append(symbol)
            st.session_state["last_activity"] = datetime.now()
    
    def remove_selected_stock(self, symbol: str):
        """Remove stock from selected stocks"""
        if "selected_stocks" in st.session_state and symbol in st.session_state["selected_stocks"]:
            st.session_state["selected_stocks"].remove(symbol)
            st.session_state["last_activity"] = datetime.now()
    
    def get_selected_stocks(self) -> list:
        """Get selected stocks"""
        return st.session_state.get("selected_stocks", [])
    
    def clear_selected_stocks(self):
        """Clear selected stocks"""
        st.session_state["selected_stocks"] = []
    
    def update_dashboard_data(self, data: Dict[str, Any]):
        """Update dashboard data"""
        if "dashboard_data" not in st.session_state:
            st.session_state["dashboard_data"] = {}
        
        st.session_state["dashboard_data"].update(data)
        st.session_state["last_activity"] = datetime.now()
    
    def get_dashboard_data(self, key: Optional[str] = None) -> Any:
        """Get dashboard data"""
        dashboard_data = st.session_state.get("dashboard_data", {})
        if key:
            return dashboard_data.get(key)
        return dashboard_data
    
    def update_agent_insights(self, insights: Dict[str, Any]):
        """Update agent insights"""
        st.session_state["agent_insights"] = insights
        st.session_state["last_activity"] = datetime.now()
    
    def get_agent_insights(self) -> Dict[str, Any]:
        """Get agent insights"""
        return st.session_state.get("agent_insights", {})
    
    def get_session_info(self) -> Dict[str, Any]:
        """Get session information"""
        return {
            "user_id": st.session_state.get("user_id"),
            "session_id": st.session_state.get("session_id"),
            "last_activity": st.session_state.get("last_activity"),
            "chat_messages": len(st.session_state.get("chat_history", [])),
            "selected_stocks": len(st.session_state.get("selected_stocks", [])),
            "has_recommendations": len(st.session_state.get("current_recommendations", [])) > 0,
            "has_workflow_trace": bool(st.session_state.get("agent_workflow_trace", {}))
        }
    
    def is_session_active(self) -> bool:
        """Check if session is active (has recent activity)"""
        last_activity = st.session_state.get("last_activity")
        if not last_activity:
            return False
        
        # Consider session active if last activity was within 1 hour
        time_diff = datetime.now() - last_activity
        return time_diff.total_seconds() < 3600  # 1 hour
    
    def get_session_duration(self) -> Optional[float]:
        """Get session duration in minutes"""
        last_activity = st.session_state.get("last_activity")
        if not last_activity:
            return None
        
        time_diff = datetime.now() - last_activity
        return time_diff.total_seconds() / 60  # Convert to minutes
