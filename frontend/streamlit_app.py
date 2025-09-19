"""
Streamlit Frontend for Financial Advisor Agentic System
"""
import streamlit as st
import requests
import json
import pandas as pd
from datetime import datetime
from typing import Dict, List, Optional, Any
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from components.auth_component import AuthComponent
from components.agentic_chatbot_component import AgenticChatbotComponent
from components.advanced_dashboard_component import AdvancedDashboardComponent
from components.agent_insights_component import AgentInsightsComponent
from utils.api_client import APIClient
from utils.session_state import SessionStateManager
from config.settings import FRONTEND_CONFIG

# Configure Streamlit page
st.set_page_config(
    page_title="AI Financial Advisor",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize components
@st.cache_resource
def initialize_components():
    """Initialize all components"""
    api_client = APIClient(base_url=FRONTEND_CONFIG["api_base_url"])
    session_manager = SessionStateManager()
    
    auth_component = AuthComponent(api_client)
    chatbot_component = AgenticChatbotComponent(api_client)
    dashboard_component = AdvancedDashboardComponent(api_client)
    insights_component = AgentInsightsComponent(api_client)
    
    return {
        "api_client": api_client,
        "session_manager": session_manager,
        "auth": auth_component,
        "chatbot": chatbot_component,
        "dashboard": dashboard_component,
        "insights": insights_component
    }

def main():
    """Main Streamlit application"""
    
    # Initialize components
    components = initialize_components()
    api_client = components["api_client"]
    session_manager = components["session_manager"]
    
    # Initialize session state
    session_manager.initialize_session_state()
    
    # Custom CSS
    st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    
    .agent-status {
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    
    .agent-thinking {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
    }
    
    .agent-confident {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
    }
    
    .agent-uncertain {
        background-color: #f8d7da;
        border: 1px solid #f5c6cb;
    }
    
    .tool-usage {
        background-color: #e2e3e5;
        padding: 0.5rem;
        border-radius: 0.25rem;
        margin: 0.25rem 0;
        font-size: 0.9rem;
    }
    
    .workflow-step {
        background-color: #f8f9fa;
        border-left: 4px solid #007bff;
        padding: 1rem;
        margin: 0.5rem 0;
    }
    
    .recommendation-card {
        background-color: #ffffff;
        border: 1px solid #dee2e6;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 0.5rem 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    </style>
    """, unsafe_allow_html=True)
    
    # Header
    st.markdown('<h1 class="main-header">🤖 AI Financial Advisor</h1>', unsafe_allow_html=True)
    st.markdown("**Autonomous AI-powered financial guidance with advanced reasoning and real-time market insights**")
    
    # Sidebar navigation
    with st.sidebar:
        st.image("https://via.placeholder.com/200x100/1f77b4/ffffff?text=AI+Advisor", width=200)
        
        # Navigation
        page = st.selectbox(
            "Navigate to:",
            ["🏠 Home", "💬 AI Chat", "📊 Dashboard", "🧠 Agent Insights", "⚙️ Settings"],
            key="navigation"
        )
        
        # System status
        st.markdown("---")
        st.subheader("System Status")
        
        # Health check
        try:
            health = api_client.get("/health")
            if health and health.get("status") == "healthy":
                st.success("🟢 System Online")
                st.write(f"**Database**: {'✅' if health.get('database') else '❌'}")
                st.write(f"**Vector Store**: {'✅' if health.get('vector_store') else '❌'}")
                st.write(f"**LLM Service**: {'✅' if health.get('llm_service') else '❌'}")
            else:
                st.error("🔴 System Issues")
        except:
            st.error("🔴 Cannot Connect")
        
        # User info
        if st.session_state.get("user_id"):
            st.markdown("---")
            st.subheader("User Profile")
            st.write(f"**User ID**: {st.session_state.user_id}")
            
            # Quick stats
            try:
                context = api_client.get(f"/agent/context/{st.session_state.user_id}")
                if context:
                    st.write(f"**Preferences**: {len(context.get('preferences', {}))}")
                    st.write(f"**Insights**: {len(context.get('insights', {}))}")
            except:
                pass
    
    # Main content based on navigation
    if page == "🏠 Home":
        show_home_page(components)
    elif page == "💬 AI Chat":
        show_chat_page(components)
    elif page == "📊 Dashboard":
        show_dashboard_page(components)
    elif page == "🧠 Agent Insights":
        show_insights_page(components)
    elif page == "⚙️ Settings":
        show_settings_page(components)

def show_home_page(components):
    """Show home page with overview"""
    
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        st.markdown("""
        ### Welcome to Your AI Financial Advisor
        
        This advanced AI system uses autonomous reasoning to provide personalized financial guidance:
        
        **🤖 Autonomous Agent**
        - Multi-step planning and reasoning
        - Self-reflection and improvement
        - Dynamic tool selection
        
        **📊 Real-time Market Data**
        - Live stock prices and news
        - Sector performance analysis
        - Technical indicators
        
        **🧠 Personalized Intelligence**
        - Learns your preferences
        - Remembers past conversations
        - Adapts recommendations
        
        **🔒 Safe & Compliant**
        - Approved stock universe
        - Risk validation
        - Transparent reasoning
        """)
        
        # Quick actions
        st.markdown("### Quick Actions")
        
        col_a, col_b = st.columns(2)
        
        with col_a:
            if st.button("💬 Start AI Chat", use_container_width=True):
                st.session_state.navigation = "💬 AI Chat"
                st.rerun()
                
            if st.button("📊 View Dashboard", use_container_width=True):
                st.session_state.navigation = "📊 Dashboard"
                st.rerun()
        
        with col_b:
            if st.button("🧠 Agent Insights", use_container_width=True):
                st.session_state.navigation = "🧠 Agent Insights"
                st.rerun()
                
            if st.button("⚙️ Settings", use_container_width=True):
                st.session_state.navigation = "⚙️ Settings"
                st.rerun()
    
    # Recent activity
    st.markdown("---")
    st.subheader("Recent Activity")
    
    # Sample recent activity (in real app, fetch from API)
    activity_data = [
        {"time": "2 minutes ago", "action": "Asked about portfolio diversification", "confidence": 0.92},
        {"time": "15 minutes ago", "action": "Analyzed AAPL stock performance", "confidence": 0.88},
        {"time": "1 hour ago", "action": "Generated retirement planning advice", "confidence": 0.95},
    ]
    
    for activity in activity_data:
        with st.container():
            col1, col2, col3 = st.columns([3, 2, 1])
            with col1:
                st.write(activity["action"])
            with col2:
                st.write(activity["time"])
            with col3:
                confidence_color = "green" if activity["confidence"] > 0.9 else "orange" if activity["confidence"] > 0.8 else "red"
                st.markdown(f"<span style='color: {confidence_color}'>●</span> {activity['confidence']:.0%}", unsafe_allow_html=True)

def show_chat_page(components):
    """Show AI chat interface"""
    chatbot = components["chatbot"]
    chatbot.render()

def show_dashboard_page(components):
    """Show advanced dashboard"""
    dashboard = components["dashboard"]
    dashboard.render()

def show_insights_page(components):
    """Show agent insights"""
    insights = components["insights"]
    insights.render()

def show_settings_page(components):
    """Show settings page"""
    api_client = components["api_client"]
    
    st.header("⚙️ System Settings")
    
    # User settings
    st.subheader("User Profile")
    
    col1, col2 = st.columns(2)
    
    with col1:
        user_id = st.number_input("User ID", value=st.session_state.get("user_id", 1), min_value=1)
        risk_tolerance = st.selectbox("Risk Tolerance", ["conservative", "moderate", "aggressive"])
        investment_experience = st.selectbox("Investment Experience", ["beginner", "intermediate", "advanced"])
    
    with col2:
        age = st.number_input("Age", value=35, min_value=18, max_value=100)
        income = st.number_input("Annual Income ($)", value=75000, min_value=0)
        
    if st.button("Update Profile"):
        st.session_state.user_id = user_id
        st.success("Profile updated!")
    
    st.markdown("---")
    
    # LLM settings
    st.subheader("AI Model Configuration")
    
    try:
        llm_info = api_client.get("/llm/info")
        if llm_info:
            st.write(f"**Current Model**: {llm_info.get('current_model', 'Unknown')}")
            st.write(f"**Device**: {llm_info.get('device', 'Unknown')}")
            st.write(f"**FinBERT Available**: {'✅' if llm_info.get('finbert_available') else '❌'}")
            
            # Model parameters
            config = llm_info.get('config', {})
            
            col1, col2 = st.columns(2)
            with col1:
                temperature = st.slider("Temperature", 0.0, 2.0, config.get('temperature', 0.7), 0.1)
                top_p = st.slider("Top P", 0.0, 1.0, config.get('top_p', 0.9), 0.05)
            
            with col2:
                top_k = st.slider("Top K", 1, 100, config.get('top_k', 50), 1)
                max_tokens = st.slider("Max Tokens", 50, 2048, config.get('max_tokens', 512), 50)
            
            if st.button("Update Model Config"):
                try:
                    update_data = {
                        "temperature": temperature,
                        "top_p": top_p,
                        "top_k": top_k,
                        "max_tokens": max_tokens
                    }
                    result = api_client.post("/llm/config", update_data)
                    if result:
                        st.success("Model configuration updated!")
                    else:
                        st.error("Failed to update configuration")
                except Exception as e:
                    st.error(f"Error updating configuration: {e}")
    except:
        st.error("Could not load LLM information")
    
    st.markdown("---")
    
    # Stock universe settings
    st.subheader("Stock Universe")
    
    try:
        universe = api_client.get("/stocks/universe")
        if universe:
            st.write(f"**Total Approved Stocks**: {universe.get('total_count', 0)}")
            st.write(f"**Last Updated**: {universe.get('last_updated', 'Unknown')}")
            
            # Show sectors
            sectors = universe.get('sectors', {})
            if sectors:
                st.write("**Sectors**:")
                for sector, stocks in sectors.items():
                    st.write(f"- {sector}: {len(stocks)} stocks")
    except:
        st.error("Could not load stock universe information")
    
    st.markdown("---")
    
    # System actions
    st.subheader("System Actions")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("Clear Agent Memory", type="secondary"):
            if st.session_state.get("user_id"):
                # In a real implementation, add an API endpoint to clear memory
                st.warning("Memory clearing not implemented yet")
            else:
                st.error("Please set a user ID first")
    
    with col2:
        if st.button("Reset Session", type="secondary"):
            for key in list(st.session_state.keys()):
                if key not in ["navigation"]:  # Keep navigation state
                    del st.session_state[key]
            st.success("Session reset!")
            st.rerun()
    
    with col3:
        if st.button("Export Data", type="secondary"):
            st.info("Data export feature coming soon")

if __name__ == "__main__":
    main()
