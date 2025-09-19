"""
Frontend Configuration Settings
"""
import os
from typing import Dict, Any

# Frontend configuration
FRONTEND_CONFIG: Dict[str, Any] = {
    # API Configuration
    "api_base_url": os.getenv("API_BASE_URL", "http://localhost:8000"),
    "api_timeout": int(os.getenv("API_TIMEOUT", "30")),
    
    # UI Configuration
    "page_title": "AI Financial Advisor",
    "page_icon": "🤖",
    "layout": "wide",
    "sidebar_state": "expanded",
    
    # Chat Configuration
    "max_chat_history": int(os.getenv("MAX_CHAT_HISTORY", "100")),
    "chat_input_placeholder": "Ask me anything about your finances...",
    "typing_delay": float(os.getenv("TYPING_DELAY", "0.05")),
    
    # Dashboard Configuration
    "refresh_interval": int(os.getenv("DASHBOARD_REFRESH_INTERVAL", "300")),  # 5 minutes
    "max_stocks_display": int(os.getenv("MAX_STOCKS_DISPLAY", "20")),
    "chart_height": int(os.getenv("CHART_HEIGHT", "400")),
    
    # Agent Configuration
    "show_workflow_trace": os.getenv("SHOW_WORKFLOW_TRACE", "true").lower() == "true",
    "show_tool_usage": os.getenv("SHOW_TOOL_USAGE", "true").lower() == "true",
    "show_confidence_scores": os.getenv("SHOW_CONFIDENCE_SCORES", "true").lower() == "true",
    
    # Colors and Styling
    "colors": {
        "primary": "#1f77b4",
        "secondary": "#ff7f0e",
        "success": "#2ca02c",
        "warning": "#ff7f0e",
        "danger": "#d62728",
        "info": "#17a2b8",
        "light": "#f8f9fa",
        "dark": "#343a40"
    },
    
    # Agent Status Colors
    "agent_status_colors": {
        "thinking": "#fff3cd",
        "confident": "#d4edda",
        "uncertain": "#f8d7da",
        "processing": "#cce5ff"
    },
    
    # Confidence Thresholds
    "confidence_thresholds": {
        "high": 0.8,
        "medium": 0.6,
        "low": 0.4
    },
    
    # Feature Flags
    "features": {
        "enable_voice_input": os.getenv("ENABLE_VOICE_INPUT", "false").lower() == "true",
        "enable_export": os.getenv("ENABLE_EXPORT", "true").lower() == "true",
        "enable_notifications": os.getenv("ENABLE_NOTIFICATIONS", "true").lower() == "true",
        "enable_dark_mode": os.getenv("ENABLE_DARK_MODE", "false").lower() == "true",
        "enable_advanced_charts": os.getenv("ENABLE_ADVANCED_CHARTS", "true").lower() == "true"
    },
    
    # Default User Settings
    "default_user": {
        "user_id": 1,
        "risk_tolerance": "moderate",
        "investment_experience": "intermediate",
        "age": 35,
        "income": 75000
    },
    
    # Stock Universe Settings
    "stock_settings": {
        "default_data_type": "daily",
        "max_historical_days": 365,
        "default_forecast_days": 30
    },
    
    # ML Model Settings
    "ml_settings": {
        "default_health_score": 85,
        "default_plan_type": "standard",
        "confidence_display_threshold": 0.5
    }
}

# Streamlit page configuration
STREAMLIT_CONFIG = {
    "page_title": FRONTEND_CONFIG["page_title"],
    "page_icon": FRONTEND_CONFIG["page_icon"],
    "layout": FRONTEND_CONFIG["layout"],
    "initial_sidebar_state": FRONTEND_CONFIG["sidebar_state"]
}

# CSS Styles
CUSTOM_CSS = """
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

.agent-processing {
    background-color: #cce5ff;
    border: 1px solid #99d6ff;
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

.metric-card {
    background-color: #f8f9fa;
    border: 1px solid #dee2e6;
    border-radius: 0.5rem;
    padding: 1rem;
    text-align: center;
    margin: 0.5rem 0;
}

.confidence-high {
    color: #28a745;
    font-weight: bold;
}

.confidence-medium {
    color: #ffc107;
    font-weight: bold;
}

.confidence-low {
    color: #dc3545;
    font-weight: bold;
}

.chat-message-user {
    background-color: #e3f2fd;
    border-radius: 1rem;
    padding: 0.75rem;
    margin: 0.5rem 0;
    margin-left: 2rem;
}

.chat-message-assistant {
    background-color: #f5f5f5;
    border-radius: 1rem;
    padding: 0.75rem;
    margin: 0.5rem 0;
    margin-right: 2rem;
}

.stock-card {
    background-color: #ffffff;
    border: 1px solid #dee2e6;
    border-radius: 0.5rem;
    padding: 1rem;
    margin: 0.5rem;
    box-shadow: 0 1px 3px rgba(0,0,0,0.1);
}

.stock-positive {
    border-left: 4px solid #28a745;
}

.stock-negative {
    border-left: 4px solid #dc3545;
}

.stock-neutral {
    border-left: 4px solid #6c757d;
}

.sidebar-metric {
    background-color: #f8f9fa;
    padding: 0.5rem;
    border-radius: 0.25rem;
    margin: 0.25rem 0;
    font-size: 0.9rem;
}

.status-online {
    color: #28a745;
}

.status-offline {
    color: #dc3545;
}

.status-warning {
    color: #ffc107;
}

.loading-spinner {
    display: inline-block;
    width: 20px;
    height: 20px;
    border: 3px solid #f3f3f3;
    border-top: 3px solid #3498db;
    border-radius: 50%;
    animation: spin 1s linear infinite;
}

@keyframes spin {
    0% { transform: rotate(0deg); }
    100% { transform: rotate(360deg); }
}

.insight-card {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    border-radius: 0.5rem;
    padding: 1rem;
    margin: 0.5rem 0;
}

.workflow-timeline {
    position: relative;
    padding-left: 2rem;
}

.workflow-timeline::before {
    content: '';
    position: absolute;
    left: 0.5rem;
    top: 0;
    bottom: 0;
    width: 2px;
    background: #007bff;
}

.workflow-step-marker {
    position: absolute;
    left: 0;
    width: 1rem;
    height: 1rem;
    background: #007bff;
    border-radius: 50%;
    margin-top: 0.5rem;
}

.workflow-step-completed {
    background: #28a745;
}

.workflow-step-current {
    background: #ffc107;
}

.workflow-step-pending {
    background: #6c757d;
}
</style>
"""

# JavaScript for enhanced functionality
CUSTOM_JS = """
<script>
// Auto-scroll chat to bottom
function scrollChatToBottom() {
    const chatContainer = document.querySelector('.chat-container');
    if (chatContainer) {
        chatContainer.scrollTop = chatContainer.scrollHeight;
    }
}

// Typing effect for agent responses
function typeWriter(element, text, speed = 50) {
    let i = 0;
    element.innerHTML = '';
    
    function type() {
        if (i < text.length) {
            element.innerHTML += text.charAt(i);
            i++;
            setTimeout(type, speed);
        }
    }
    
    type();
}

// Highlight code blocks
function highlightCode() {
    const codeBlocks = document.querySelectorAll('pre code');
    codeBlocks.forEach(block => {
        // Simple syntax highlighting could be added here
        block.style.backgroundColor = '#f8f9fa';
        block.style.padding = '1rem';
        block.style.borderRadius = '0.25rem';
    });
}

// Initialize enhancements
document.addEventListener('DOMContentLoaded', function() {
    highlightCode();
    scrollChatToBottom();
});
</script>
"""
