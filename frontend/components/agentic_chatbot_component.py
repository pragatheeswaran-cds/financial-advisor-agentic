"""
Agentic Chatbot Component with Real-time Agent Reasoning Display
"""
import streamlit as st
import time
from typing import Dict, List, Optional, Any
from datetime import datetime
import json

from ..utils.api_client import APIClient
from ..utils.session_state import SessionStateManager
from ..config.settings import FRONTEND_CONFIG


class AgenticChatbotComponent:
    """Advanced chatbot component with agent workflow visualization"""
    
    def __init__(self, api_client: APIClient):
        self.api_client = api_client
        self.session_manager = SessionStateManager()
        self.config = FRONTEND_CONFIG
    
    def render(self):
        """Render the agentic chatbot interface"""
        st.header("💬 AI Financial Advisor Chat")
        st.markdown("**Autonomous AI agent with multi-step reasoning and real-time workflow visualization**")
        
        # Chat interface layout
        col1, col2 = st.columns([2, 1])
        
        with col1:
            self._render_chat_interface()
        
        with col2:
            self._render_agent_status_panel()
    
    def _render_chat_interface(self):
        """Render the main chat interface"""
        
        # Chat history container
        chat_container = st.container()
        
        with chat_container:
            st.subheader("Conversation")
            
            # Display chat history
            chat_history = self.session_manager.get_chat_history()
            
            if not chat_history:
                st.info("👋 Hello! I'm your AI Financial Advisor. I can help you with investment advice, portfolio analysis, market insights, and financial planning. What would you like to discuss?")
            else:
                for message in chat_history:
                    self._render_chat_message(message)
        
        # Chat input
        st.markdown("---")
        
        # Quick action buttons
        st.subheader("Quick Actions")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            if st.button("📊 Portfolio Analysis", use_container_width=True):
                self._send_message("Analyze my current portfolio and provide insights on diversification and performance.")
        
        with col2:
            if st.button("📈 Market Outlook", use_container_width=True):
                self._send_message("What's the current market outlook and which sectors look promising?")
        
        with col3:
            if st.button("🎯 Goal Planning", use_container_width=True):
                self._send_message("Help me create a financial plan to achieve my investment goals.")
        
        with col4:
            if st.button("🔍 Stock Research", use_container_width=True):
                self._send_message("I want to research some stocks. Can you help me analyze potential investments?")
        
        # Main chat input
        user_input = st.chat_input(
            placeholder=self.config["chat_input_placeholder"],
            key="main_chat_input"
        )
        
        if user_input:
            self._send_message(user_input)
    
    def _render_chat_message(self, message: Dict[str, Any]):
        """Render a single chat message"""
        role = message["role"]
        content = message["content"]
        timestamp = message["timestamp"]
        metadata = message.get("metadata", {})
        
        if role == "user":
            with st.chat_message("user"):
                st.write(content)
                st.caption(f"🕐 {timestamp.strftime('%H:%M:%S')}")
        
        elif role == "assistant":
            with st.chat_message("assistant"):
                # Agent response with confidence indicator
                confidence = metadata.get("confidence", 0.0)
                self._render_confidence_indicator(confidence)
                
                st.write(content)
                
                # Show tools used
                tools_used = metadata.get("tools_used", [])
                if tools_used and self.config["show_tool_usage"]:
                    with st.expander("🔧 Tools Used", expanded=False):
                        for tool in tools_used:
                            st.markdown(f"<div class='tool-usage'>🛠️ {tool}</div>", unsafe_allow_html=True)
                
                # Show recommendations
                recommendations = metadata.get("recommendations", [])
                if recommendations:
                    with st.expander("💡 Recommendations", expanded=True):
                        for i, rec in enumerate(recommendations, 1):
                            self._render_recommendation_card(rec, i)
                
                # Show workflow trace
                workflow_trace = metadata.get("workflow_trace", {})
                if workflow_trace and self.config["show_workflow_trace"]:
                    with st.expander("🧠 Agent Reasoning Process", expanded=False):
                        self._render_workflow_trace(workflow_trace)
                
                st.caption(f"🕐 {timestamp.strftime('%H:%M:%S')} | Confidence: {confidence:.0%}")
    
    def _render_confidence_indicator(self, confidence: float):
        """Render confidence indicator"""
        if confidence >= self.config["confidence_thresholds"]["high"]:
            st.markdown(f"<div class='confidence-high'>🟢 High Confidence ({confidence:.0%})</div>", unsafe_allow_html=True)
        elif confidence >= self.config["confidence_thresholds"]["medium"]:
            st.markdown(f"<div class='confidence-medium'>🟡 Medium Confidence ({confidence:.0%})</div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<div class='confidence-low'>🔴 Low Confidence ({confidence:.0%})</div>", unsafe_allow_html=True)
    
    def _render_recommendation_card(self, recommendation: Dict[str, Any], index: int):
        """Render a recommendation card"""
        action = recommendation.get("action", "No action specified")
        rationale = recommendation.get("rationale", "No rationale provided")
        priority = recommendation.get("priority", "medium")
        timeline = recommendation.get("timeline", "No timeline specified")
        risk_level = recommendation.get("risk_level", "medium")
        
        # Priority color
        priority_colors = {"high": "#dc3545", "medium": "#ffc107", "low": "#28a745"}
        priority_color = priority_colors.get(priority, "#6c757d")
        
        st.markdown(f"""
        <div class='recommendation-card'>
            <h4 style='color: {priority_color}'>💡 Recommendation {index}</h4>
            <p><strong>Action:</strong> {action}</p>
            <p><strong>Rationale:</strong> {rationale}</p>
            <p><strong>Priority:</strong> <span style='color: {priority_color}'>{priority.title()}</span></p>
            <p><strong>Timeline:</strong> {timeline}</p>
            <p><strong>Risk Level:</strong> {risk_level.title()}</p>
        </div>
        """, unsafe_allow_html=True)
    
    def _render_workflow_trace(self, workflow_trace: Dict[str, Any]):
        """Render agent workflow trace"""
        st.markdown("<div class='workflow-timeline'>", unsafe_allow_html=True)
        
        steps = [
            ("goal_understanding", "🎯 Goal Understanding"),
            ("plan", "📋 Planning"),
            ("analysis", "🔍 Analysis"),
            ("validation", "✅ Validation"),
            ("reflection", "🤔 Self-Reflection")
        ]
        
        for step_key, step_name in steps:
            step_data = workflow_trace.get(step_key, {})
            if step_data:
                st.markdown(f"""
                <div class='workflow-step'>
                    <div class='workflow-step-marker workflow-step-completed'></div>
                    <h5>{step_name}</h5>
                    <p>{json.dumps(step_data, indent=2) if isinstance(step_data, dict) else str(step_data)}</p>
                </div>
                """, unsafe_allow_html=True)
        
        st.markdown("</div>", unsafe_allow_html=True)
    
    def _render_agent_status_panel(self):
        """Render agent status and insights panel"""
        st.subheader("🤖 Agent Status")
        
        # Current session info
        session_info = self.session_manager.get_session_info()
        
        st.markdown(f"""
        <div class='sidebar-metric'>
            <strong>Session ID:</strong><br>
            <small>{session_info.get('session_id', 'N/A')[:8]}...</small>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown(f"""
        <div class='sidebar-metric'>
            <strong>Messages:</strong> {session_info.get('chat_messages', 0)}<br>
            <strong>Recommendations:</strong> {'✅' if session_info.get('has_recommendations') else '❌'}<br>
            <strong>Workflow Trace:</strong> {'✅' if session_info.get('has_workflow_trace') else '❌'}
        </div>
        """, unsafe_allow_html=True)
        
        # Agent capabilities
        st.markdown("---")
        st.subheader("🧠 Agent Capabilities")
        
        capabilities = [
            "🎯 Autonomous goal understanding",
            "📋 Multi-step planning",
            "🔍 Information gathering",
            "📊 Data analysis",
            "💡 Recommendation generation",
            "✅ Safety validation",
            "🤔 Self-reflection",
            "📚 Continuous learning"
        ]
        
        for capability in capabilities:
            st.markdown(f"<div class='sidebar-metric'>{capability}</div>", unsafe_allow_html=True)
        
        # Current recommendations
        recommendations = self.session_manager.get_recommendations()
        if recommendations:
            st.markdown("---")
            st.subheader("💡 Current Recommendations")
            
            for i, rec in enumerate(recommendations[:3], 1):  # Show top 3
                priority = rec.get("priority", "medium")
                action = rec.get("action", "No action")[:50] + "..." if len(rec.get("action", "")) > 50 else rec.get("action", "No action")
                
                priority_emoji = {"high": "🔴", "medium": "🟡", "low": "🟢"}.get(priority, "⚪")
                
                st.markdown(f"""
                <div class='sidebar-metric'>
                    {priority_emoji} <strong>Rec {i}:</strong><br>
                    <small>{action}</small>
                </div>
                """, unsafe_allow_html=True)
        
        # Agent memory insights
        if st.session_state.get("user_id"):
            st.markdown("---")
            st.subheader("🧠 Memory Insights")
            
            try:
                context = self.api_client.get_user_context(st.session_state.user_id)
                if context:
                    preferences_count = len(context.get("preferences", {}))
                    patterns_count = len(context.get("patterns", {}))
                    insights_count = len(context.get("insights", {}))
                    
                    st.markdown(f"""
                    <div class='sidebar-metric'>
                        <strong>Learned Preferences:</strong> {preferences_count}<br>
                        <strong>Behavioral Patterns:</strong> {patterns_count}<br>
                        <strong>Generated Insights:</strong> {insights_count}
                    </div>
                    """, unsafe_allow_html=True)
            except:
                st.markdown("<div class='sidebar-metric'>Memory data unavailable</div>", unsafe_allow_html=True)
        
        # Clear chat button
        st.markdown("---")
        if st.button("🗑️ Clear Chat", use_container_width=True):
            self.session_manager.clear_chat_history()
            st.rerun()
    
    def _send_message(self, message: str):
        """Send message to the agent and handle response"""
        if not message.strip():
            return
        
        # Add user message to chat history
        self.session_manager.add_chat_message("user", message)
        
        # Show processing indicator
        with st.spinner("🤖 Agent is thinking..."):
            # Get user context
            user_id = st.session_state.get("user_id", 1)
            session_id = st.session_state.get("session_id")
            user_context = self.session_manager.get_user_context()
            
            # Send to agent
            try:
                response = self.api_client.chat_with_agent(
                    message=message,
                    user_id=user_id,
                    session_id=session_id,
                    context=user_context
                )
                
                if response:
                    # Add agent response to chat history
                    metadata = {
                        "confidence": response.get("confidence", 0.0),
                        "tools_used": response.get("tools_used", []),
                        "recommendations": response.get("recommendations", []),
                        "workflow_trace": response.get("workflow_trace", {})
                    }
                    
                    self.session_manager.add_chat_message(
                        "assistant", 
                        response["response"], 
                        metadata
                    )
                    
                    # Update session state
                    if response.get("recommendations"):
                        self.session_manager.update_recommendations(response["recommendations"])
                    
                    if response.get("workflow_trace"):
                        self.session_manager.update_agent_workflow_trace(response["workflow_trace"])
                    
                else:
                    st.error("Failed to get response from agent")
                    
            except Exception as e:
                st.error(f"Error communicating with agent: {e}")
                self.session_manager.add_chat_message(
                    "assistant", 
                    "I apologize, but I encountered an error while processing your request. Please try again.",
                    {"confidence": 0.0, "error": str(e)}
                )
        
        # Rerun to update the chat display
        st.rerun()
