"""
Authentication Component for the Financial Advisor Frontend
"""
import streamlit as st
from typing import Dict, Optional, Any
from ..utils.api_client import APIClient


class AuthComponent:
    """Simple authentication component"""
    
    def __init__(self, api_client: APIClient):
        self.api_client = api_client
    
    def render(self):
        """Render authentication interface"""
        st.header("🔐 User Authentication")
        
        # For demo purposes, we'll use a simple user selection
        # In production, this would be proper authentication
        
        col1, col2, col3 = st.columns([1, 2, 1])
        
        with col2:
            st.subheader("Select User Profile")
            
            # Demo user profiles
            user_profiles = {
                1: {
                    "name": "John Doe",
                    "age": 35,
                    "income": 75000,
                    "risk_tolerance": "moderate",
                    "experience": "intermediate"
                },
                2: {
                    "name": "Jane Smith", 
                    "age": 42,
                    "income": 120000,
                    "risk_tolerance": "aggressive",
                    "experience": "advanced"
                },
                3: {
                    "name": "Bob Johnson",
                    "age": 28,
                    "income": 45000,
                    "risk_tolerance": "conservative", 
                    "experience": "beginner"
                }
            }
            
            selected_user = st.selectbox(
                "Choose a user profile:",
                options=list(user_profiles.keys()),
                format_func=lambda x: f"{user_profiles[x]['name']} - {user_profiles[x]['risk_tolerance'].title()} Risk"
            )
            
            if selected_user:
                profile = user_profiles[selected_user]
                
                # Display profile info
                st.info(f"""
                **Profile Details:**
                - Name: {profile['name']}
                - Age: {profile['age']}
                - Income: ${profile['income']:,}
                - Risk Tolerance: {profile['risk_tolerance'].title()}
                - Experience: {profile['experience'].title()}
                """)
                
                if st.button("Login as this user", use_container_width=True):
                    # Set user in session state
                    st.session_state.user_id = selected_user
                    st.session_state.user_profile = profile
                    st.success(f"Logged in as {profile['name']}")
                    st.rerun()
    
    def is_authenticated(self) -> bool:
        """Check if user is authenticated"""
        return st.session_state.get("user_id") is not None
    
    def get_current_user(self) -> Optional[Dict[str, Any]]:
        """Get current user profile"""
        return st.session_state.get("user_profile")
    
    def logout(self):
        """Logout current user"""
        if "user_id" in st.session_state:
            del st.session_state["user_id"]
        if "user_profile" in st.session_state:
            del st.session_state["user_profile"]
        st.rerun()
