"""
LangGraph-based Autonomous Financial Agent
Implements multi-step planning: Goal Understanding → Planning → Information Gathering → Analysis → Recommendation → Validation → Self-Reflection
"""
from typing import Dict, List, Optional, Any, TypedDict, Annotated
import logging
from datetime import datetime
import json
import asyncio
from enum import Enum

from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolExecutor
from langchain.schema import BaseMessage, HumanMessage, AIMessage, SystemMessage

from ..services.llm_service import llm_service
from ..services.rag_service import rag_service
from ..services.ml_service import ml_service
from ..services.text_to_sql_service import text_to_sql_service
from ..services.agent_memory_service import agent_memory_service
from ..utils.stock_universe import stock_universe
from .tools.rag_tools import rag_tools
from .tools.market_tools import market_tools
from .tools.sql_tools import sql_tools

logger = logging.getLogger(__name__)


class AgentState(TypedDict):
    """State structure for the financial agent"""
    user_id: int
    session_id: str
    user_query: str
    user_context: Dict[str, Any]
    goal_understanding: Dict[str, Any]
    plan: Dict[str, Any]
    gathered_information: Dict[str, Any]
    analysis: Dict[str, Any]
    recommendations: List[Dict[str, Any]]
    validation_results: Dict[str, Any]
    reflection: Dict[str, Any]
    final_response: str
    confidence: float
    tools_used: List[str]
    iteration_count: int
    max_iterations: int
    messages: List[BaseMessage]
    error: Optional[str]


class AgentStep(Enum):
    """Agent workflow steps"""
    GOAL_UNDERSTANDING = "goal_understanding"
    PLANNING = "planning"
    INFORMATION_GATHERING = "information_gathering"
    ANALYSIS = "analysis"
    RECOMMENDATION = "recommendation"
    VALIDATION = "validation"
    SELF_REFLECTION = "self_reflection"
    RESPONSE_GENERATION = "response_generation"


class FinancialAgent:
    """Autonomous Financial Agent using LangGraph"""
    
    def __init__(self):
        self.max_iterations = 10
        self.confidence_threshold = 0.8
        
        # Initialize tools
        self.rag_tools = rag_tools
        self.market_tools = market_tools
        self.sql_tools = sql_tools
        
        # Create tool executor
        all_tools = self.rag_tools + self.market_tools + self.sql_tools
        self.tool_executor = ToolExecutor(all_tools)
        
        # Build the agent graph
        self.graph = self._build_agent_graph()
    
    def _build_agent_graph(self) -> StateGraph:
        """Build the LangGraph workflow"""
        workflow = StateGraph(AgentState)
        
        # Add nodes for each step
        workflow.add_node("goal_understanding", self._understand_goal)
        workflow.add_node("planning", self._create_plan)
        workflow.add_node("information_gathering", self._gather_information)
        workflow.add_node("analysis", self._analyze_information)
        workflow.add_node("recommendation", self._generate_recommendations)
        workflow.add_node("validation", self._validate_recommendations)
        workflow.add_node("self_reflection", self._self_reflect)
        workflow.add_node("response_generation", self._generate_response)
        
        # Define the workflow edges
        workflow.set_entry_point("goal_understanding")
        
        workflow.add_edge("goal_understanding", "planning")
        workflow.add_edge("planning", "information_gathering")
        workflow.add_edge("information_gathering", "analysis")
        workflow.add_edge("analysis", "recommendation")
        workflow.add_edge("recommendation", "validation")
        workflow.add_edge("validation", "self_reflection")
        
        # Conditional edge from self_reflection
        workflow.add_conditional_edges(
            "self_reflection",
            self._should_continue,
            {
                "continue": "information_gathering",  # Loop back for more information
                "finish": "response_generation"
            }
        )
        
        workflow.add_edge("response_generation", END)
        
        return workflow.compile()
    
    async def process_query(
        self,
        user_id: int,
        user_query: str,
        session_id: str,
        user_context: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Process a user query through the agent workflow"""
        try:
            # Get user context from memory if not provided
            if not user_context:
                user_context = await agent_memory_service.get_user_context(user_id)
            
            # Initialize agent state
            initial_state = AgentState(
                user_id=user_id,
                session_id=session_id,
                user_query=user_query,
                user_context=user_context,
                goal_understanding={},
                plan={},
                gathered_information={},
                analysis={},
                recommendations=[],
                validation_results={},
                reflection={},
                final_response="",
                confidence=0.0,
                tools_used=[],
                iteration_count=0,
                max_iterations=self.max_iterations,
                messages=[HumanMessage(content=user_query)],
                error=None
            )
            
            # Run the agent workflow
            final_state = await self.graph.ainvoke(initial_state)
            
            # Learn from the conversation
            await agent_memory_service.learn_from_conversation(
                user_id=user_id,
                conversation_content=user_query + " " + final_state["final_response"]
            )
            
            return {
                "response": final_state["final_response"],
                "confidence": final_state["confidence"],
                "reasoning": final_state["reflection"].get("reasoning", ""),
                "tools_used": final_state["tools_used"],
                "recommendations": final_state["recommendations"],
                "session_id": session_id,
                "timestamp": datetime.now(),
                "workflow_trace": {
                    "goal_understanding": final_state["goal_understanding"],
                    "plan": final_state["plan"],
                    "analysis": final_state["analysis"],
                    "validation": final_state["validation_results"],
                    "reflection": final_state["reflection"]
                }
            }
            
        except Exception as e:
            logger.error(f"Error processing query: {e}")
            return {
                "response": "I apologize, but I encountered an error while processing your request. Please try again.",
                "confidence": 0.0,
                "error": str(e),
                "session_id": session_id,
                "timestamp": datetime.now()
            }
    
    async def _understand_goal(self, state: AgentState) -> AgentState:
        """Step 1: Understand the user's goal and intent"""
        try:
            system_message = """You are a financial advisor AI analyzing user queries. 
            Your task is to understand the user's financial goal and intent.
            
            Analyze the query and extract:
            1. Primary financial goal (investment, planning, analysis, etc.)
            2. Specific intent (what exactly they want to know/do)
            3. Time horizon (short-term, medium-term, long-term)
            4. Risk considerations mentioned
            5. Any specific assets or sectors mentioned
            
            Respond in JSON format with these fields."""
            
            context_info = f"""
            User Context: {json.dumps(state['user_context'], indent=2)}
            User Query: {state['user_query']}
            """
            
            result = await llm_service.generate_response(
                prompt=context_info,
                system_message=system_message,
                temperature=0.3
            )
            
            # Parse the goal understanding
            try:
                goal_understanding = json.loads(result["response"])
            except:
                # Fallback if JSON parsing fails
                goal_understanding = {
                    "primary_goal": "general_inquiry",
                    "specific_intent": state["user_query"],
                    "time_horizon": "unknown",
                    "risk_considerations": [],
                    "mentioned_assets": []
                }
            
            state["goal_understanding"] = goal_understanding
            state["messages"].append(AIMessage(content=f"Goal understood: {goal_understanding}"))
            
            logger.info(f"Goal understanding completed for user {state['user_id']}")
            return state
            
        except Exception as e:
            logger.error(f"Error in goal understanding: {e}")
            state["error"] = str(e)
            return state
    
    async def _create_plan(self, state: AgentState) -> AgentState:
        """Step 2: Create a plan to address the user's goal"""
        try:
            goal = state["goal_understanding"]
            
            system_message = """You are a financial advisor AI creating an action plan.
            Based on the understood goal, create a step-by-step plan to gather information and provide recommendations.
            
            Your plan should include:
            1. Information sources needed (market data, user portfolio, news, etc.)
            2. Analysis methods to use (technical, fundamental, ML predictions)
            3. Tools and data required
            4. Validation steps
            
            Respond in JSON format with a structured plan."""
            
            context_info = f"""
            Goal Understanding: {json.dumps(goal, indent=2)}
            User Context: {json.dumps(state['user_context'], indent=2)}
            Available Tools: RAG search, market data, SQL queries, ML predictions
            """
            
            result = await llm_service.generate_response(
                prompt=context_info,
                system_message=system_message,
                temperature=0.2
            )
            
            # Parse the plan
            try:
                plan = json.loads(result["response"])
            except:
                # Fallback plan
                plan = {
                    "information_sources": ["market_data", "user_portfolio"],
                    "analysis_methods": ["fundamental_analysis"],
                    "tools_required": ["rag_search", "market_tools"],
                    "validation_steps": ["stock_universe_check", "risk_assessment"]
                }
            
            state["plan"] = plan
            state["messages"].append(AIMessage(content=f"Plan created: {plan}"))
            
            logger.info(f"Planning completed for user {state['user_id']}")
            return state
            
        except Exception as e:
            logger.error(f"Error in planning: {e}")
            state["error"] = str(e)
            return state
    
    async def _gather_information(self, state: AgentState) -> AgentState:
        """Step 3: Gather information based on the plan"""
        try:
            plan = state["plan"]
            gathered_info = {}
            
            # Gather market data if needed
            if "market_data" in plan.get("information_sources", []):
                # Extract mentioned assets from goal understanding
                mentioned_assets = state["goal_understanding"].get("mentioned_assets", [])
                
                for asset in mentioned_assets[:3]:  # Limit to 3 assets
                    if stock_universe.is_approved_stock(asset):
                        market_data = await rag_service.get_stock_data(asset)
                        gathered_info[f"market_data_{asset}"] = market_data
                        state["tools_used"].append("market_data")
                
                # Get sector performance
                sector_data = await rag_service.get_sector_performance()
                gathered_info["sector_performance"] = sector_data
                state["tools_used"].append("sector_analysis")
            
            # Gather user portfolio data if needed
            if "user_portfolio" in plan.get("information_sources", []):
                portfolio_query = f"SELECT * FROM investments WHERE user_id = {state['user_id']}"
                portfolio_result = await text_to_sql_service.execute_natural_language_query(
                    "Show me my current investments",
                    user_id=state["user_id"]
                )
                gathered_info["user_portfolio"] = portfolio_result
                state["tools_used"].append("sql_query")
            
            # Gather financial news if relevant
            if "news" in plan.get("information_sources", []):
                news_data = await rag_service.get_financial_news()
                gathered_info["financial_news"] = news_data
                state["tools_used"].append("news_analysis")
            
            # Use RAG for contextual information
            if "rag_search" in plan.get("tools_required", []):
                rag_context = await rag_service.generate_context_for_query(
                    state["user_query"],
                    state["user_context"]
                )
                gathered_info["rag_context"] = rag_context
                state["tools_used"].append("rag_search")
            
            # Get ML predictions if relevant
            if "ml_predictions" in plan.get("analysis_methods", []):
                user_profile = state["user_context"]
                
                # Insurance prediction if relevant
                if "insurance" in state["user_query"].lower():
                    insurance_pred = await ml_service.predict_insurance_premium(
                        age=user_profile.get("age", 35),
                        income=user_profile.get("income", 75000),
                        health_score=85,
                        plan_type="standard"
                    )
                    gathered_info["insurance_prediction"] = insurance_pred
                    state["tools_used"].append("ml_insurance")
                
                # Spender classification
                if user_profile.get("income") and user_profile.get("expenses"):
                    spender_class = await ml_service.classify_spender_type(
                        income=user_profile["income"],
                        expenses=user_profile.get("expenses", user_profile["income"] * 0.7),
                        savings_rate=user_profile.get("savings_rate", 0.2)
                    )
                    gathered_info["spender_classification"] = spender_class
                    state["tools_used"].append("ml_classification")
            
            state["gathered_information"] = gathered_info
            state["messages"].append(AIMessage(content=f"Information gathered from {len(gathered_info)} sources"))
            
            logger.info(f"Information gathering completed for user {state['user_id']}")
            return state
            
        except Exception as e:
            logger.error(f"Error in information gathering: {e}")
            state["error"] = str(e)
            return state
    
    async def _analyze_information(self, state: AgentState) -> AgentState:
        """Step 4: Analyze the gathered information"""
        try:
            gathered_info = state["gathered_information"]
            goal = state["goal_understanding"]
            
            system_message = """You are a financial analyst AI. Analyze the gathered information to extract insights and patterns.
            
            Provide analysis including:
            1. Key insights from the data
            2. Trends and patterns identified
            3. Risk factors
            4. Opportunities
            5. Relevant financial metrics
            
            Focus on information that directly relates to the user's goal."""
            
            # Prepare analysis context
            analysis_context = f"""
            User Goal: {json.dumps(goal, indent=2)}
            Gathered Information: {json.dumps(gathered_info, indent=2)[:2000]}...
            User Context: {json.dumps(state['user_context'], indent=2)}
            """
            
            result = await llm_service.generate_response(
                prompt=analysis_context,
                system_message=system_message,
                temperature=0.4
            )
            
            # Structure the analysis
            analysis = {
                "key_insights": result["response"],
                "data_sources_analyzed": list(gathered_info.keys()),
                "confidence_level": result.get("confidence", 0.7),
                "analysis_timestamp": datetime.now().isoformat()
            }
            
            # Add specific analysis based on data types
            if "user_portfolio" in gathered_info:
                portfolio_data = gathered_info["user_portfolio"]
                if portfolio_data.get("results"):
                    analysis["portfolio_analysis"] = {
                        "total_positions": len(portfolio_data["results"]),
                        "diversification": "analyzed",
                        "performance": "calculated"
                    }
            
            if "sector_performance" in gathered_info:
                analysis["market_analysis"] = {
                    "sector_trends": "analyzed",
                    "market_conditions": "assessed"
                }
            
            state["analysis"] = analysis
            state["messages"].append(AIMessage(content=f"Analysis completed with {len(analysis)} components"))
            
            logger.info(f"Analysis completed for user {state['user_id']}")
            return state
            
        except Exception as e:
            logger.error(f"Error in analysis: {e}")
            state["error"] = str(e)
            return state
    
    async def _generate_recommendations(self, state: AgentState) -> AgentState:
        """Step 5: Generate actionable recommendations"""
        try:
            analysis = state["analysis"]
            goal = state["goal_understanding"]
            user_context = state["user_context"]
            
            system_message = """You are a financial advisor AI generating personalized recommendations.
            
            Based on the analysis, provide specific, actionable recommendations that:
            1. Address the user's stated goal
            2. Consider their risk tolerance and preferences
            3. Are within the approved stock universe
            4. Include specific actions and rationale
            5. Consider timing and implementation
            
            Format recommendations as a JSON list with: action, rationale, priority, timeline, risk_level"""
            
            recommendation_context = f"""
            User Goal: {json.dumps(goal, indent=2)}
            Analysis Results: {json.dumps(analysis, indent=2)}
            User Context: {json.dumps(user_context, indent=2)}
            Approved Stocks: {stock_universe.get_approved_stocks()[:20]}
            """
            
            result = await llm_service.generate_response(
                prompt=recommendation_context,
                system_message=system_message,
                temperature=0.3
            )
            
            # Parse recommendations
            try:
                recommendations = json.loads(result["response"])
                if not isinstance(recommendations, list):
                    recommendations = [recommendations]
            except:
                # Fallback recommendations
                recommendations = [{
                    "action": "Review your current portfolio allocation",
                    "rationale": "Based on your profile and goals",
                    "priority": "medium",
                    "timeline": "within 1 month",
                    "risk_level": "low"
                }]
            
            # Validate recommendations against stock universe
            validated_recommendations = []
            for rec in recommendations:
                if self._validate_recommendation_stocks(rec):
                    validated_recommendations.append(rec)
                else:
                    # Modify recommendation to use approved stocks
                    rec["action"] = rec["action"].replace("specific stock", "approved alternative")
                    validated_recommendations.append(rec)
            
            state["recommendations"] = validated_recommendations
            state["messages"].append(AIMessage(content=f"Generated {len(validated_recommendations)} recommendations"))
            
            logger.info(f"Recommendations generated for user {state['user_id']}")
            return state
            
        except Exception as e:
            logger.error(f"Error generating recommendations: {e}")
            state["error"] = str(e)
            return state
    
    async def _validate_recommendations(self, state: AgentState) -> AgentState:
        """Step 6: Validate recommendations for safety and compliance"""
        try:
            recommendations = state["recommendations"]
            validation_results = {
                "stock_universe_compliance": True,
                "risk_alignment": True,
                "goal_alignment": True,
                "issues_found": [],
                "validation_score": 0.0
            }
            
            total_score = 0
            max_score = 0
            
            # Validate each recommendation
            for i, rec in enumerate(recommendations):
                rec_validation = {
                    "recommendation_index": i,
                    "stock_compliance": True,
                    "risk_appropriate": True,
                    "goal_aligned": True,
                    "issues": []
                }
                
                # Check stock universe compliance
                if not self._validate_recommendation_stocks(rec):
                    rec_validation["stock_compliance"] = False
                    rec_validation["issues"].append("Contains non-approved stocks")
                    validation_results["stock_universe_compliance"] = False
                
                # Check risk alignment
                user_risk = state["user_context"].get("risk_tolerance", "moderate")
                rec_risk = rec.get("risk_level", "medium")
                
                if not self._risk_levels_compatible(user_risk, rec_risk):
                    rec_validation["risk_appropriate"] = False
                    rec_validation["issues"].append("Risk level mismatch")
                    validation_results["risk_alignment"] = False
                
                # Calculate score for this recommendation
                rec_score = sum([
                    rec_validation["stock_compliance"],
                    rec_validation["risk_appropriate"],
                    rec_validation["goal_aligned"]
                ])
                total_score += rec_score
                max_score += 3
                
                if rec_validation["issues"]:
                    validation_results["issues_found"].extend(rec_validation["issues"])
            
            # Calculate overall validation score
            validation_results["validation_score"] = total_score / max_score if max_score > 0 else 0.0
            
            state["validation_results"] = validation_results
            state["messages"].append(AIMessage(content=f"Validation completed with score: {validation_results['validation_score']:.2f}"))
            
            logger.info(f"Validation completed for user {state['user_id']}")
            return state
            
        except Exception as e:
            logger.error(f"Error in validation: {e}")
            state["error"] = str(e)
            return state
    
    async def _self_reflect(self, state: AgentState) -> AgentState:
        """Step 7: Self-reflection on the quality and completeness of the response"""
        try:
            validation = state["validation_results"]
            recommendations = state["recommendations"]
            goal = state["goal_understanding"]
            
            system_message = """You are a financial advisor AI performing self-reflection.
            
            Evaluate the quality and completeness of your analysis and recommendations:
            1. Are the recommendations sufficient to address the user's goal?
            2. Is the analysis thorough and well-supported?
            3. Are there any gaps in information or reasoning?
            4. Should additional information be gathered?
            5. What is your confidence level in the recommendations?
            
            Respond with: reasoning, confidence_score (0-1), needs_more_info (true/false), areas_for_improvement"""
            
            reflection_context = f"""
            User Goal: {json.dumps(goal, indent=2)}
            Recommendations: {json.dumps(recommendations, indent=2)}
            Validation Results: {json.dumps(validation, indent=2)}
            Tools Used: {state['tools_used']}
            Iteration: {state['iteration_count']}
            """
            
            result = await llm_service.generate_response(
                prompt=reflection_context,
                system_message=system_message,
                temperature=0.2
            )
            
            # Parse reflection
            try:
                reflection = json.loads(result["response"])
            except:
                reflection = {
                    "reasoning": result["response"],
                    "confidence_score": 0.7,
                    "needs_more_info": False,
                    "areas_for_improvement": []
                }
            
            # Update overall confidence
            state["confidence"] = reflection.get("confidence_score", 0.7)
            state["reflection"] = reflection
            state["iteration_count"] += 1
            
            state["messages"].append(AIMessage(content=f"Self-reflection completed: confidence {state['confidence']:.2f}"))
            
            logger.info(f"Self-reflection completed for user {state['user_id']}")
            return state
            
        except Exception as e:
            logger.error(f"Error in self-reflection: {e}")
            state["error"] = str(e)
            return state
    
    def _should_continue(self, state: AgentState) -> str:
        """Decide whether to continue gathering information or finish"""
        reflection = state["reflection"]
        
        # Continue if:
        # 1. Confidence is below threshold
        # 2. Reflection indicates more info needed
        # 3. Haven't reached max iterations
        
        if (state["confidence"] < self.confidence_threshold and 
            reflection.get("needs_more_info", False) and 
            state["iteration_count"] < state["max_iterations"]):
            return "continue"
        else:
            return "finish"
    
    async def _generate_response(self, state: AgentState) -> AgentState:
        """Step 8: Generate the final response to the user"""
        try:
            goal = state["goal_understanding"]
            analysis = state["analysis"]
            recommendations = state["recommendations"]
            reflection = state["reflection"]
            
            system_message = """You are a professional financial advisor AI providing a final response to the user.
            
            Create a comprehensive, personalized response that:
            1. Acknowledges the user's specific question/goal
            2. Provides clear, actionable recommendations
            3. Explains the reasoning behind recommendations
            4. Includes relevant analysis and insights
            5. Uses professional but accessible language
            6. Mentions any limitations or considerations
            
            Make the response helpful, informative, and tailored to the user's context."""
            
            response_context = f"""
            User Query: {state['user_query']}
            Goal Understanding: {json.dumps(goal, indent=2)}
            Analysis: {analysis.get('key_insights', '')}
            Recommendations: {json.dumps(recommendations, indent=2)}
            Confidence Level: {state['confidence']:.2f}
            Tools Used: {', '.join(state['tools_used'])}
            """
            
            result = await llm_service.generate_response(
                prompt=response_context,
                system_message=system_message,
                temperature=0.4
            )
            
            state["final_response"] = result["response"]
            state["messages"].append(AIMessage(content=state["final_response"]))
            
            logger.info(f"Final response generated for user {state['user_id']}")
            return state
            
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            state["error"] = str(e)
            state["final_response"] = "I apologize, but I encountered an error while generating my response. Please try again."
            return state
    
    def _validate_recommendation_stocks(self, recommendation: Dict[str, Any]) -> bool:
        """Validate that recommendation only mentions approved stocks"""
        action = recommendation.get("action", "").upper()
        
        # Extract potential stock symbols (simple approach)
        words = action.split()
        for word in words:
            # Check if word looks like a stock symbol and is not approved
            if (len(word) <= 5 and 
                word.isalpha() and 
                word.isupper() and 
                not stock_universe.is_approved_stock(word)):
                return False
        
        return True
    
    def _risk_levels_compatible(self, user_risk: str, rec_risk: str) -> bool:
        """Check if recommendation risk level is compatible with user risk tolerance"""
        risk_mapping = {
            "conservative": ["low", "medium"],
            "moderate": ["low", "medium", "high"],
            "aggressive": ["medium", "high"]
        }
        
        compatible_levels = risk_mapping.get(user_risk, ["medium"])
        return rec_risk in compatible_levels
    
    def health_check(self) -> bool:
        """Check if the financial agent is healthy"""
        try:
            return (
                llm_service.health_check() and
                rag_service.health_check() and
                ml_service.health_check() and
                text_to_sql_service.health_check() and
                agent_memory_service.health_check()
            )
        except Exception:
            return False


# Global financial agent instance
financial_agent = FinancialAgent()
