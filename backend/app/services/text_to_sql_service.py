"""
Text-to-SQL Service using LLM for natural language database queries
"""
from typing import Dict, List, Optional, Any, Tuple
import logging
from datetime import datetime
import sqlalchemy
from sqlalchemy import text, inspect
import asyncio

from ..config.database import engine, get_db
from ..services.llm_service import llm_service
from ..models.database_models import User, Investment, FinancialGoal, Conversation, MLPrediction, MarketData, AgentMemory

logger = logging.getLogger(__name__)


class TextToSQLService:
    """Service for converting natural language queries to SQL using LLM"""
    
    def __init__(self):
        self.engine = engine
        self.schema_info = self._generate_schema_info()
        self.safe_tables = {
            "users", "investments", "financial_goals", "conversations", 
            "ml_predictions", "market_data", "agent_memory"
        }
        
        # Common query patterns and examples
        self.query_examples = {
            "user_info": "SELECT * FROM users WHERE username = 'john_doe'",
            "user_investments": "SELECT * FROM investments WHERE user_id = 1",
            "portfolio_value": "SELECT symbol, shares * current_price as value FROM investments WHERE user_id = 1",
            "goals_progress": "SELECT title, (current_amount / target_amount) * 100 as progress FROM financial_goals WHERE user_id = 1",
            "recent_conversations": "SELECT content, timestamp FROM conversations WHERE user_id = 1 ORDER BY timestamp DESC LIMIT 10",
            "ml_predictions": "SELECT model_type, prediction_result FROM ml_predictions WHERE user_id = 1 ORDER BY created_at DESC"
        }
        
        # SQL injection prevention patterns
        self.dangerous_patterns = [
            "DROP", "DELETE", "UPDATE", "INSERT", "ALTER", "CREATE", "TRUNCATE",
            "EXEC", "EXECUTE", "UNION", "SCRIPT", "DECLARE", "CURSOR"
        ]
    
    def _generate_schema_info(self) -> str:
        """Generate schema information for the LLM"""
        schema_info = """
        DATABASE SCHEMA:
        
        Table: users
        - id (INTEGER, PRIMARY KEY)
        - username (VARCHAR(50), UNIQUE)
        - email (VARCHAR(100), UNIQUE)
        - full_name (VARCHAR(100))
        - age (INTEGER)
        - income (FLOAT)
        - risk_tolerance (VARCHAR(20)) -- 'conservative', 'moderate', 'aggressive'
        - investment_experience (VARCHAR(20)) -- 'beginner', 'intermediate', 'advanced'
        - financial_goals (JSON)
        - is_active (BOOLEAN)
        - created_at (TIMESTAMP)
        - updated_at (TIMESTAMP)
        
        Table: investments
        - id (INTEGER, PRIMARY KEY)
        - user_id (INTEGER, FOREIGN KEY to users.id)
        - symbol (VARCHAR(10))
        - company_name (VARCHAR(100))
        - shares (FLOAT)
        - purchase_price (FLOAT)
        - current_price (FLOAT)
        - purchase_date (TIMESTAMP)
        - sector (VARCHAR(50))
        - investment_type (VARCHAR(20))
        - created_at (TIMESTAMP)
        - updated_at (TIMESTAMP)
        
        Table: financial_goals
        - id (INTEGER, PRIMARY KEY)
        - user_id (INTEGER, FOREIGN KEY to users.id)
        - goal_type (VARCHAR(50))
        - title (VARCHAR(100))
        - description (TEXT)
        - target_amount (FLOAT)
        - current_amount (FLOAT)
        - target_date (TIMESTAMP)
        - priority (VARCHAR(20)) -- 'high', 'medium', 'low'
        - status (VARCHAR(20)) -- 'active', 'completed', 'paused'
        - created_at (TIMESTAMP)
        - updated_at (TIMESTAMP)
        
        Table: conversations
        - id (INTEGER, PRIMARY KEY)
        - user_id (INTEGER, FOREIGN KEY to users.id)
        - session_id (VARCHAR(100))
        - message_type (VARCHAR(20)) -- 'user', 'assistant', 'system'
        - content (TEXT)
        - metadata (JSON)
        - timestamp (TIMESTAMP)
        
        Table: ml_predictions
        - id (INTEGER, PRIMARY KEY)
        - user_id (INTEGER, FOREIGN KEY to users.id)
        - model_type (VARCHAR(50))
        - model_version (VARCHAR(20))
        - input_features (JSON)
        - prediction_result (JSON)
        - confidence_score (FLOAT)
        - created_at (TIMESTAMP)
        
        Table: market_data
        - id (INTEGER, PRIMARY KEY)
        - symbol (VARCHAR(10))
        - data_type (VARCHAR(50))
        - data_content (JSON)
        - source (VARCHAR(50))
        - created_at (TIMESTAMP)
        - expires_at (TIMESTAMP)
        
        Table: agent_memory
        - id (INTEGER, PRIMARY KEY)
        - user_id (INTEGER, FOREIGN KEY to users.id)
        - memory_type (VARCHAR(50))
        - key (VARCHAR(100))
        - value (JSON)
        - confidence (FLOAT)
        - usage_count (INTEGER)
        - last_used (TIMESTAMP)
        - created_at (TIMESTAMP)
        """
        return schema_info
    
    async def natural_language_to_sql(self, query: str, user_id: Optional[int] = None) -> Dict[str, Any]:
        """Convert natural language query to SQL"""
        try:
            # Add user context if provided
            context_info = ""
            if user_id:
                context_info = f"\nIMPORTANT: This query is for user_id = {user_id}. Always include 'WHERE user_id = {user_id}' in queries that involve user-specific tables (users, investments, financial_goals, conversations, ml_predictions, agent_memory)."
            
            # Use LLM to convert to SQL
            result = await llm_service.text_to_sql(
                natural_language_query=query,
                schema_info=self.schema_info + context_info
            )
            
            if "error" in result:
                return result
            
            sql_query = result["sql_query"]
            
            # Validate the generated SQL
            validation_result = self._validate_sql_query(sql_query)
            if not validation_result["is_safe"]:
                return {
                    "error": "Generated query failed safety validation",
                    "details": validation_result["issues"],
                    "natural_query": query
                }
            
            return {
                "sql_query": sql_query,
                "natural_query": query,
                "confidence": result["confidence"],
                "user_id": user_id,
                "validation": validation_result,
                "timestamp": datetime.now()
            }
            
        except Exception as e:
            logger.error(f"Error in natural language to SQL conversion: {e}")
            return {"error": str(e), "natural_query": query}
    
    async def execute_natural_language_query(self, query: str, user_id: Optional[int] = None, limit: int = 100) -> Dict[str, Any]:
        """Execute a natural language query and return results"""
        try:
            # Convert to SQL
            sql_result = await self.natural_language_to_sql(query, user_id)
            
            if "error" in sql_result:
                return sql_result
            
            sql_query = sql_result["sql_query"]
            
            # Add LIMIT clause if not present for safety
            if "LIMIT" not in sql_query.upper():
                sql_query += f" LIMIT {limit}"
            
            # Execute the query
            execution_result = await self._execute_sql_safely(sql_query)
            
            return {
                "natural_query": query,
                "sql_query": sql_query,
                "results": execution_result["results"],
                "row_count": execution_result["row_count"],
                "execution_time": execution_result["execution_time"],
                "confidence": sql_result["confidence"],
                "user_id": user_id,
                "timestamp": datetime.now()
            }
            
        except Exception as e:
            logger.error(f"Error executing natural language query: {e}")
            return {"error": str(e), "natural_query": query}
    
    async def _execute_sql_safely(self, sql_query: str) -> Dict[str, Any]:
        """Execute SQL query safely with proper error handling"""
        start_time = datetime.now()
        
        try:
            with self.engine.connect() as connection:
                # Execute the query
                result = connection.execute(text(sql_query))
                
                # Fetch results
                rows = result.fetchall()
                
                # Convert to list of dictionaries
                results = []
                if rows:
                    columns = result.keys()
                    results = [dict(zip(columns, row)) for row in rows]
                
                execution_time = (datetime.now() - start_time).total_seconds()
                
                return {
                    "results": results,
                    "row_count": len(results),
                    "execution_time": execution_time,
                    "success": True
                }
                
        except Exception as e:
            execution_time = (datetime.now() - start_time).total_seconds()
            logger.error(f"SQL execution error: {e}")
            
            return {
                "results": [],
                "row_count": 0,
                "execution_time": execution_time,
                "success": False,
                "error": str(e)
            }
    
    def _validate_sql_query(self, sql_query: str) -> Dict[str, Any]:
        """Validate SQL query for safety"""
        issues = []
        
        # Check for dangerous patterns
        query_upper = sql_query.upper()
        for pattern in self.dangerous_patterns:
            if pattern in query_upper:
                issues.append(f"Dangerous SQL keyword detected: {pattern}")
        
        # Ensure it's a SELECT query
        if not query_upper.strip().startswith("SELECT"):
            issues.append("Only SELECT queries are allowed")
        
        # Check for table access
        mentioned_tables = []
        for table in self.safe_tables:
            if table in sql_query.lower():
                mentioned_tables.append(table)
        
        # Ensure only safe tables are accessed
        for table in mentioned_tables:
            if table not in self.safe_tables:
                issues.append(f"Access to table '{table}' is not allowed")
        
        # Basic SQL injection patterns
        injection_patterns = ["'", "--", "/*", "*/", ";", "xp_", "sp_"]
        for pattern in injection_patterns:
            if pattern in sql_query and pattern != "'" or sql_query.count("'") % 2 != 0:
                if pattern == "'" and sql_query.count("'") % 2 == 0:
                    continue  # Properly quoted strings are OK
                issues.append(f"Potential SQL injection pattern detected: {pattern}")
        
        return {
            "is_safe": len(issues) == 0,
            "issues": issues,
            "mentioned_tables": mentioned_tables
        }
    
    async def get_query_suggestions(self, user_context: Optional[Dict] = None) -> List[Dict[str, str]]:
        """Get suggested queries based on user context"""
        suggestions = [
            {
                "category": "Portfolio Analysis",
                "query": "Show me my current portfolio value by stock",
                "description": "Get portfolio breakdown with current values"
            },
            {
                "category": "Goal Tracking",
                "query": "What's the progress on my financial goals?",
                "description": "View progress towards financial goals"
            },
            {
                "category": "Investment Performance",
                "query": "Which of my investments have gained the most value?",
                "description": "Analyze investment performance"
            },
            {
                "category": "Conversation History",
                "query": "Show me my recent conversations about retirement planning",
                "description": "Review past discussions on specific topics"
            },
            {
                "category": "ML Insights",
                "query": "What were my latest ML model predictions?",
                "description": "View recent AI-generated insights"
            },
            {
                "category": "Risk Analysis",
                "query": "Show me my investments by risk level",
                "description": "Analyze portfolio risk distribution"
            }
        ]
        
        # Customize suggestions based on user context
        if user_context:
            risk_tolerance = user_context.get("risk_tolerance")
            if risk_tolerance == "conservative":
                suggestions.append({
                    "category": "Conservative Strategy",
                    "query": "Show me my low-risk investments and their performance",
                    "description": "Focus on conservative investment analysis"
                })
            elif risk_tolerance == "aggressive":
                suggestions.append({
                    "category": "Growth Strategy",
                    "query": "Which high-growth stocks should I consider based on my profile?",
                    "description": "Explore growth opportunities"
                })
        
        return suggestions
    
    async def explain_query_results(self, natural_query: str, sql_query: str, results: List[Dict]) -> str:
        """Generate natural language explanation of query results"""
        try:
            if not results:
                return f"No results found for your query: '{natural_query}'"
            
            # Create summary of results
            result_summary = f"Found {len(results)} result(s) for your query: '{natural_query}'\n\n"
            
            # Add sample results (first 3 rows)
            sample_results = results[:3]
            for i, row in enumerate(sample_results, 1):
                result_summary += f"Result {i}:\n"
                for key, value in row.items():
                    result_summary += f"  {key}: {value}\n"
                result_summary += "\n"
            
            if len(results) > 3:
                result_summary += f"... and {len(results) - 3} more results.\n"
            
            # Use LLM to generate natural language explanation
            system_message = """You are a financial data analyst. Explain the database query results in simple, 
            clear language that a user can understand. Focus on the key insights and patterns in the data."""
            
            explanation_result = await llm_service.generate_response(
                prompt=f"Explain these query results:\n\nQuery: {natural_query}\nSQL: {sql_query}\nResults Summary: {result_summary}",
                system_message=system_message,
                max_tokens=300
            )
            
            return explanation_result.get("response", result_summary)
            
        except Exception as e:
            logger.error(f"Error explaining query results: {e}")
            return f"Found {len(results)} results for your query, but couldn't generate detailed explanation."
    
    def get_schema_info(self) -> str:
        """Get database schema information"""
        return self.schema_info
    
    def get_example_queries(self) -> Dict[str, str]:
        """Get example queries for reference"""
        return self.query_examples
    
    def health_check(self) -> bool:
        """Check if the text-to-SQL service is healthy"""
        try:
            return (
                self.engine is not None and
                llm_service.health_check() and
                len(self.schema_info) > 0
            )
        except Exception:
            return False


# Global text-to-SQL service instance
text_to_sql_service = TextToSQLService()
