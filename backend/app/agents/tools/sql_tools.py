"""
SQL Tools for the Financial Agent
"""
from typing import Dict, List, Optional, Any
from langchain.tools import BaseTool
from pydantic import BaseModel, Field
import logging

from ...services.text_to_sql_service import text_to_sql_service

logger = logging.getLogger(__name__)


class NaturalLanguageQueryInput(BaseModel):
    """Input for natural language query tool"""
    query: str = Field(description="Natural language query to convert to SQL and execute")
    user_id: Optional[int] = Field(default=None, description="User ID for user-specific queries")
    limit: int = Field(default=50, description="Maximum number of results to return")


class NaturalLanguageQueryTool(BaseTool):
    """Tool for executing natural language database queries"""
    name = "natural_language_query"
    description = "Execute natural language queries against the financial database"
    args_schema = NaturalLanguageQueryInput
    
    async def _arun(self, query: str, user_id: Optional[int] = None, limit: int = 50) -> str:
        """Execute natural language query"""
        try:
            result = await text_to_sql_service.execute_natural_language_query(
                query, user_id, limit
            )
            
            if "error" in result:
                return f"Error executing query: {result['error']}"
            
            # Format results
            formatted_result = f"Query Results for: '{result['natural_query']}'\n"
            formatted_result += f"SQL Generated: {result['sql_query']}\n"
            formatted_result += f"Rows returned: {result['row_count']}\n"
            formatted_result += f"Execution time: {result['execution_time']:.3f}s\n"
            formatted_result += f"Confidence: {result['confidence']:.2f}\n\n"
            
            # Add sample results
            if result['results']:
                formatted_result += "Sample Results:\n"
                for i, row in enumerate(result['results'][:5]):  # Show first 5 rows
                    formatted_result += f"Row {i+1}: {dict(row)}\n"
                
                if result['row_count'] > 5:
                    formatted_result += f"... and {result['row_count'] - 5} more rows"
            else:
                formatted_result += "No results found"
            
            return formatted_result
            
        except Exception as e:
            logger.error(f"Error in natural language query: {e}")
            return f"Error executing natural language query: {str(e)}"
    
    def _run(self, query: str, user_id: Optional[int] = None, limit: int = 50) -> str:
        """Synchronous version (not implemented)"""
        return "This tool requires async execution"


class TextToSQLInput(BaseModel):
    """Input for text to SQL conversion tool"""
    query: str = Field(description="Natural language query to convert to SQL")
    user_id: Optional[int] = Field(default=None, description="User ID for context")


class TextToSQLTool(BaseTool):
    """Tool for converting natural language to SQL without execution"""
    name = "text_to_sql"
    description = "Convert natural language queries to SQL without executing them"
    args_schema = TextToSQLInput
    
    async def _arun(self, query: str, user_id: Optional[int] = None) -> str:
        """Convert text to SQL"""
        try:
            result = await text_to_sql_service.natural_language_to_sql(query, user_id)
            
            if "error" in result:
                return f"Error converting to SQL: {result['error']}"
            
            # Format SQL conversion result
            formatted_result = f"SQL Conversion for: '{result['natural_query']}'\n"
            formatted_result += f"Generated SQL: {result['sql_query']}\n"
            formatted_result += f"Confidence: {result['confidence']:.2f}\n"
            
            # Add validation info
            validation = result.get('validation', {})
            if validation:
                formatted_result += f"Validation: {'Passed' if validation['is_safe'] else 'Failed'}\n"
                if validation.get('issues_found'):
                    formatted_result += f"Issues: {', '.join(validation['issues_found'])}\n"
            
            return formatted_result
            
        except Exception as e:
            logger.error(f"Error in text to SQL conversion: {e}")
            return f"Error converting to SQL: {str(e)}"
    
    def _run(self, query: str, user_id: Optional[int] = None) -> str:
        """Synchronous version (not implemented)"""
        return "This tool requires async execution"


class QuerySuggestionsInput(BaseModel):
    """Input for query suggestions tool"""
    user_context: Optional[Dict[str, Any]] = Field(default=None, description="User context for personalized suggestions")


class QuerySuggestionsTool(BaseTool):
    """Tool for getting suggested database queries"""
    name = "query_suggestions"
    description = "Get suggested database queries based on user context"
    args_schema = QuerySuggestionsInput
    
    async def _arun(self, user_context: Optional[Dict[str, Any]] = None) -> str:
        """Get query suggestions"""
        try:
            suggestions = await text_to_sql_service.get_query_suggestions(user_context)
            
            formatted_suggestions = "Suggested Database Queries:\n\n"
            
            for suggestion in suggestions:
                formatted_suggestions += f"Category: {suggestion['category']}\n"
                formatted_suggestions += f"Query: \"{suggestion['query']}\"\n"
                formatted_suggestions += f"Description: {suggestion['description']}\n\n"
            
            return formatted_suggestions
            
        except Exception as e:
            logger.error(f"Error getting query suggestions: {e}")
            return f"Error getting query suggestions: {str(e)}"
    
    def _run(self, user_context: Optional[Dict[str, Any]] = None) -> str:
        """Synchronous version (not implemented)"""
        return "This tool requires async execution"


class ExplainQueryInput(BaseModel):
    """Input for query explanation tool"""
    natural_query: str = Field(description="Original natural language query")
    sql_query: str = Field(description="Generated SQL query")
    results: List[Dict] = Field(description="Query results to explain")


class ExplainQueryTool(BaseTool):
    """Tool for explaining query results in natural language"""
    name = "explain_query"
    description = "Explain database query results in natural language"
    args_schema = ExplainQueryInput
    
    async def _arun(self, natural_query: str, sql_query: str, results: List[Dict]) -> str:
        """Explain query results"""
        try:
            explanation = await text_to_sql_service.explain_query_results(
                natural_query, sql_query, results
            )
            
            return f"Query Explanation:\n{explanation}"
            
        except Exception as e:
            logger.error(f"Error explaining query: {e}")
            return f"Error explaining query results: {str(e)}"
    
    def _run(self, natural_query: str, sql_query: str, results: List[Dict]) -> str:
        """Synchronous version (not implemented)"""
        return "This tool requires async execution"


class DatabaseSchemaInput(BaseModel):
    """Input for database schema tool"""
    pass  # No input parameters needed


class DatabaseSchemaTool(BaseTool):
    """Tool for getting database schema information"""
    name = "database_schema"
    description = "Get database schema information and table structures"
    args_schema = DatabaseSchemaInput
    
    async def _arun(self) -> str:
        """Get database schema"""
        try:
            schema_info = text_to_sql_service.get_schema_info()
            
            formatted_schema = "Database Schema Information:\n"
            formatted_schema += schema_info
            
            return formatted_schema
            
        except Exception as e:
            logger.error(f"Error getting database schema: {e}")
            return f"Error getting database schema: {str(e)}"
    
    def _run(self) -> str:
        """Synchronous version"""
        try:
            schema_info = text_to_sql_service.get_schema_info()
            
            formatted_schema = "Database Schema Information:\n"
            formatted_schema += schema_info
            
            return formatted_schema
        except Exception as e:
            return f"Error getting database schema: {str(e)}"


class ExampleQueriesInput(BaseModel):
    """Input for example queries tool"""
    pass  # No input parameters needed


class ExampleQueriesTool(BaseTool):
    """Tool for getting example database queries"""
    name = "example_queries"
    description = "Get example database queries for reference"
    args_schema = ExampleQueriesInput
    
    async def _arun(self) -> str:
        """Get example queries"""
        try:
            examples = text_to_sql_service.get_example_queries()
            
            formatted_examples = "Example Database Queries:\n\n"
            
            for category, query in examples.items():
                formatted_examples += f"{category.replace('_', ' ').title()}:\n"
                formatted_examples += f"  {query}\n\n"
            
            return formatted_examples
            
        except Exception as e:
            logger.error(f"Error getting example queries: {e}")
            return f"Error getting example queries: {str(e)}"
    
    def _run(self) -> str:
        """Synchronous version"""
        try:
            examples = text_to_sql_service.get_example_queries()
            
            formatted_examples = "Example Database Queries:\n\n"
            
            for category, query in examples.items():
                formatted_examples += f"{category.replace('_', ' ').title()}:\n"
                formatted_examples += f"  {query}\n\n"
            
            return formatted_examples
        except Exception as e:
            return f"Error getting example queries: {str(e)}"


# List of all SQL tools
sql_tools = [
    NaturalLanguageQueryTool(),
    TextToSQLTool(),
    QuerySuggestionsTool(),
    ExplainQueryTool(),
    DatabaseSchemaTool(),
    ExampleQueriesTool()
]
