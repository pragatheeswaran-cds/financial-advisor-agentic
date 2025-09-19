"""
RAG Tools for the Financial Agent
"""
from typing import Dict, List, Optional, Any
from langchain.tools import BaseTool
from pydantic import BaseModel, Field
import logging

from ...services.rag_service import rag_service
from ...config.vector_store_config import vector_store

logger = logging.getLogger(__name__)


class RAGSearchInput(BaseModel):
    """Input for RAG search tool"""
    query: str = Field(description="Search query for financial information")
    collection: str = Field(default="company_profiles", description="Vector collection to search")
    n_results: int = Field(default=5, description="Number of results to return")


class RAGSearchTool(BaseTool):
    """Tool for searching financial information using RAG"""
    name = "rag_search"
    description = "Search for relevant financial information using RAG (Retrieval-Augmented Generation)"
    args_schema = RAGSearchInput
    
    async def _arun(self, query: str, collection: str = "company_profiles", n_results: int = 5) -> str:
        """Search for information using RAG"""
        try:
            results = await rag_service.search_relevant_context(query, collection, n_results)
            
            if "error" in results:
                return f"Error searching RAG: {results['error']}"
            
            # Format results for the agent
            if results.get("results") and results["results"].get("documents"):
                documents = results["results"]["documents"][0]
                formatted_results = []
                
                for i, doc in enumerate(documents[:n_results]):
                    formatted_results.append(f"Result {i+1}: {doc[:500]}...")
                
                return f"RAG Search Results for '{query}':\n" + "\n\n".join(formatted_results)
            else:
                return f"No relevant information found for query: {query}"
                
        except Exception as e:
            logger.error(f"Error in RAG search: {e}")
            return f"Error performing RAG search: {str(e)}"
    
    def _run(self, query: str, collection: str = "company_profiles", n_results: int = 5) -> str:
        """Synchronous version (not implemented)"""
        return "This tool requires async execution"


class CompanyOverviewInput(BaseModel):
    """Input for company overview tool"""
    symbol: str = Field(description="Stock symbol to get company overview")


class CompanyOverviewTool(BaseTool):
    """Tool for getting company overview information"""
    name = "company_overview"
    description = "Get comprehensive company overview and fundamental data"
    args_schema = CompanyOverviewInput
    
    async def _arun(self, symbol: str) -> str:
        """Get company overview"""
        try:
            overview = await rag_service.get_company_overview(symbol.upper())
            
            if "error" in overview:
                return f"Error getting company overview: {overview['error']}"
            
            # Format the overview data
            company_data = overview.get("overview", {})
            if isinstance(company_data, dict):
                formatted_info = f"Company Overview for {symbol.upper()}:\n"
                formatted_info += f"Name: {company_data.get('Name', 'N/A')}\n"
                formatted_info += f"Sector: {company_data.get('Sector', 'N/A')}\n"
                formatted_info += f"Industry: {company_data.get('Industry', 'N/A')}\n"
                formatted_info += f"Market Cap: {company_data.get('MarketCapitalization', 'N/A')}\n"
                formatted_info += f"P/E Ratio: {company_data.get('PERatio', 'N/A')}\n"
                formatted_info += f"Dividend Yield: {company_data.get('DividendYield', 'N/A')}\n"
                formatted_info += f"Description: {company_data.get('Description', 'N/A')[:200]}..."
                
                return formatted_info
            else:
                return f"Company overview data retrieved for {symbol}"
                
        except Exception as e:
            logger.error(f"Error getting company overview: {e}")
            return f"Error getting company overview: {str(e)}"
    
    def _run(self, symbol: str) -> str:
        """Synchronous version (not implemented)"""
        return "This tool requires async execution"


class FinancialNewsInput(BaseModel):
    """Input for financial news tool"""
    symbol: Optional[str] = Field(default=None, description="Stock symbol for specific news")
    topics: Optional[List[str]] = Field(default=None, description="News topics to search for")


class FinancialNewsTool(BaseTool):
    """Tool for getting financial news"""
    name = "financial_news"
    description = "Get latest financial news and sentiment analysis"
    args_schema = FinancialNewsInput
    
    async def _arun(self, symbol: Optional[str] = None, topics: Optional[List[str]] = None) -> str:
        """Get financial news"""
        try:
            news = await rag_service.get_financial_news(symbol, topics)
            
            if "error" in news:
                return f"Error getting financial news: {news['error']}"
            
            # Format news data
            news_data = news.get("news", {})
            if news_data and "feed" in news_data:
                formatted_news = f"Financial News"
                if symbol:
                    formatted_news += f" for {symbol.upper()}"
                formatted_news += ":\n\n"
                
                for i, article in enumerate(news_data["feed"][:5]):  # Top 5 articles
                    formatted_news += f"{i+1}. {article.get('title', 'No title')}\n"
                    formatted_news += f"   Source: {article.get('source', 'Unknown')}\n"
                    formatted_news += f"   Sentiment: {article.get('overall_sentiment_label', 'Neutral')}\n"
                    formatted_news += f"   Summary: {article.get('summary', 'No summary')[:150]}...\n\n"
                
                return formatted_news
            else:
                return "No financial news available"
                
        except Exception as e:
            logger.error(f"Error getting financial news: {e}")
            return f"Error getting financial news: {str(e)}"
    
    def _run(self, symbol: Optional[str] = None, topics: Optional[List[str]] = None) -> str:
        """Synchronous version (not implemented)"""
        return "This tool requires async execution"


class ContextGeneratorInput(BaseModel):
    """Input for context generator tool"""
    query: str = Field(description="User query to generate context for")
    user_profile: Optional[Dict[str, Any]] = Field(default=None, description="User profile information")


class ContextGeneratorTool(BaseTool):
    """Tool for generating relevant context for user queries"""
    name = "generate_context"
    description = "Generate relevant financial context for user queries using RAG"
    args_schema = ContextGeneratorInput
    
    async def _arun(self, query: str, user_profile: Optional[Dict[str, Any]] = None) -> str:
        """Generate context for query"""
        try:
            context = await rag_service.generate_context_for_query(query, user_profile)
            
            if context and context != "No relevant context found.":
                return f"Relevant Context for '{query}':\n{context}"
            else:
                return "No relevant context found for the query"
                
        except Exception as e:
            logger.error(f"Error generating context: {e}")
            return f"Error generating context: {str(e)}"
    
    def _run(self, query: str, user_profile: Optional[Dict[str, Any]] = None) -> str:
        """Synchronous version (not implemented)"""
        return "This tool requires async execution"


# List of all RAG tools
rag_tools = [
    RAGSearchTool(),
    CompanyOverviewTool(),
    FinancialNewsTool(),
    ContextGeneratorTool()
]
