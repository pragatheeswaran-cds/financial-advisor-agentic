"""
RAG (Retrieval-Augmented Generation) Service with Alpha Vantage integration
"""
from alpha_vantage.timeseries import TimeSeries
from alpha_vantage.fundamentaldata import FundamentalData
from alpha_vantage.sectorperformance import SectorPerformances
from alpha_vantage.techindicators import TechIndicators
import requests
from typing import Dict, List, Optional, Any, Tuple
import logging
from datetime import datetime, timedelta
import json
import asyncio
from concurrent.futures import ThreadPoolExecutor

from ..config.settings import settings
from ..config.vector_store_config import vector_store
from ..utils.stock_universe import StockUniverse

logger = logging.getLogger(__name__)


class RAGService:
    """RAG service for financial data retrieval and context generation"""
    
    def __init__(self):
        self.api_key = settings.alpha_vantage_api_key
        self.stock_universe = StockUniverse()
        self.executor = ThreadPoolExecutor(max_workers=3)
        
        # Alpha Vantage clients
        self.ts = TimeSeries(key=self.api_key, output_format='pandas') if self.api_key else None
        self.fd = FundamentalData(key=self.api_key, output_format='pandas') if self.api_key else None
        self.sp = SectorPerformances(key=self.api_key, output_format='pandas') if self.api_key else None
        self.ti = TechIndicators(key=self.api_key, output_format='pandas') if self.api_key else None
        
        # Vector store collections
        self.collections = {
            "company_profiles": "company_profiles",
            "financial_news": "financial_news",
            "market_analysis": "market_analysis",
            "earnings_reports": "earnings_reports"
        }
        
        # Initialize collections
        self._initialize_collections()
    
    def _initialize_collections(self):
        """Initialize vector store collections"""
        try:
            for collection_name in self.collections.values():
                vector_store.get_or_create_collection(
                    collection_name,
                    metadata={"description": f"Financial data collection: {collection_name}"}
                )
            logger.info("RAG collections initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize RAG collections: {e}")
    
    async def get_stock_data(self, symbol: str, data_type: str = "daily") -> Dict[str, Any]:
        """Get stock data from Alpha Vantage with universe validation"""
        try:
            # Validate stock is in approved universe
            if not self.stock_universe.is_approved_stock(symbol):
                return {
                    "error": f"Stock {symbol} is not in the approved universe",
                    "approved_stocks": self.stock_universe.get_approved_stocks()[:10]  # Show first 10
                }
            
            if not self.api_key:
                return {"error": "Alpha Vantage API key not configured"}
            
            loop = asyncio.get_event_loop()
            
            if data_type == "daily":
                data, meta_data = await loop.run_in_executor(
                    self.executor,
                    self.ts.get_daily_adjusted,
                    symbol
                )
            elif data_type == "intraday":
                data, meta_data = await loop.run_in_executor(
                    self.executor,
                    self.ts.get_intraday,
                    symbol,
                    "5min"
                )
            elif data_type == "weekly":
                data, meta_data = await loop.run_in_executor(
                    self.executor,
                    self.ts.get_weekly_adjusted,
                    symbol
                )
            elif data_type == "monthly":
                data, meta_data = await loop.run_in_executor(
                    self.executor,
                    self.ts.get_monthly_adjusted,
                    symbol
                )
            else:
                return {"error": f"Unsupported data type: {data_type}"}
            
            # Convert to JSON-serializable format
            result = {
                "symbol": symbol,
                "data_type": data_type,
                "data": data.to_dict() if hasattr(data, 'to_dict') else data,
                "meta_data": meta_data,
                "timestamp": datetime.now().isoformat(),
                "source": "alpha_vantage"
            }
            
            return result
            
        except Exception as e:
            logger.error(f"Error fetching stock data for {symbol}: {e}")
            return {"error": str(e), "symbol": symbol}
    
    async def get_company_overview(self, symbol: str) -> Dict[str, Any]:
        """Get company fundamental data"""
        try:
            if not self.stock_universe.is_approved_stock(symbol):
                return {
                    "error": f"Stock {symbol} is not in the approved universe"
                }
            
            if not self.api_key:
                return {"error": "Alpha Vantage API key not configured"}
            
            loop = asyncio.get_event_loop()
            overview, _ = await loop.run_in_executor(
                self.executor,
                self.fd.get_company_overview,
                symbol
            )
            
            result = {
                "symbol": symbol,
                "overview": overview.to_dict() if hasattr(overview, 'to_dict') else overview,
                "timestamp": datetime.now().isoformat(),
                "source": "alpha_vantage"
            }
            
            # Store in vector database for future retrieval
            await self._store_company_data(symbol, result)
            
            return result
            
        except Exception as e:
            logger.error(f"Error fetching company overview for {symbol}: {e}")
            return {"error": str(e), "symbol": symbol}
    
    async def get_financial_news(self, symbol: Optional[str] = None, topics: Optional[List[str]] = None) -> Dict[str, Any]:
        """Get financial news from Alpha Vantage"""
        try:
            if symbol and not self.stock_universe.is_approved_stock(symbol):
                return {
                    "error": f"Stock {symbol} is not in the approved universe"
                }
            
            if not self.api_key:
                return {"error": "Alpha Vantage API key not configured"}
            
            # Build news API URL
            base_url = "https://www.alphavantage.co/query"
            params = {
                "function": "NEWS_SENTIMENT",
                "apikey": self.api_key,
                "limit": 50
            }
            
            if symbol:
                params["tickers"] = symbol
            
            if topics:
                params["topics"] = ",".join(topics)
            
            loop = asyncio.get_event_loop()
            response = await loop.run_in_executor(
                self.executor,
                requests.get,
                base_url,
                {"params": params}
            )
            
            if response.status_code == 200:
                news_data = response.json()
                
                # Store news in vector database
                await self._store_news_data(news_data)
                
                return {
                    "news": news_data,
                    "symbol": symbol,
                    "topics": topics,
                    "timestamp": datetime.now().isoformat(),
                    "source": "alpha_vantage"
                }
            else:
                return {"error": f"API request failed with status {response.status_code}"}
                
        except Exception as e:
            logger.error(f"Error fetching financial news: {e}")
            return {"error": str(e)}
    
    async def search_relevant_context(self, query: str, collection_name: str, n_results: int = 5) -> Dict[str, Any]:
        """Search for relevant context in vector database"""
        try:
            if collection_name not in self.collections.values():
                return {"error": f"Invalid collection: {collection_name}"}
            
            results = vector_store.query_documents(
                collection_name=collection_name,
                query_text=query,
                n_results=n_results
            )
            
            return {
                "query": query,
                "collection": collection_name,
                "results": results,
                "timestamp": datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Error searching context: {e}")
            return {"error": str(e), "query": query}
    
    async def generate_context_for_query(self, user_query: str, user_profile: Optional[Dict] = None) -> str:
        """Generate relevant context for a user query"""
        try:
            context_parts = []
            
            # Search across all collections
            for collection_name in self.collections.values():
                search_results = await self.search_relevant_context(
                    user_query, collection_name, n_results=3
                )
                
                if "results" in search_results and search_results["results"]["documents"]:
                    context_parts.append(f"\n--- {collection_name.replace('_', ' ').title()} ---")
                    for doc in search_results["results"]["documents"][0][:2]:  # Top 2 results
                        context_parts.append(doc[:500] + "..." if len(doc) > 500 else doc)
            
            # Add user profile context if available
            if user_profile:
                context_parts.insert(0, f"User Profile: {json.dumps(user_profile, indent=2)}")
            
            return "\n\n".join(context_parts) if context_parts else "No relevant context found."
            
        except Exception as e:
            logger.error(f"Error generating context: {e}")
            return f"Error generating context: {str(e)}"
    
    async def _store_company_data(self, symbol: str, data: Dict[str, Any]):
        """Store company data in vector database"""
        try:
            # Create document text from company data
            overview = data.get("overview", {})
            if isinstance(overview, dict):
                doc_text = f"""
                Company: {overview.get('Name', symbol)}
                Symbol: {symbol}
                Sector: {overview.get('Sector', 'N/A')}
                Industry: {overview.get('Industry', 'N/A')}
                Description: {overview.get('Description', 'N/A')}
                Market Cap: {overview.get('MarketCapitalization', 'N/A')}
                P/E Ratio: {overview.get('PERatio', 'N/A')}
                Dividend Yield: {overview.get('DividendYield', 'N/A')}
                """
                
                vector_store.add_documents(
                    collection_name=self.collections["company_profiles"],
                    documents=[doc_text.strip()],
                    metadatas=[{
                        "symbol": symbol,
                        "type": "company_overview",
                        "timestamp": datetime.now().isoformat()
                    }],
                    ids=[f"company_{symbol}_{datetime.now().timestamp()}"]
                )
                
        except Exception as e:
            logger.error(f"Error storing company data: {e}")
    
    async def _store_news_data(self, news_data: Dict[str, Any]):
        """Store news data in vector database"""
        try:
            if "feed" not in news_data:
                return
            
            documents = []
            metadatas = []
            ids = []
            
            for i, article in enumerate(news_data["feed"][:10]):  # Store top 10 articles
                doc_text = f"""
                Title: {article.get('title', '')}
                Summary: {article.get('summary', '')}
                Source: {article.get('source', '')}
                Published: {article.get('time_published', '')}
                Sentiment: {article.get('overall_sentiment_label', 'neutral')}
                """
                
                documents.append(doc_text.strip())
                metadatas.append({
                    "title": article.get('title', ''),
                    "source": article.get('source', ''),
                    "sentiment": article.get('overall_sentiment_label', 'neutral'),
                    "timestamp": datetime.now().isoformat()
                })
                ids.append(f"news_{datetime.now().timestamp()}_{i}")
            
            if documents:
                vector_store.add_documents(
                    collection_name=self.collections["financial_news"],
                    documents=documents,
                    metadatas=metadatas,
                    ids=ids
                )
                
        except Exception as e:
            logger.error(f"Error storing news data: {e}")
    
    async def get_sector_performance(self) -> Dict[str, Any]:
        """Get sector performance data"""
        try:
            if not self.api_key:
                return {"error": "Alpha Vantage API key not configured"}
            
            loop = asyncio.get_event_loop()
            data, meta_data = await loop.run_in_executor(
                self.executor,
                self.sp.get_sector
            )
            
            return {
                "sector_performance": data.to_dict() if hasattr(data, 'to_dict') else data,
                "meta_data": meta_data,
                "timestamp": datetime.now().isoformat(),
                "source": "alpha_vantage"
            }
            
        except Exception as e:
            logger.error(f"Error fetching sector performance: {e}")
            return {"error": str(e)}
    
    async def get_technical_indicators(self, symbol: str, indicator: str = "SMA", **kwargs) -> Dict[str, Any]:
        """Get technical indicators for a stock"""
        try:
            if not self.stock_universe.is_approved_stock(symbol):
                return {
                    "error": f"Stock {symbol} is not in the approved universe"
                }
            
            if not self.api_key:
                return {"error": "Alpha Vantage API key not configured"}
            
            loop = asyncio.get_event_loop()
            
            # Default parameters
            time_period = kwargs.get("time_period", 20)
            series_type = kwargs.get("series_type", "close")
            
            if indicator.upper() == "SMA":
                data, meta_data = await loop.run_in_executor(
                    self.executor,
                    self.ti.get_sma,
                    symbol,
                    "daily",
                    time_period,
                    series_type
                )
            elif indicator.upper() == "EMA":
                data, meta_data = await loop.run_in_executor(
                    self.executor,
                    self.ti.get_ema,
                    symbol,
                    "daily",
                    time_period,
                    series_type
                )
            elif indicator.upper() == "RSI":
                data, meta_data = await loop.run_in_executor(
                    self.executor,
                    self.ti.get_rsi,
                    symbol,
                    "daily",
                    time_period,
                    series_type
                )
            elif indicator.upper() == "MACD":
                data, meta_data = await loop.run_in_executor(
                    self.executor,
                    self.ti.get_macd,
                    symbol,
                    "daily",
                    series_type
                )
            else:
                return {"error": f"Unsupported indicator: {indicator}"}
            
            return {
                "symbol": symbol,
                "indicator": indicator.upper(),
                "data": data.to_dict() if hasattr(data, 'to_dict') else data,
                "meta_data": meta_data,
                "timestamp": datetime.now().isoformat(),
                "source": "alpha_vantage"
            }
            
        except Exception as e:
            logger.error(f"Error fetching technical indicators for {symbol}: {e}")
            return {"error": str(e), "symbol": symbol}
    
    def health_check(self) -> bool:
        """Check if the RAG service is healthy"""
        try:
            return (
                self.stock_universe is not None and
                vector_store is not None and
                self.executor is not None
            )
        except Exception:
            return False


# Global RAG service instance
rag_service = RAGService()
