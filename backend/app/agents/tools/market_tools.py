"""
Market Data Tools for the Financial Agent
"""
from typing import Dict, List, Optional, Any
from langchain.tools import BaseTool
from pydantic import BaseModel, Field
import logging

from ...services.rag_service import rag_service
from ...utils.stock_universe import stock_universe

logger = logging.getLogger(__name__)


class StockDataInput(BaseModel):
    """Input for stock data tool"""
    symbol: str = Field(description="Stock symbol to get data for")
    data_type: str = Field(default="daily", description="Type of data: daily, weekly, monthly, intraday")


class StockDataTool(BaseTool):
    """Tool for getting stock market data"""
    name = "stock_data"
    description = "Get stock market data including price, volume, and historical information"
    args_schema = StockDataInput
    
    async def _arun(self, symbol: str, data_type: str = "daily") -> str:
        """Get stock data"""
        try:
            # Validate stock is approved
            if not stock_universe.is_approved_stock(symbol.upper()):
                approved_alternatives = stock_universe.suggest_alternatives(symbol, 3)
                return f"Stock {symbol.upper()} is not in approved universe. Consider these alternatives: {', '.join(approved_alternatives)}"
            
            stock_data = await rag_service.get_stock_data(symbol.upper(), data_type)
            
            if "error" in stock_data:
                return f"Error getting stock data: {stock_data['error']}"
            
            # Format stock data
            if stock_data.get("data"):
                formatted_data = f"Stock Data for {symbol.upper()} ({data_type}):\n"
                formatted_data += f"Source: {stock_data.get('source', 'Unknown')}\n"
                formatted_data += f"Timestamp: {stock_data.get('timestamp', 'Unknown')}\n"
                
                # Add sample data points
                data = stock_data["data"]
                if isinstance(data, dict) and data:
                    formatted_data += f"Data points available: {len(data)} records\n"
                    formatted_data += "Recent data summary included in analysis"
                else:
                    formatted_data += "Data retrieved successfully"
                
                return formatted_data
            else:
                return f"No data available for {symbol.upper()}"
                
        except Exception as e:
            logger.error(f"Error getting stock data: {e}")
            return f"Error getting stock data: {str(e)}"
    
    def _run(self, symbol: str, data_type: str = "daily") -> str:
        """Synchronous version (not implemented)"""
        return "This tool requires async execution"


class SectorPerformanceInput(BaseModel):
    """Input for sector performance tool"""
    pass  # No input parameters needed


class SectorPerformanceTool(BaseTool):
    """Tool for getting sector performance data"""
    name = "sector_performance"
    description = "Get sector performance data and market trends"
    args_schema = SectorPerformanceInput
    
    async def _arun(self) -> str:
        """Get sector performance"""
        try:
            sector_data = await rag_service.get_sector_performance()
            
            if "error" in sector_data:
                return f"Error getting sector performance: {sector_data['error']}"
            
            # Format sector performance data
            if sector_data.get("sector_performance"):
                formatted_data = "Sector Performance Analysis:\n"
                formatted_data += f"Source: {sector_data.get('source', 'Alpha Vantage')}\n"
                formatted_data += f"Timestamp: {sector_data.get('timestamp', 'Unknown')}\n"
                formatted_data += "Sector performance data retrieved and available for analysis\n"
                
                # Add summary if available
                perf_data = sector_data["sector_performance"]
                if isinstance(perf_data, dict):
                    formatted_data += f"Sectors analyzed: {len(perf_data)} sectors"
                
                return formatted_data
            else:
                return "No sector performance data available"
                
        except Exception as e:
            logger.error(f"Error getting sector performance: {e}")
            return f"Error getting sector performance: {str(e)}"
    
    def _run(self) -> str:
        """Synchronous version (not implemented)"""
        return "This tool requires async execution"


class TechnicalIndicatorsInput(BaseModel):
    """Input for technical indicators tool"""
    symbol: str = Field(description="Stock symbol to get technical indicators for")
    indicator: str = Field(default="SMA", description="Technical indicator: SMA, EMA, RSI, MACD")
    time_period: int = Field(default=20, description="Time period for the indicator")


class TechnicalIndicatorsTool(BaseTool):
    """Tool for getting technical indicators"""
    name = "technical_indicators"
    description = "Get technical indicators like SMA, EMA, RSI, MACD for stocks"
    args_schema = TechnicalIndicatorsInput
    
    async def _arun(self, symbol: str, indicator: str = "SMA", time_period: int = 20) -> str:
        """Get technical indicators"""
        try:
            # Validate stock is approved
            if not stock_universe.is_approved_stock(symbol.upper()):
                approved_alternatives = stock_universe.suggest_alternatives(symbol, 3)
                return f"Stock {symbol.upper()} is not in approved universe. Consider these alternatives: {', '.join(approved_alternatives)}"
            
            tech_data = await rag_service.get_technical_indicators(
                symbol.upper(), 
                indicator.upper(), 
                time_period=time_period
            )
            
            if "error" in tech_data:
                return f"Error getting technical indicators: {tech_data['error']}"
            
            # Format technical indicator data
            if tech_data.get("data"):
                formatted_data = f"Technical Indicator {indicator.upper()} for {symbol.upper()}:\n"
                formatted_data += f"Time Period: {time_period}\n"
                formatted_data += f"Source: {tech_data.get('source', 'Alpha Vantage')}\n"
                formatted_data += f"Timestamp: {tech_data.get('timestamp', 'Unknown')}\n"
                
                # Add data summary
                data = tech_data["data"]
                if isinstance(data, dict) and data:
                    formatted_data += f"Data points: {len(data)} records\n"
                    formatted_data += f"Technical analysis data available for {indicator.upper()}"
                
                return formatted_data
            else:
                return f"No technical indicator data available for {symbol.upper()}"
                
        except Exception as e:
            logger.error(f"Error getting technical indicators: {e}")
            return f"Error getting technical indicators: {str(e)}"
    
    def _run(self, symbol: str, indicator: str = "SMA", time_period: int = 20) -> str:
        """Synchronous version (not implemented)"""
        return "This tool requires async execution"


class StockUniverseInput(BaseModel):
    """Input for stock universe tool"""
    sector: Optional[str] = Field(default=None, description="Specific sector to get stocks from")


class StockUniverseTool(BaseTool):
    """Tool for getting approved stocks from the stock universe"""
    name = "stock_universe"
    description = "Get list of approved stocks, optionally filtered by sector"
    args_schema = StockUniverseInput
    
    async def _arun(self, sector: Optional[str] = None) -> str:
        """Get approved stocks"""
        try:
            if sector:
                stocks = stock_universe.get_stocks_by_sector(sector.title())
                if stocks:
                    return f"Approved stocks in {sector.title()} sector: {', '.join(stocks)}"
                else:
                    available_sectors = stock_universe.get_all_sectors()
                    return f"No stocks found for sector '{sector}'. Available sectors: {', '.join(available_sectors)}"
            else:
                all_stocks = stock_universe.get_approved_stocks()
                sectors = stock_universe.get_all_sectors()
                
                formatted_info = f"Stock Universe Summary:\n"
                formatted_info += f"Total approved stocks: {len(all_stocks)}\n"
                formatted_info += f"Available sectors: {', '.join(sectors)}\n"
                formatted_info += f"Sample stocks: {', '.join(all_stocks[:10])}"
                if len(all_stocks) > 10:
                    formatted_info += f" ... and {len(all_stocks) - 10} more"
                
                return formatted_info
                
        except Exception as e:
            logger.error(f"Error getting stock universe: {e}")
            return f"Error getting stock universe: {str(e)}"
    
    def _run(self, sector: Optional[str] = None) -> str:
        """Synchronous version"""
        try:
            if sector:
                stocks = stock_universe.get_stocks_by_sector(sector.title())
                if stocks:
                    return f"Approved stocks in {sector.title()} sector: {', '.join(stocks)}"
                else:
                    available_sectors = stock_universe.get_all_sectors()
                    return f"No stocks found for sector '{sector}'. Available sectors: {', '.join(available_sectors)}"
            else:
                all_stocks = stock_universe.get_approved_stocks()
                sectors = stock_universe.get_all_sectors()
                
                formatted_info = f"Stock Universe Summary:\n"
                formatted_info += f"Total approved stocks: {len(all_stocks)}\n"
                formatted_info += f"Available sectors: {', '.join(sectors)}\n"
                formatted_info += f"Sample stocks: {', '.join(all_stocks[:10])}"
                if len(all_stocks) > 10:
                    formatted_info += f" ... and {len(all_stocks) - 10} more"
                
                return formatted_info
        except Exception as e:
            return f"Error getting stock universe: {str(e)}"


class ValidateStockInput(BaseModel):
    """Input for stock validation tool"""
    symbols: List[str] = Field(description="List of stock symbols to validate")


class ValidateStockTool(BaseTool):
    """Tool for validating stocks against the approved universe"""
    name = "validate_stocks"
    description = "Validate stock symbols against the approved stock universe"
    args_schema = ValidateStockInput
    
    async def _arun(self, symbols: List[str]) -> str:
        """Validate stocks"""
        try:
            validation_result = stock_universe.validate_stock_list(symbols)
            
            formatted_result = "Stock Validation Results:\n"
            formatted_result += f"Total requested: {validation_result['total_requested']}\n"
            formatted_result += f"Approval rate: {validation_result['approval_rate']:.1%}\n"
            
            if validation_result['approved']:
                formatted_result += f"Approved stocks: {', '.join(validation_result['approved'])}\n"
            
            if validation_result['rejected']:
                formatted_result += f"Rejected stocks: {', '.join(validation_result['rejected'])}\n"
                
                # Suggest alternatives for rejected stocks
                alternatives = []
                for rejected_stock in validation_result['rejected'][:3]:  # Limit to 3
                    alts = stock_universe.suggest_alternatives(rejected_stock, 2)
                    alternatives.extend(alts)
                
                if alternatives:
                    formatted_result += f"Suggested alternatives: {', '.join(set(alternatives))}"
            
            return formatted_result
            
        except Exception as e:
            logger.error(f"Error validating stocks: {e}")
            return f"Error validating stocks: {str(e)}"
    
    def _run(self, symbols: List[str]) -> str:
        """Synchronous version"""
        try:
            validation_result = stock_universe.validate_stock_list(symbols)
            
            formatted_result = "Stock Validation Results:\n"
            formatted_result += f"Total requested: {validation_result['total_requested']}\n"
            formatted_result += f"Approval rate: {validation_result['approval_rate']:.1%}\n"
            
            if validation_result['approved']:
                formatted_result += f"Approved stocks: {', '.join(validation_result['approved'])}\n"
            
            if validation_result['rejected']:
                formatted_result += f"Rejected stocks: {', '.join(validation_result['rejected'])}\n"
                
                # Suggest alternatives for rejected stocks
                alternatives = []
                for rejected_stock in validation_result['rejected'][:3]:  # Limit to 3
                    alts = stock_universe.suggest_alternatives(rejected_stock, 2)
                    alternatives.extend(alts)
                
                if alternatives:
                    formatted_result += f"Suggested alternatives: {', '.join(set(alternatives))}"
            
            return formatted_result
        except Exception as e:
            return f"Error validating stocks: {str(e)}"


# List of all market tools
market_tools = [
    StockDataTool(),
    SectorPerformanceTool(),
    TechnicalIndicatorsTool(),
    StockUniverseTool(),
    ValidateStockTool()
]
