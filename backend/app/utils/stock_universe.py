"""
Stock Universe Management - Controls approved stocks for recommendations
"""
import json
import logging
from typing import List, Dict, Set, Optional
from pathlib import Path
from datetime import datetime

from ..config.settings import settings

logger = logging.getLogger(__name__)


class StockUniverse:
    """Manages the approved stock universe for financial recommendations"""
    
    def __init__(self):
        self.approved_stocks_file = Path(settings.approved_stocks_file)
        self.approved_stocks: Set[str] = set()
        self.sectors: Dict[str, List[str]] = {}
        self.stock_to_sector: Dict[str, str] = {}
        self.last_updated: Optional[str] = None
        
        # Load approved stocks
        self._load_approved_stocks()
    
    def _load_approved_stocks(self):
        """Load approved stocks from JSON file"""
        try:
            if not self.approved_stocks_file.exists():
                logger.warning(f"Approved stocks file not found: {self.approved_stocks_file}")
                self._create_default_stock_universe()
                return
            
            with open(self.approved_stocks_file, 'r') as f:
                data = json.load(f)
            
            # Load approved stocks
            self.approved_stocks = set(data.get("approved_stocks", []))
            
            # Load sectors
            self.sectors = data.get("sectors", {})
            
            # Create reverse mapping (stock -> sector)
            self.stock_to_sector = {}
            for sector, stocks in self.sectors.items():
                for stock in stocks:
                    self.stock_to_sector[stock] = sector
            
            self.last_updated = data.get("last_updated")
            
            logger.info(f"Loaded {len(self.approved_stocks)} approved stocks from {len(self.sectors)} sectors")
            
        except Exception as e:
            logger.error(f"Error loading approved stocks: {e}")
            self._create_default_stock_universe()
    
    def _create_default_stock_universe(self):
        """Create a default stock universe if file doesn't exist"""
        default_data = {
            "approved_stocks": [
                "AAPL", "MSFT", "GOOGL", "AMZN", "TSLA", "META", "NVDA", "NFLX", "ADBE", "CRM",
                "ORCL", "IBM", "INTC", "AMD", "QCOM", "AVGO", "TXN", "MU", "AMAT", "LRCX",
                "JPM", "BAC", "WFC", "GS", "MS", "C", "USB", "PNC", "TFC", "COF",
                "JNJ", "PFE", "UNH", "ABBV", "MRK", "TMO", "ABT", "DHR", "BMY", "AMGN",
                "XOM", "CVX", "COP", "SLB", "EOG", "KMI", "OKE", "WMB", "PSX", "VLO",
                "WMT", "HD", "PG", "KO", "PEP"
            ],
            "sectors": {
                "Technology": ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "NFLX", "ADBE", "CRM", "ORCL", "IBM", "INTC", "AMD", "QCOM", "AVGO", "TXN", "MU", "AMAT", "LRCX"],
                "Financial": ["JPM", "BAC", "WFC", "GS", "MS", "C", "USB", "PNC", "TFC", "COF"],
                "Healthcare": ["JNJ", "PFE", "UNH", "ABBV", "MRK", "TMO", "ABT", "DHR", "BMY", "AMGN"],
                "Energy": ["XOM", "CVX", "COP", "SLB", "EOG", "KMI", "OKE", "WMB", "PSX", "VLO"],
                "Consumer": ["WMT", "HD", "PG", "KO", "PEP", "TSLA"]
            },
            "last_updated": "2024-01-01",
            "total_count": 55
        }
        
        try:
            # Create directory if it doesn't exist
            self.approved_stocks_file.parent.mkdir(parents=True, exist_ok=True)
            
            # Write default data
            with open(self.approved_stocks_file, 'w') as f:
                json.dump(default_data, f, indent=2)
            
            # Load the default data
            self.approved_stocks = set(default_data["approved_stocks"])
            self.sectors = default_data["sectors"]
            
            # Create reverse mapping
            self.stock_to_sector = {}
            for sector, stocks in self.sectors.items():
                for stock in stocks:
                    self.stock_to_sector[stock] = sector
            
            self.last_updated = default_data["last_updated"]
            
            logger.info("Created default stock universe")
            
        except Exception as e:
            logger.error(f"Error creating default stock universe: {e}")
    
    def is_approved_stock(self, symbol: str) -> bool:
        """Check if a stock symbol is in the approved universe"""
        return symbol.upper() in self.approved_stocks
    
    def get_approved_stocks(self) -> List[str]:
        """Get list of all approved stocks"""
        return sorted(list(self.approved_stocks))
    
    def get_stocks_by_sector(self, sector: str) -> List[str]:
        """Get stocks in a specific sector"""
        return self.sectors.get(sector, [])
    
    def get_stock_sector(self, symbol: str) -> Optional[str]:
        """Get the sector for a specific stock"""
        return self.stock_to_sector.get(symbol.upper())
    
    def get_all_sectors(self) -> List[str]:
        """Get list of all sectors"""
        return list(self.sectors.keys())
    
    def validate_stock_list(self, symbols: List[str]) -> Dict[str, List[str]]:
        """Validate a list of stock symbols against approved universe"""
        approved = []
        rejected = []
        
        for symbol in symbols:
            if self.is_approved_stock(symbol):
                approved.append(symbol.upper())
            else:
                rejected.append(symbol.upper())
        
        return {
            "approved": approved,
            "rejected": rejected,
            "total_requested": len(symbols),
            "approval_rate": len(approved) / len(symbols) if symbols else 0
        }
    
    def get_sector_diversification(self, symbols: List[str]) -> Dict[str, Any]:
        """Analyze sector diversification of a stock list"""
        sector_counts = {}
        unknown_stocks = []
        
        for symbol in symbols:
            if self.is_approved_stock(symbol):
                sector = self.get_stock_sector(symbol)
                if sector:
                    sector_counts[sector] = sector_counts.get(sector, 0) + 1
                else:
                    unknown_stocks.append(symbol)
            else:
                unknown_stocks.append(symbol)
        
        total_stocks = len(symbols) - len(unknown_stocks)
        
        return {
            "sector_distribution": sector_counts,
            "diversification_score": len(sector_counts) / len(self.sectors) if self.sectors else 0,
            "total_approved_stocks": total_stocks,
            "unknown_stocks": unknown_stocks,
            "concentration_risk": max(sector_counts.values()) / total_stocks if total_stocks > 0 else 0
        }
    
    def suggest_alternatives(self, rejected_symbol: str, count: int = 3) -> List[str]:
        """Suggest alternative approved stocks"""
        # Simple suggestion: return random stocks from the same sector if possible
        # In a real implementation, this could use similarity metrics
        
        suggestions = []
        
        # Try to find stocks from all sectors for diversity
        stocks_per_sector = max(1, count // len(self.sectors))
        
        for sector, stocks in self.sectors.items():
            sector_suggestions = stocks[:stocks_per_sector]
            suggestions.extend(sector_suggestions)
            
            if len(suggestions) >= count:
                break
        
        return suggestions[:count]
    
    def get_universe_stats(self) -> Dict[str, Any]:
        """Get statistics about the stock universe"""
        return {
            "total_stocks": len(self.approved_stocks),
            "total_sectors": len(self.sectors),
            "stocks_per_sector": {sector: len(stocks) for sector, stocks in self.sectors.items()},
            "last_updated": self.last_updated,
            "largest_sector": max(self.sectors.keys(), key=lambda x: len(self.sectors[x])) if self.sectors else None,
            "smallest_sector": min(self.sectors.keys(), key=lambda x: len(self.sectors[x])) if self.sectors else None
        }
    
    def add_stock(self, symbol: str, sector: str) -> bool:
        """Add a new stock to the approved universe"""
        try:
            symbol = symbol.upper()
            
            # Add to approved stocks
            self.approved_stocks.add(symbol)
            
            # Add to sector
            if sector not in self.sectors:
                self.sectors[sector] = []
            
            if symbol not in self.sectors[sector]:
                self.sectors[sector].append(symbol)
            
            # Update reverse mapping
            self.stock_to_sector[symbol] = sector
            
            # Save to file
            self._save_to_file()
            
            logger.info(f"Added stock {symbol} to sector {sector}")
            return True
            
        except Exception as e:
            logger.error(f"Error adding stock {symbol}: {e}")
            return False
    
    def remove_stock(self, symbol: str) -> bool:
        """Remove a stock from the approved universe"""
        try:
            symbol = symbol.upper()
            
            if symbol not in self.approved_stocks:
                return False
            
            # Remove from approved stocks
            self.approved_stocks.remove(symbol)
            
            # Remove from sector
            sector = self.stock_to_sector.get(symbol)
            if sector and sector in self.sectors:
                if symbol in self.sectors[sector]:
                    self.sectors[sector].remove(symbol)
            
            # Remove from reverse mapping
            if symbol in self.stock_to_sector:
                del self.stock_to_sector[symbol]
            
            # Save to file
            self._save_to_file()
            
            logger.info(f"Removed stock {symbol}")
            return True
            
        except Exception as e:
            logger.error(f"Error removing stock {symbol}: {e}")
            return False
    
    def _save_to_file(self):
        """Save current universe to file"""
        try:
            data = {
                "approved_stocks": sorted(list(self.approved_stocks)),
                "sectors": {sector: sorted(stocks) for sector, stocks in self.sectors.items()},
                "last_updated": datetime.now().isoformat(),
                "total_count": len(self.approved_stocks)
            }
            
            with open(self.approved_stocks_file, 'w') as f:
                json.dump(data, f, indent=2)
                
        except Exception as e:
            logger.error(f"Error saving stock universe: {e}")
    
    def reload(self):
        """Reload the stock universe from file"""
        self._load_approved_stocks()


# Global stock universe instance
stock_universe = StockUniverse()
