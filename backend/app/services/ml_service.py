"""
ML Service for loading and using traditional ML models (pickle files)
"""
import pickle
import joblib
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Any, Union, Tuple
import logging
from pathlib import Path
from datetime import datetime
import asyncio
from concurrent.futures import ThreadPoolExecutor

from ..config.settings import settings

logger = logging.getLogger(__name__)


class MLService:
    """Service for managing traditional ML models and predictions"""
    
    def __init__(self):
        self.models_directory = Path("./backend/data/ml_models")
        self.models_directory.mkdir(parents=True, exist_ok=True)
        
        # Model storage
        self.models = {}
        self.scalers = {}
        self.encoders = {}
        
        # Thread executor for CPU-bound tasks
        self.executor = ThreadPoolExecutor(max_workers=2)
        
        # Model configurations
        self.model_configs = {
            "insurance": {
                "model_file": "insurance_model.pkl",
                "scaler_file": "insurance_scaler.pkl",
                "encoder_file": "insurance_encoder.pkl",
                "features": ["age", "income", "health_score", "plan_type"],
                "target": "premium_amount"
            },
            "spender_classification": {
                "model_file": "kmeans_spender_model.pkl",
                "scaler_file": "spender_scaler.pkl",
                "features": ["income", "expenses", "savings_rate"],
                "target": "spender_category"
            },
            "timeseries_stock": {
                "model_file": "timeseries_stock_model.pkl",
                "features": ["historical_prices", "volume", "technical_indicators"],
                "target": "future_price"
            },
            "portfolio_forecast": {
                "model_file": "portfolio_forecast_model.pkl",
                "features": ["portfolio_value", "allocation", "market_indicators"],
                "target": "future_portfolio_value"
            }
        }
        
        # Load available models
        self._load_available_models()
    
    def _load_available_models(self):
        """Load all available ML models from disk"""
        for model_name, config in self.model_configs.items():
            try:
                self._load_model(model_name, config)
            except Exception as e:
                logger.warning(f"Could not load model {model_name}: {e}")
                # Create placeholder models for demonstration
                self._create_placeholder_model(model_name, config)
    
    def _load_model(self, model_name: str, config: Dict[str, Any]):
        """Load a specific model and its associated files"""
        model_path = self.models_directory / config["model_file"]
        
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        # Load main model
        try:
            with open(model_path, 'rb') as f:
                self.models[model_name] = pickle.load(f)
        except:
            # Try joblib if pickle fails
            self.models[model_name] = joblib.load(model_path)
        
        # Load scaler if specified
        if "scaler_file" in config:
            scaler_path = self.models_directory / config["scaler_file"]
            if scaler_path.exists():
                try:
                    with open(scaler_path, 'rb') as f:
                        self.scalers[model_name] = pickle.load(f)
                except:
                    self.scalers[model_name] = joblib.load(scaler_path)
        
        # Load encoder if specified
        if "encoder_file" in config:
            encoder_path = self.models_directory / config["encoder_file"]
            if encoder_path.exists():
                try:
                    with open(encoder_path, 'rb') as f:
                        self.encoders[model_name] = pickle.load(f)
                except:
                    self.encoders[model_name] = joblib.load(encoder_path)
        
        logger.info(f"Successfully loaded model: {model_name}")
    
    def _create_placeholder_model(self, model_name: str, config: Dict[str, Any]):
        """Create placeholder models for demonstration purposes"""
        from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
        from sklearn.cluster import KMeans
        from sklearn.preprocessing import StandardScaler, LabelEncoder
        
        logger.info(f"Creating placeholder model for: {model_name}")
        
        if model_name == "insurance":
            # Create a simple insurance premium prediction model
            self.models[model_name] = RandomForestRegressor(n_estimators=10, random_state=42)
            self.scalers[model_name] = StandardScaler()
            self.encoders[model_name] = LabelEncoder()
            
            # Fit with dummy data
            dummy_data = np.array([[25, 50000, 80, 0], [35, 75000, 70, 1], [45, 100000, 60, 2]])
            dummy_target = np.array([1200, 1800, 2500])
            
            # Fit scaler and encoder
            self.scalers[model_name].fit(dummy_data[:, :-1])  # Exclude categorical feature
            self.encoders[model_name].fit(dummy_data[:, -1])  # Categorical feature
            
            # Transform data and fit model
            scaled_features = self.scalers[model_name].transform(dummy_data[:, :-1])
            encoded_categorical = self.encoders[model_name].transform(dummy_data[:, -1]).reshape(-1, 1)
            final_features = np.hstack([scaled_features, encoded_categorical])
            
            self.models[model_name].fit(final_features, dummy_target)
            
        elif model_name == "spender_classification":
            # Create a K-means clustering model for spender classification
            self.models[model_name] = KMeans(n_clusters=3, random_state=42)
            self.scalers[model_name] = StandardScaler()
            
            # Fit with dummy data
            dummy_data = np.array([[30000, 20000, 0.33], [60000, 45000, 0.25], [100000, 60000, 0.40]])
            
            self.scalers[model_name].fit(dummy_data)
            scaled_data = self.scalers[model_name].transform(dummy_data)
            self.models[model_name].fit(scaled_data)
            
        elif model_name in ["timeseries_stock", "portfolio_forecast"]:
            # Create simple regression models for forecasting
            self.models[model_name] = RandomForestRegressor(n_estimators=10, random_state=42)
            
            # Fit with dummy data
            dummy_features = np.random.rand(50, 5)
            dummy_target = np.random.rand(50)
            self.models[model_name].fit(dummy_features, dummy_target)
    
    async def predict_insurance_premium(self, age: int, income: float, health_score: float, plan_type: str) -> Dict[str, Any]:
        """Predict insurance premium based on user features"""
        try:
            if "insurance" not in self.models:
                return {"error": "Insurance model not available"}
            
            # Prepare input data
            input_data = {
                "age": age,
                "income": income,
                "health_score": health_score,
                "plan_type": plan_type
            }
            
            # Convert plan_type to numeric if encoder is available
            plan_type_encoded = 0  # Default
            if "insurance" in self.encoders:
                try:
                    # Map plan types to numbers for the placeholder model
                    plan_mapping = {"basic": 0, "standard": 1, "premium": 2}
                    plan_type_encoded = plan_mapping.get(plan_type.lower(), 0)
                except:
                    plan_type_encoded = 0
            
            # Create feature array
            features = np.array([[age, income, health_score, plan_type_encoded]])
            
            # Scale features if scaler is available
            if "insurance" in self.scalers:
                scaled_features = self.scalers["insurance"].transform(features[:, :-1])
                features = np.hstack([scaled_features, features[:, -1:]])
            
            # Make prediction
            loop = asyncio.get_event_loop()
            prediction = await loop.run_in_executor(
                self.executor,
                self.models["insurance"].predict,
                features
            )
            
            premium = float(prediction[0])
            
            # Calculate confidence based on model type
            confidence = 0.85  # Placeholder confidence
            
            return {
                "model_type": "insurance",
                "prediction_result": {
                    "predicted_premium": premium,
                    "risk_category": self._categorize_insurance_risk(age, health_score),
                    "plan_type": plan_type
                },
                "confidence_score": confidence,
                "input_features": input_data,
                "created_at": datetime.now()
            }
            
        except Exception as e:
            logger.error(f"Error in insurance prediction: {e}")
            return {"error": str(e), "model_type": "insurance"}
    
    async def classify_spender_type(self, income: float, expenses: float, savings_rate: float) -> Dict[str, Any]:
        """Classify user as conservative, moderate, or aggressive spender"""
        try:
            if "spender_classification" not in self.models:
                return {"error": "Spender classification model not available"}
            
            # Prepare input data
            input_data = {
                "income": income,
                "expenses": expenses,
                "savings_rate": savings_rate
            }
            
            # Create feature array
            features = np.array([[income, expenses, savings_rate]])
            
            # Scale features if scaler is available
            if "spender_classification" in self.scalers:
                features = self.scalers["spender_classification"].transform(features)
            
            # Make prediction
            loop = asyncio.get_event_loop()
            cluster = await loop.run_in_executor(
                self.executor,
                self.models["spender_classification"].predict,
                features
            )
            
            # Map cluster to spender type
            spender_types = {0: "conservative", 1: "moderate", 2: "aggressive"}
            spender_type = spender_types.get(cluster[0], "moderate")
            
            # Calculate additional insights
            expense_ratio = expenses / income if income > 0 else 0
            
            return {
                "model_type": "spender_classification",
                "prediction_result": {
                    "spender_category": spender_type,
                    "cluster_id": int(cluster[0]),
                    "expense_ratio": expense_ratio,
                    "savings_rate": savings_rate,
                    "financial_health_score": self._calculate_financial_health(expense_ratio, savings_rate)
                },
                "confidence_score": 0.80,
                "input_features": input_data,
                "created_at": datetime.now()
            }
            
        except Exception as e:
            logger.error(f"Error in spender classification: {e}")
            return {"error": str(e), "model_type": "spender_classification"}
    
    async def forecast_stock_price(self, symbol: str, historical_data: List[float], days_ahead: int = 30) -> Dict[str, Any]:
        """Forecast stock price using time series model"""
        try:
            if "timeseries_stock" not in self.models:
                return {"error": "Time series stock model not available"}
            
            # Prepare input data
            input_data = {
                "symbol": symbol,
                "historical_data": historical_data,
                "days_ahead": days_ahead
            }
            
            # Create features from historical data
            features = self._create_time_series_features(historical_data)
            
            # Make prediction
            loop = asyncio.get_event_loop()
            prediction = await loop.run_in_executor(
                self.executor,
                self.models["timeseries_stock"].predict,
                features.reshape(1, -1)
            )
            
            predicted_price = float(prediction[0])
            current_price = historical_data[-1] if historical_data else 100.0
            price_change = ((predicted_price - current_price) / current_price) * 100
            
            return {
                "model_type": "timeseries_stock",
                "prediction_result": {
                    "symbol": symbol,
                    "predicted_price": predicted_price,
                    "current_price": current_price,
                    "price_change_percent": price_change,
                    "forecast_horizon_days": days_ahead,
                    "trend": "bullish" if price_change > 0 else "bearish"
                },
                "confidence_score": 0.75,
                "input_features": input_data,
                "created_at": datetime.now()
            }
            
        except Exception as e:
            logger.error(f"Error in stock price forecasting: {e}")
            return {"error": str(e), "model_type": "timeseries_stock"}
    
    async def forecast_portfolio_value(self, portfolio_data: Dict[str, Any]) -> Dict[str, Any]:
        """Forecast portfolio value using portfolio forecast model"""
        try:
            if "portfolio_forecast" not in self.models:
                return {"error": "Portfolio forecast model not available"}
            
            # Extract features from portfolio data
            current_value = portfolio_data.get("current_value", 100000)
            allocation = portfolio_data.get("allocation", {"stocks": 0.6, "bonds": 0.3, "cash": 0.1})
            
            # Create feature array
            features = np.array([
                current_value,
                allocation.get("stocks", 0.6),
                allocation.get("bonds", 0.3),
                allocation.get("cash", 0.1),
                portfolio_data.get("risk_score", 0.5)
            ])
            
            # Make prediction
            loop = asyncio.get_event_loop()
            prediction = await loop.run_in_executor(
                self.executor,
                self.models["portfolio_forecast"].predict,
                features.reshape(1, -1)
            )
            
            forecasted_value = float(prediction[0]) * current_value  # Scale by current value
            expected_return = ((forecasted_value - current_value) / current_value) * 100
            
            return {
                "model_type": "portfolio_forecast",
                "prediction_result": {
                    "current_portfolio_value": current_value,
                    "forecasted_portfolio_value": forecasted_value,
                    "expected_return_percent": expected_return,
                    "allocation": allocation,
                    "risk_assessment": self._assess_portfolio_risk(allocation, expected_return)
                },
                "confidence_score": 0.70,
                "input_features": portfolio_data,
                "created_at": datetime.now()
            }
            
        except Exception as e:
            logger.error(f"Error in portfolio forecasting: {e}")
            return {"error": str(e), "model_type": "portfolio_forecast"}
    
    def _categorize_insurance_risk(self, age: int, health_score: float) -> str:
        """Categorize insurance risk based on age and health score"""
        if age < 30 and health_score > 80:
            return "low"
        elif age < 50 and health_score > 60:
            return "medium"
        else:
            return "high"
    
    def _calculate_financial_health(self, expense_ratio: float, savings_rate: float) -> float:
        """Calculate financial health score"""
        # Simple scoring: lower expense ratio and higher savings rate = better health
        health_score = (1 - expense_ratio) * 0.6 + savings_rate * 0.4
        return min(max(health_score * 100, 0), 100)  # Scale to 0-100
    
    def _create_time_series_features(self, historical_data: List[float]) -> np.ndarray:
        """Create features from time series data"""
        if len(historical_data) < 5:
            # Pad with zeros if insufficient data
            historical_data = historical_data + [0] * (5 - len(historical_data))
        
        # Take last 5 values as features
        features = np.array(historical_data[-5:])
        return features
    
    def _assess_portfolio_risk(self, allocation: Dict[str, float], expected_return: float) -> str:
        """Assess portfolio risk based on allocation and expected return"""
        stock_weight = allocation.get("stocks", 0.6)
        
        if stock_weight > 0.8:
            return "high"
        elif stock_weight > 0.5:
            return "medium"
        else:
            return "low"
    
    def get_model_info(self, model_name: Optional[str] = None) -> Dict[str, Any]:
        """Get information about loaded models"""
        if model_name:
            if model_name not in self.models:
                return {"error": f"Model {model_name} not found"}
            
            return {
                "model_name": model_name,
                "model_type": type(self.models[model_name]).__name__,
                "has_scaler": model_name in self.scalers,
                "has_encoder": model_name in self.encoders,
                "features": self.model_configs.get(model_name, {}).get("features", []),
                "target": self.model_configs.get(model_name, {}).get("target", "unknown")
            }
        else:
            return {
                "available_models": list(self.models.keys()),
                "total_models": len(self.models),
                "models_with_scalers": list(self.scalers.keys()),
                "models_with_encoders": list(self.encoders.keys())
            }
    
    def health_check(self) -> bool:
        """Check if the ML service is healthy"""
        try:
            return len(self.models) > 0 and self.executor is not None
        except Exception:
            return False


# Global ML service instance
ml_service = MLService()
