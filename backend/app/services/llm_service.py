"""
LLM Service with Hugging Face integration for the Financial Advisor
"""
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from typing import Dict, List, Optional, Any, Union
import torch
import logging
from datetime import datetime
import asyncio
from concurrent.futures import ThreadPoolExecutor

from ..config.settings import settings

logger = logging.getLogger(__name__)


class LLMService:
    """Service for managing LLM operations with Hugging Face models"""
    
    def __init__(self):
        self.current_model_name = settings.default_llm_model
        self.finbert_model_name = settings.finbert_model
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Model configurations
        self.model_config = {
            "temperature": settings.llm_temperature,
            "top_p": settings.llm_top_p,
            "top_k": settings.llm_top_k,
            "max_tokens": settings.llm_max_tokens
        }
        
        # Model instances
        self.tokenizer = None
        self.model = None
        self.finbert_pipeline = None
        self.executor = ThreadPoolExecutor(max_workers=2)
        
        # Initialize models
        self._initialize_models()
    
    def _initialize_models(self):
        """Initialize the LLM models"""
        try:
            # Initialize main conversational model
            self._load_main_model(self.current_model_name)
            
            # Initialize FinBERT for financial sentiment analysis
            self._load_finbert_model()
            
            logger.info(f"LLM Service initialized with device: {self.device}")
        except Exception as e:
            logger.error(f"Failed to initialize LLM models: {e}")
            raise
    
    def _load_main_model(self, model_name: str):
        """Load the main conversational model"""
        try:
            logger.info(f"Loading model: {model_name}")
            
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                token=settings.huggingface_api_token,
                trust_remote_code=True
            )
            
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                token=settings.huggingface_api_token,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                device_map="auto" if self.device == "cuda" else None,
                trust_remote_code=True
            )
            
            # Add padding token if not present
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            self.current_model_name = model_name
            logger.info(f"Successfully loaded model: {model_name}")
            
        except Exception as e:
            logger.error(f"Failed to load model {model_name}: {e}")
            raise
    
    def _load_finbert_model(self):
        """Load FinBERT for financial sentiment analysis"""
        try:
            self.finbert_pipeline = pipeline(
                "sentiment-analysis",
                model=self.finbert_model_name,
                tokenizer=self.finbert_model_name,
                device=0 if self.device == "cuda" else -1
            )
            logger.info("FinBERT model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load FinBERT model: {e}")
            # Continue without FinBERT if it fails
            self.finbert_pipeline = None
    
    async def generate_response(
        self,
        prompt: str,
        context: Optional[str] = None,
        system_message: Optional[str] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """Generate a response using the current LLM model"""
        try:
            # Prepare the full prompt
            full_prompt = self._prepare_prompt(prompt, context, system_message)
            
            # Use thread executor for CPU-bound task
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                self.executor,
                self._generate_sync,
                full_prompt,
                kwargs
            )
            
            return {
                "response": result["text"],
                "confidence": result.get("confidence", 0.8),
                "model_used": self.current_model_name,
                "timestamp": datetime.now(),
                "tokens_used": result.get("tokens_used", 0)
            }
            
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            return {
                "response": "I apologize, but I'm experiencing technical difficulties. Please try again.",
                "confidence": 0.0,
                "model_used": self.current_model_name,
                "timestamp": datetime.now(),
                "error": str(e)
            }
    
    def _generate_sync(self, prompt: str, kwargs: Dict) -> Dict[str, Any]:
        """Synchronous generation method"""
        # Merge kwargs with default config
        generation_config = {**self.model_config, **kwargs}
        
        # Tokenize input
        inputs = self.tokenizer.encode(prompt, return_tensors="pt")
        if self.device == "cuda":
            inputs = inputs.to(self.device)
        
        # Generate response
        with torch.no_grad():
            outputs = self.model.generate(
                inputs,
                max_length=inputs.shape[1] + generation_config["max_tokens"],
                temperature=generation_config["temperature"],
                top_p=generation_config["top_p"],
                top_k=generation_config["top_k"],
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
                num_return_sequences=1
            )
        
        # Decode response
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Remove the input prompt from response
        response = response[len(prompt):].strip()
        
        return {
            "text": response,
            "tokens_used": outputs.shape[1] - inputs.shape[1],
            "confidence": 0.8  # Default confidence
        }
    
    def _prepare_prompt(
        self,
        user_message: str,
        context: Optional[str] = None,
        system_message: Optional[str] = None
    ) -> str:
        """Prepare the full prompt with context and system message"""
        
        if system_message is None:
            system_message = """You are a professional financial advisor AI assistant. 
            You provide helpful, accurate, and personalized financial advice based on the user's profile and goals. 
            Always be professional, clear, and focus on actionable recommendations."""
        
        prompt_parts = []
        
        if system_message:
            prompt_parts.append(f"System: {system_message}")
        
        if context:
            prompt_parts.append(f"Context: {context}")
        
        prompt_parts.append(f"User: {user_message}")
        prompt_parts.append("Assistant:")
        
        return "\n\n".join(prompt_parts)
    
    async def analyze_financial_sentiment(self, text: str) -> Dict[str, Any]:
        """Analyze financial sentiment using FinBERT"""
        if not self.finbert_pipeline:
            return {
                "sentiment": "neutral",
                "confidence": 0.0,
                "error": "FinBERT model not available"
            }
        
        try:
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                self.executor,
                self.finbert_pipeline,
                text
            )
            
            return {
                "sentiment": result[0]["label"].lower(),
                "confidence": result[0]["score"],
                "model_used": self.finbert_model_name
            }
            
        except Exception as e:
            logger.error(f"Error in sentiment analysis: {e}")
            return {
                "sentiment": "neutral",
                "confidence": 0.0,
                "error": str(e)
            }
    
    async def text_to_sql(self, natural_language_query: str, schema_info: str) -> Dict[str, Any]:
        """Convert natural language to SQL query"""
        try:
            system_message = f"""You are an expert SQL generator for a financial database. 
            Convert natural language queries to SQL based on the following schema:
            
            {schema_info}
            
            Rules:
            1. Only use tables and columns from the provided schema
            2. Generate safe, read-only SELECT queries
            3. Use proper SQL syntax and formatting
            4. Include appropriate WHERE clauses for data filtering
            5. Return only the SQL query without explanations"""
            
            prompt = f"Convert this to SQL: {natural_language_query}"
            
            result = await self.generate_response(
                prompt=prompt,
                system_message=system_message,
                max_tokens=200,
                temperature=0.1  # Lower temperature for more precise SQL
            )
            
            # Extract SQL from response
            sql_query = result["response"].strip()
            
            # Basic validation
            if not sql_query.upper().startswith("SELECT"):
                raise ValueError("Generated query is not a SELECT statement")
            
            return {
                "sql_query": sql_query,
                "confidence": result["confidence"],
                "natural_query": natural_language_query
            }
            
        except Exception as e:
            logger.error(f"Error in text-to-SQL conversion: {e}")
            return {
                "sql_query": None,
                "confidence": 0.0,
                "error": str(e),
                "natural_query": natural_language_query
            }
    
    def switch_model(self, model_name: str) -> bool:
        """Switch to a different model"""
        try:
            self._load_main_model(model_name)
            logger.info(f"Successfully switched to model: {model_name}")
            return True
        except Exception as e:
            logger.error(f"Failed to switch to model {model_name}: {e}")
            return False
    
    def update_config(self, **kwargs) -> Dict[str, Any]:
        """Update model configuration"""
        updated_config = {}
        
        for key, value in kwargs.items():
            if key in self.model_config:
                self.model_config[key] = value
                updated_config[key] = value
        
        logger.info(f"Updated model configuration: {updated_config}")
        return updated_config
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get current model information"""
        return {
            "current_model": self.current_model_name,
            "finbert_model": self.finbert_model_name,
            "device": self.device,
            "config": self.model_config,
            "finbert_available": self.finbert_pipeline is not None
        }
    
    def health_check(self) -> bool:
        """Check if the LLM service is healthy"""
        try:
            return (
                self.tokenizer is not None and 
                self.model is not None and
                self.executor is not None
            )
        except Exception:
            return False


# Global LLM service instance
llm_service = LLMService()
