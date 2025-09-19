"""
Agent Memory Service for learning user preferences and patterns
"""
from typing import Dict, List, Optional, Any, Tuple
import logging
from datetime import datetime, timedelta
import json
from collections import defaultdict
import asyncio

from sqlalchemy.orm import Session
from ..config.database import get_db
from ..models.database_models import AgentMemory, User, Conversation
from ..models.pydantic_models import AgentMemoryCreate

logger = logging.getLogger(__name__)


class AgentMemoryService:
    """Service for managing agent memory and learning user preferences"""
    
    def __init__(self):
        self.memory_types = {
            "preference": "User preferences and choices",
            "pattern": "Behavioral patterns and habits",
            "insight": "Generated insights about user",
            "goal": "User goals and objectives",
            "risk_profile": "Risk tolerance and investment style",
            "interaction": "Interaction patterns and feedback",
            "context": "Contextual information for conversations"
        }
        
        # Memory decay factors (how quickly memories fade)
        self.decay_factors = {
            "preference": 0.95,  # Preferences decay slowly
            "pattern": 0.90,     # Patterns decay moderately
            "insight": 0.85,     # Insights decay faster
            "goal": 0.98,        # Goals are very persistent
            "risk_profile": 0.92, # Risk profiles change slowly
            "interaction": 0.80,  # Interactions decay quickly
            "context": 0.70      # Context is short-term
        }
        
        # Confidence thresholds
        self.confidence_thresholds = {
            "high": 0.8,
            "medium": 0.6,
            "low": 0.4
        }
    
    async def store_memory(
        self,
        user_id: int,
        memory_type: str,
        key: str,
        value: Dict[str, Any],
        confidence: float = 1.0,
        db: Optional[Session] = None
    ) -> bool:
        """Store a memory for a user"""
        try:
            if db is None:
                db = next(get_db())
            
            # Check if memory already exists
            existing_memory = db.query(AgentMemory).filter(
                AgentMemory.user_id == user_id,
                AgentMemory.memory_type == memory_type,
                AgentMemory.key == key
            ).first()
            
            if existing_memory:
                # Update existing memory
                existing_memory.value = value
                existing_memory.confidence = confidence
                existing_memory.usage_count += 1
                existing_memory.last_used = datetime.now()
            else:
                # Create new memory
                new_memory = AgentMemory(
                    user_id=user_id,
                    memory_type=memory_type,
                    key=key,
                    value=value,
                    confidence=confidence,
                    usage_count=1,
                    last_used=datetime.now(),
                    created_at=datetime.now()
                )
                db.add(new_memory)
            
            db.commit()
            logger.info(f"Stored memory for user {user_id}: {memory_type}/{key}")
            return True
            
        except Exception as e:
            logger.error(f"Error storing memory: {e}")
            if db:
                db.rollback()
            return False
        finally:
            if db:
                db.close()
    
    async def retrieve_memory(
        self,
        user_id: int,
        memory_type: Optional[str] = None,
        key: Optional[str] = None,
        min_confidence: float = 0.0,
        limit: int = 100,
        db: Optional[Session] = None
    ) -> List[Dict[str, Any]]:
        """Retrieve memories for a user"""
        try:
            if db is None:
                db = next(get_db())
            
            query = db.query(AgentMemory).filter(AgentMemory.user_id == user_id)
            
            if memory_type:
                query = query.filter(AgentMemory.memory_type == memory_type)
            
            if key:
                query = query.filter(AgentMemory.key == key)
            
            if min_confidence > 0:
                query = query.filter(AgentMemory.confidence >= min_confidence)
            
            memories = query.order_by(AgentMemory.last_used.desc()).limit(limit).all()
            
            # Convert to dictionaries and apply decay
            result = []
            for memory in memories:
                decayed_confidence = self._apply_confidence_decay(memory)
                
                result.append({
                    "id": memory.id,
                    "memory_type": memory.memory_type,
                    "key": memory.key,
                    "value": memory.value,
                    "confidence": decayed_confidence,
                    "original_confidence": memory.confidence,
                    "usage_count": memory.usage_count,
                    "last_used": memory.last_used,
                    "created_at": memory.created_at
                })
            
            return result
            
        except Exception as e:
            logger.error(f"Error retrieving memory: {e}")
            return []
        finally:
            if db:
                db.close()
    
    async def learn_from_conversation(
        self,
        user_id: int,
        conversation_content: str,
        user_feedback: Optional[str] = None,
        db: Optional[Session] = None
    ) -> Dict[str, Any]:
        """Learn patterns and preferences from conversation"""
        try:
            if db is None:
                db = next(get_db())
            
            insights = {
                "patterns_learned": [],
                "preferences_updated": [],
                "new_insights": []
            }
            
            # Analyze conversation for patterns
            patterns = await self._analyze_conversation_patterns(conversation_content)
            for pattern in patterns:
                await self.store_memory(
                    user_id=user_id,
                    memory_type="pattern",
                    key=pattern["key"],
                    value=pattern["value"],
                    confidence=pattern["confidence"],
                    db=db
                )
                insights["patterns_learned"].append(pattern["key"])
            
            # Extract preferences
            preferences = await self._extract_preferences(conversation_content)
            for pref in preferences:
                await self.store_memory(
                    user_id=user_id,
                    memory_type="preference",
                    key=pref["key"],
                    value=pref["value"],
                    confidence=pref["confidence"],
                    db=db
                )
                insights["preferences_updated"].append(pref["key"])
            
            # Generate insights
            new_insights = await self._generate_insights(user_id, conversation_content, db)
            for insight in new_insights:
                await self.store_memory(
                    user_id=user_id,
                    memory_type="insight",
                    key=insight["key"],
                    value=insight["value"],
                    confidence=insight["confidence"],
                    db=db
                )
                insights["new_insights"].append(insight["key"])
            
            # Learn from feedback if provided
            if user_feedback:
                feedback_insights = await self._learn_from_feedback(user_id, user_feedback, db)
                insights["feedback_learned"] = feedback_insights
            
            return insights
            
        except Exception as e:
            logger.error(f"Error learning from conversation: {e}")
            return {"error": str(e)}
        finally:
            if db:
                db.close()
    
    async def get_user_context(self, user_id: int, context_type: str = "conversation") -> Dict[str, Any]:
        """Get relevant context for user interactions"""
        try:
            # Retrieve relevant memories
            preferences = await self.retrieve_memory(
                user_id=user_id,
                memory_type="preference",
                min_confidence=0.5,
                limit=20
            )
            
            patterns = await self.retrieve_memory(
                user_id=user_id,
                memory_type="pattern",
                min_confidence=0.6,
                limit=15
            )
            
            insights = await self.retrieve_memory(
                user_id=user_id,
                memory_type="insight",
                min_confidence=0.7,
                limit=10
            )
            
            goals = await self.retrieve_memory(
                user_id=user_id,
                memory_type="goal",
                min_confidence=0.8,
                limit=10
            )
            
            risk_profile = await self.retrieve_memory(
                user_id=user_id,
                memory_type="risk_profile",
                min_confidence=0.7,
                limit=5
            )
            
            # Build context summary
            context = {
                "user_id": user_id,
                "context_type": context_type,
                "preferences": {mem["key"]: mem["value"] for mem in preferences},
                "patterns": {mem["key"]: mem["value"] for mem in patterns},
                "insights": {mem["key"]: mem["value"] for mem in insights},
                "goals": {mem["key"]: mem["value"] for mem in goals},
                "risk_profile": {mem["key"]: mem["value"] for mem in risk_profile},
                "summary": await self._generate_context_summary(preferences, patterns, insights, goals, risk_profile),
                "timestamp": datetime.now()
            }
            
            return context
            
        except Exception as e:
            logger.error(f"Error getting user context: {e}")
            return {"error": str(e), "user_id": user_id}
    
    async def update_memory_confidence(
        self,
        user_id: int,
        memory_type: str,
        key: str,
        confidence_delta: float,
        db: Optional[Session] = None
    ) -> bool:
        """Update memory confidence based on feedback"""
        try:
            if db is None:
                db = next(get_db())
            
            memory = db.query(AgentMemory).filter(
                AgentMemory.user_id == user_id,
                AgentMemory.memory_type == memory_type,
                AgentMemory.key == key
            ).first()
            
            if memory:
                new_confidence = max(0.0, min(1.0, memory.confidence + confidence_delta))
                memory.confidence = new_confidence
                memory.last_used = datetime.now()
                db.commit()
                
                logger.info(f"Updated memory confidence for {memory_type}/{key}: {confidence_delta}")
                return True
            
            return False
            
        except Exception as e:
            logger.error(f"Error updating memory confidence: {e}")
            if db:
                db.rollback()
            return False
        finally:
            if db:
                db.close()
    
    async def cleanup_old_memories(self, days_threshold: int = 90, confidence_threshold: float = 0.3) -> int:
        """Clean up old, low-confidence memories"""
        try:
            db = next(get_db())
            
            cutoff_date = datetime.now() - timedelta(days=days_threshold)
            
            # Delete old, low-confidence memories
            deleted_count = db.query(AgentMemory).filter(
                AgentMemory.last_used < cutoff_date,
                AgentMemory.confidence < confidence_threshold
            ).delete()
            
            db.commit()
            
            logger.info(f"Cleaned up {deleted_count} old memories")
            return deleted_count
            
        except Exception as e:
            logger.error(f"Error cleaning up memories: {e}")
            if db:
                db.rollback()
            return 0
        finally:
            if db:
                db.close()
    
    def _apply_confidence_decay(self, memory: AgentMemory) -> float:
        """Apply time-based confidence decay"""
        days_since_last_use = (datetime.now() - memory.last_used).days
        decay_factor = self.decay_factors.get(memory.memory_type, 0.85)
        
        # Apply exponential decay
        decayed_confidence = memory.confidence * (decay_factor ** days_since_last_use)
        
        return max(0.0, min(1.0, decayed_confidence))
    
    async def _analyze_conversation_patterns(self, conversation_content: str) -> List[Dict[str, Any]]:
        """Analyze conversation for behavioral patterns"""
        patterns = []
        
        # Simple pattern detection (in a real implementation, this would use NLP)
        content_lower = conversation_content.lower()
        
        # Investment frequency patterns
        if any(word in content_lower for word in ["daily", "every day", "regularly"]):
            patterns.append({
                "key": "investment_frequency",
                "value": {"frequency": "high", "pattern": "regular_investor"},
                "confidence": 0.7
            })
        
        # Risk aversion patterns
        if any(word in content_lower for word in ["safe", "conservative", "low risk", "stable"]):
            patterns.append({
                "key": "risk_aversion",
                "value": {"level": "high", "preference": "conservative"},
                "confidence": 0.8
            })
        elif any(word in content_lower for word in ["aggressive", "high risk", "growth", "volatile"]):
            patterns.append({
                "key": "risk_aversion",
                "value": {"level": "low", "preference": "aggressive"},
                "confidence": 0.8
            })
        
        # Time horizon patterns
        if any(word in content_lower for word in ["retirement", "long term", "decades"]):
            patterns.append({
                "key": "time_horizon",
                "value": {"horizon": "long_term", "years": "20+"},
                "confidence": 0.75
            })
        elif any(word in content_lower for word in ["short term", "quick", "soon"]):
            patterns.append({
                "key": "time_horizon",
                "value": {"horizon": "short_term", "years": "1-3"},
                "confidence": 0.75
            })
        
        return patterns
    
    async def _extract_preferences(self, conversation_content: str) -> List[Dict[str, Any]]:
        """Extract user preferences from conversation"""
        preferences = []
        
        content_lower = conversation_content.lower()
        
        # Sector preferences
        sectors = ["technology", "healthcare", "finance", "energy", "consumer"]
        for sector in sectors:
            if sector in content_lower:
                preferences.append({
                    "key": f"sector_preference_{sector}",
                    "value": {"sector": sector, "interest_level": "high"},
                    "confidence": 0.6
                })
        
        # Investment type preferences
        if "etf" in content_lower or "index fund" in content_lower:
            preferences.append({
                "key": "investment_type_preference",
                "value": {"type": "etf", "reason": "diversification"},
                "confidence": 0.7
            })
        
        if "individual stock" in content_lower or "stock picking" in content_lower:
            preferences.append({
                "key": "investment_type_preference",
                "value": {"type": "individual_stocks", "reason": "control"},
                "confidence": 0.7
            })
        
        # Communication preferences
        if any(word in content_lower for word in ["detailed", "thorough", "comprehensive"]):
            preferences.append({
                "key": "communication_style",
                "value": {"style": "detailed", "preference": "comprehensive_analysis"},
                "confidence": 0.6
            })
        elif any(word in content_lower for word in ["simple", "brief", "quick"]):
            preferences.append({
                "key": "communication_style",
                "value": {"style": "concise", "preference": "brief_summary"},
                "confidence": 0.6
            })
        
        return preferences
    
    async def _generate_insights(self, user_id: int, conversation_content: str, db: Session) -> List[Dict[str, Any]]:
        """Generate insights about the user"""
        insights = []
        
        # Get user's conversation history for pattern analysis
        recent_conversations = db.query(Conversation).filter(
            Conversation.user_id == user_id
        ).order_by(Conversation.timestamp.desc()).limit(10).all()
        
        conversation_count = len(recent_conversations)
        
        # Engagement level insight
        if conversation_count > 5:
            insights.append({
                "key": "engagement_level",
                "value": {
                    "level": "high",
                    "conversation_count": conversation_count,
                    "insight": "User is highly engaged with financial planning"
                },
                "confidence": 0.8
            })
        elif conversation_count > 2:
            insights.append({
                "key": "engagement_level",
                "value": {
                    "level": "moderate",
                    "conversation_count": conversation_count,
                    "insight": "User shows moderate interest in financial planning"
                },
                "confidence": 0.7
            })
        
        # Knowledge level insight based on conversation complexity
        content_lower = conversation_content.lower()
        technical_terms = ["pe ratio", "dividend yield", "market cap", "beta", "volatility", "correlation"]
        technical_count = sum(1 for term in technical_terms if term in content_lower)
        
        if technical_count >= 3:
            insights.append({
                "key": "financial_knowledge",
                "value": {
                    "level": "advanced",
                    "technical_terms_used": technical_count,
                    "insight": "User demonstrates advanced financial knowledge"
                },
                "confidence": 0.8
            })
        elif technical_count >= 1:
            insights.append({
                "key": "financial_knowledge",
                "value": {
                    "level": "intermediate",
                    "technical_terms_used": technical_count,
                    "insight": "User has intermediate financial knowledge"
                },
                "confidence": 0.7
            })
        else:
            insights.append({
                "key": "financial_knowledge",
                "value": {
                    "level": "beginner",
                    "technical_terms_used": technical_count,
                    "insight": "User may benefit from educational content"
                },
                "confidence": 0.6
            })
        
        return insights
    
    async def _learn_from_feedback(self, user_id: int, feedback: str, db: Session) -> List[str]:
        """Learn from user feedback"""
        feedback_insights = []
        
        feedback_lower = feedback.lower()
        
        # Positive feedback
        if any(word in feedback_lower for word in ["good", "helpful", "useful", "great", "excellent"]):
            # Increase confidence in recent memories
            recent_memories = db.query(AgentMemory).filter(
                AgentMemory.user_id == user_id,
                AgentMemory.last_used >= datetime.now() - timedelta(hours=1)
            ).all()
            
            for memory in recent_memories:
                memory.confidence = min(1.0, memory.confidence + 0.1)
                feedback_insights.append(f"Increased confidence in {memory.memory_type}/{memory.key}")
        
        # Negative feedback
        elif any(word in feedback_lower for word in ["bad", "wrong", "unhelpful", "poor", "terrible"]):
            # Decrease confidence in recent memories
            recent_memories = db.query(AgentMemory).filter(
                AgentMemory.user_id == user_id,
                AgentMemory.last_used >= datetime.now() - timedelta(hours=1)
            ).all()
            
            for memory in recent_memories:
                memory.confidence = max(0.0, memory.confidence - 0.2)
                feedback_insights.append(f"Decreased confidence in {memory.memory_type}/{memory.key}")
        
        db.commit()
        return feedback_insights
    
    async def _generate_context_summary(
        self,
        preferences: List[Dict],
        patterns: List[Dict],
        insights: List[Dict],
        goals: List[Dict],
        risk_profile: List[Dict]
    ) -> str:
        """Generate a summary of user context"""
        summary_parts = []
        
        if preferences:
            pref_summary = f"User preferences include {len(preferences)} key areas"
            summary_parts.append(pref_summary)
        
        if patterns:
            pattern_summary = f"Identified {len(patterns)} behavioral patterns"
            summary_parts.append(pattern_summary)
        
        if insights:
            insight_summary = f"Generated {len(insights)} insights about user behavior"
            summary_parts.append(insight_summary)
        
        if goals:
            goal_summary = f"User has {len(goals)} active goals"
            summary_parts.append(goal_summary)
        
        if risk_profile:
            risk_summary = f"Risk profile includes {len(risk_profile)} factors"
            summary_parts.append(risk_summary)
        
        return ". ".join(summary_parts) if summary_parts else "No significant context available"
    
    def get_memory_stats(self, user_id: Optional[int] = None) -> Dict[str, Any]:
        """Get memory statistics"""
        try:
            db = next(get_db())
            
            query = db.query(AgentMemory)
            if user_id:
                query = query.filter(AgentMemory.user_id == user_id)
            
            memories = query.all()
            
            stats = {
                "total_memories": len(memories),
                "by_type": defaultdict(int),
                "by_confidence": {"high": 0, "medium": 0, "low": 0},
                "average_confidence": 0.0,
                "most_used_keys": defaultdict(int)
            }
            
            total_confidence = 0
            for memory in memories:
                stats["by_type"][memory.memory_type] += 1
                
                decayed_confidence = self._apply_confidence_decay(memory)
                total_confidence += decayed_confidence
                
                if decayed_confidence >= self.confidence_thresholds["high"]:
                    stats["by_confidence"]["high"] += 1
                elif decayed_confidence >= self.confidence_thresholds["medium"]:
                    stats["by_confidence"]["medium"] += 1
                else:
                    stats["by_confidence"]["low"] += 1
                
                stats["most_used_keys"][memory.key] += memory.usage_count
            
            if memories:
                stats["average_confidence"] = total_confidence / len(memories)
            
            # Convert defaultdicts to regular dicts
            stats["by_type"] = dict(stats["by_type"])
            stats["most_used_keys"] = dict(sorted(stats["most_used_keys"].items(), key=lambda x: x[1], reverse=True)[:10])
            
            return stats
            
        except Exception as e:
            logger.error(f"Error getting memory stats: {e}")
            return {"error": str(e)}
        finally:
            if db:
                db.close()
    
    def health_check(self) -> bool:
        """Check if the agent memory service is healthy"""
        try:
            db = next(get_db())
            # Simple query to test database connectivity
            db.query(AgentMemory).first()
            return True
        except Exception:
            return False
        finally:
            if db:
                db.close()


# Global agent memory service instance
agent_memory_service = AgentMemoryService()
