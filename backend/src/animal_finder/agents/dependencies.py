from dataclasses import dataclass
from sqlalchemy.ext.asyncio import AsyncSession
from pydantic_ai import Embedder

from animal_finder.agents.feature_agent import SearchFilters


@dataclass
class ChatDeps:
    db: AsyncSession
    embedder: Embedder
    session_id: str | None
    pending_features: SearchFilters | None = None
    features_reset: bool = False
    animal_looked_up: bool = False
