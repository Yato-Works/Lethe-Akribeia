"""PostgreSQL connection configuration.

Kept separate from :mod:`artificial_memory.storage.postgres_store` so that URL
parsing can be tested (and reused) without importing psycopg/pgvector. Those are
optional extras; importing the store module without them should not be required
just to validate a DSN.
"""

from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import unquote, urlparse


@dataclass
class PostgresConfig:
    host: str = "localhost"
    port: int = 5432
    database: str = "artificial_memory"
    user: str = "postgres"
    password: str = "postgres"
    min_connections: int = 2
    max_connections: int = 10

    @property
    def dsn(self) -> str:
        return f"postgresql://{self.user}:{self.password}@{self.host}:{self.port}/{self.database}"

    @classmethod
    def from_url(
        cls,
        url: str,
        min_connections: int = 2,
        max_connections: int = 10,
    ) -> PostgresConfig:
        """Parse database URL into PostgresConfig."""
        parsed = urlparse(url)
        return cls(
            host=parsed.hostname or "localhost",
            port=parsed.port or 5432,
            database=parsed.path.lstrip("/") or "artificial_memory",
            user=unquote(parsed.username) if parsed.username else "postgres",
            password=unquote(parsed.password) if parsed.password else "postgres",
            min_connections=min_connections,
            max_connections=max_connections,
        )
