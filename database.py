import os
import logging
from typing import Optional
from pymongo import MongoClient
from pymongo.collection import Collection
from pymongo.database import Database
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("cineml.database")

_client: Optional[MongoClient] = None
_db: Optional[Database] = None


def get_client() -> Optional[MongoClient]:
    """Initialize or return existing MongoDB client."""
    global _client
    mongo_uri = os.getenv("MONGO_URI", "").strip()

    if not mongo_uri or "your_mongodb_atlas_connection_string" in mongo_uri:
        logger.warning("MONGO_URI is not configured in .env")
        return None

    if _client is None:
        try:
            logger.info("Connecting to MongoDB Atlas...")
            _client = MongoClient(
                mongo_uri,
                serverSelectionTimeoutMS=5000,
                connectTimeoutMS=5000,
                appname="CineML-Recommender"
            )
            # Test ping to verify credentials and connectivity
            _client.admin.command("ping")
            logger.info("Successfully connected to MongoDB Atlas.")
        except Exception as e:
            logger.error(f"Failed to connect to MongoDB Atlas: {e}")
            _client = None
            return None

    return _client


def get_database() -> Optional[Database]:
    """Retrieve CineML database instance."""
    global _db
    client = get_client()
    if client is None:
        return None

    if _db is None:
        db_name = os.getenv("MONGO_DB_NAME", "cineml_db").strip() or "cineml_db"
        _db = client[db_name]

    return _db


def get_movies_collection() -> Optional[Collection]:
    """Retrieve movies collection handle."""
    db = get_database()
    if db is None:
        return None
    return db["movies"]


def is_mongodb_ready() -> bool:
    """Check if MongoDB Atlas is connected and accessible."""
    try:
        client = get_client()
        if client is None:
            return False
        client.admin.command("ping")
        return True
    except Exception:
        return False
