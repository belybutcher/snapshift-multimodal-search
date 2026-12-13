import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

class Settings:
    DRIVE_ROOT = Path("/content/drive/MyDrive/SnapShift_Data")
    RAW_LISTINGS_DIR = DRIVE_ROOT / "raw" / "listings"
    RAW_IMAGES_DIR = DRIVE_ROOT / "raw" / "images" / "small"
    IMAGES_CSV_PATH = DRIVE_ROOT / "raw" / "images" / "metadata" / "images.csv"
    
    PROCESSED_DIR = DRIVE_ROOT / "processed"
    CLEAN_DATA_PATH = PROCESSED_DIR / "abo_products_clean.parquet"
    EMBEDDINGS_PATH = PROCESSED_DIR / "abo_siglip_embeddings.npy"
    EVAL_PAIRS_PATH = PROCESSED_DIR / "abo_eval_pairs.parquet"

    TARGET_CATEGORIES = [
        "SHOES", "CHAIR", "SOFA", "BACKPACK", 
        "WATCH", "LAMP", "HANDBAG", "SUNGLASSES", 
        "TABLE", "BOTTLE"
    ]
    MAX_SAMPLES_PER_CATEGORY = 3000
    RANDOM_SEED = 42

    YOLO_MODEL_NAME = "yolo11n.pt"
    YOLO_CONF_THRESHOLD = 0.35
    SIGLIP_MODEL_NAME = "google/siglip-base-patch16-256"
    EMBEDDING_DIM = 768
    BATCH_SIZE = 128

    QDRANT_URL = os.getenv("QDRANT_URL", "")
    QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "")
    COLLECTION_NAME = "snapshift_abo_products"
    INDEXED_PAYLOAD_FIELDS = ["product_type", "color", "material", "price"]

    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
    LLM_MODEL_NAME = "gemini-2.5-flash"
    DEFAULT_IMAGE_WEIGHT = 0.7
    DEFAULT_TEXT_WEIGHT = 0.3
    TOP_K_RESULTS = 10

    @classmethod
    def ensure_directories(cls):
        for path in [cls.RAW_LISTINGS_DIR, cls.RAW_IMAGES_DIR, cls.PROCESSED_DIR]:
            path.mkdir(parents=True, exist_ok=True)

settings = Settings()
