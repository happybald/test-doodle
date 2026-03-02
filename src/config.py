from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Paths
    data_dir: Path = Path("./data")
    models_dir: Path = Path("./models")
    chroma_dir: Path = Path("./chroma_db")
    raw_tickets_path: Path = Path("./support_tickets.json")

    # Ollama
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1:8b"

    # Embeddings
    embedding_model: str = "all-MiniLM-L6-v2"

    # MLflow
    mlflow_tracking_uri: str = "./mlruns"
    mlflow_experiment_name: str = "support-ai"

    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_workers: int = 1

    # Training splits
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    random_seed: int = 42

    # Anomaly detection
    anomaly_window_hours: int = 24
    anomaly_z_score_threshold: float = 3.0

    # Category labels — must match the dataset
    category_classes: list[str] = [
        "Account Management",
        "Data Issue",
        "Feature Request",
        "Security",
        "Technical Issue",
    ]

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def features_dir(self) -> Path:
        return self.data_dir / "features"

    def ensure_dirs(self) -> None:
        for d in [self.data_dir, self.models_dir, self.chroma_dir,
                  self.processed_dir, self.features_dir]:
            d.mkdir(parents=True, exist_ok=True)


settings = Settings()
