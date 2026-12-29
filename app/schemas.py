from typing import Literal, Optional
from pydantic import BaseModel, Field

Category = Literal["Rechnung", "Technik", "Lieferung", "Retoure", "Vertrag", "Konto", "Produktberatung"]
Urgency = Literal["niedrig", "mittel", "hoch"]


class ClassifyRequest(BaseModel):
    text: str = Field(..., min_length=5, max_length=5000, description="German support ticket text")


class ClassifyResponse(BaseModel):
    kategorie: Category
    dringlichkeit: Urgency
    zusammenfassung: str
    summary_method: Literal["generated", "extractive"] = Field(description="'extractive' = first sentence (TF-IDF fallback cannot generate)")
    backend: str
    fallback_used: bool = False
    latency_ms: float


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    backend: str
    requested_backend: str
    model_loaded: bool
    detail: Optional[str] = None
