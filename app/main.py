from contextlib import asynccontextmanager

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse

from app.classifier import Classifier
from app.schemas import ClassifyRequest, ClassifyResponse, HealthResponse

state = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    state["clf"] = Classifier()
    yield
    state.clear()


app = FastAPI(title="German support-ticket classifier", version="1.0.0", lifespan=lifespan,
              description="Category + urgency + one-sentence summary for German customer-support tickets.")


@app.get("/health", response_model=HealthResponse)
def health():
    clf = state["clf"]
    degraded = clf.requested != "tfidf" and clf.primary is None
    return HealthResponse(status="degraded" if degraded else "ok", backend=clf.active.name, requested_backend=clf.requested,
                          model_loaded=clf.primary is not None or clf.requested == "tfidf", detail=clf.detail)


@app.post("/classify", response_model=ClassifyResponse)
def classify(req: ClassifyRequest):
    return state["clf"].classify(req.text)


@app.get("/", include_in_schema=False)
def demo():
    return FileResponse(Path(__file__).parent / "static" / "index.html")
