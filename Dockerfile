from fastapi import FastAPI

app = FastAPI(
    title="AgroGenius AI",
    description="Smart Agriculture Platform",
    version="1.0.0"
)

@app.get("/")
def home():
    return {"message": "Welcome to AgroGenius AI"}

@app.get("/api/health")
def health():
    return {"status": "healthy"}
