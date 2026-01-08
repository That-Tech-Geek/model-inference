from fastapi import FastAPI
from model import generate

app = FastAPI()

@app.post("/infer")
def infer(payload: dict):
    prompt = payload.get("prompt", "")
    if not prompt:
        return {"error": "prompt missing"}

    output = generate(prompt)
    return {"output": output}
