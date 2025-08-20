import logging
from fastapi import FastAPI
from pydantic import BaseModel
from model.inference import generate_text

# Configure logging
logging.basicConfig(
    level=logging.DEBUG,
    format="[server.py] %(levelname)s: %(message)s"
)

app = FastAPI()

class Prompt(BaseModel):
    prompt: str
    temperature: float | None = 0.8
    max_new_tokens: int | None = 50

@app.post("/generate")
def generate(p: Prompt):
    logging.debug(f"Received request with prompt: {p.prompt!r}")
    logging.debug(f"Temperature: {p.temperature}, Max tokens: {p.max_new_tokens}")

    try:
        out = generate_text(
            prompt=p.prompt,
            temperature=0.0 if p.temperature is None else p.temperature,
            max_new_tokens=50 if p.max_new_tokens is None else p.max_new_tokens,
        )
        logging.debug(f"Generated output: {out!r}")
    except Exception as e:
        logging.error(f"Error during text generation: {e}", exc_info=True)
        return {"error": str(e)}

    return {"completion": out}
