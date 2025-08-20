import os
import sys
import requests
import logging

# Configure logging
logging.basicConfig(
    level=logging.DEBUG,
    format="[client.py] %(levelname)s: %(message)s"
)

SERVER = os.getenv("LLM_SERVER", "http://server:8000")

def main():
    logging.debug(f"Using LLM server at: {SERVER}")

    prompt = " ".join(sys.argv[1:]).strip()
    if not prompt:
        prompt = input("[client.py] Enter prompt: ").strip()

    logging.debug(f"Prompt to send: {prompt!r}")

    payload = {
        "prompt": prompt,
        "temperature": 0.8,
        "max_new_tokens": 50
    }
    logging.debug(f"Payload: {payload}")

    try:
        r = requests.post(f"{SERVER}/generate", json=payload, timeout=(5, 1800))
        logging.debug(f"HTTP POST status code: {r.status_code}")
        r.raise_for_status()
    except requests.RequestException as e:
        logging.error(f"Request to server failed: {e}")
        sys.exit(1)

    try:
        data = r.json()
        logging.debug(f"Response JSON: {data}")
    except ValueError:
        logging.error("Failed to parse JSON from response")
        sys.exit(1)

    print("\n=== Prompt ===")
    print(prompt)
    print("\n=== Completion (temp=0.8) ===")
    print(data.get("completion", ""))

if __name__ == "__main__":
    main()
