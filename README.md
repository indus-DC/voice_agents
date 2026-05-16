# Standalone Voice Order POC

This folder is self-contained. It does not import `the old agent file`, `agents/`, or any other file from the original codebase.

## Files

- `app.py` - FastAPI backend, STT endpoints, LLM extraction, catalog lookup, and HTML serving.
- `voice_test_page.html` - Frontend used at `/` and `/test-order`.
- `catalog.json` - Sanitized local product catalog. Original company/brand terms are stripped from product names, and each original company/division bucket is capped at 1500 products.
- `requirements.txt` - Python dependencies.

## Run Locally

```bash
cd bajaj_voice_order_poc
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8010
```

Open:

```text
http://127.0.0.1:8010/test-order
```

## Health Check

```bash
curl http://127.0.0.1:8010/health
```

## Text Lookup Test

```bash
curl -X POST http://127.0.0.1:8010/lookup-order \
  -H 'Content-Type: application/json' \
  -d '{"product_name":"1200 mm brown fan","quantity":2,"limit":3}'
```

## Notes

The current POC has local default keys in `app.py` because this was requested for testing. Replace those with real environment variables before production deployment.
