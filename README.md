# Florence Demo Monorepo

This project combines:

- a FastAPI backend for running vision and text model demos
- a Next.js frontend for the interactive UI

## Project Layout

- `api.py` - FastAPI backend
- `tests/test_api.py` - backend tests
- `default-image.jpg` - bundled sample image used by the demos
- `frontend/` - Next.js app

## Prerequisites

- Python 3.14
- Node.js 20+
- npm

## Quick Start

### Local development

Start the backend:

```powershell
.\florence-env\Scripts\python.exe -m uvicorn api:app --reload --host 127.0.0.1 --port 8001
```

Start the frontend:

```powershell
cd frontend
npm run dev
```

Open `http://localhost:3000`.

### Public Cloudflare share

Start the backend in cached-model mode:

```powershell
$env:DEMO_LOCAL_FILES_ONLY="1"
.\florence-env\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8001
```

Build and start the frontend in production mode:

```powershell
cd frontend
$env:NEXT_PUBLIC_API_BASE_URL="/api/demo"
$env:INTERNAL_API_BASE_URL="http://127.0.0.1:8001"
npm run build
npm run start -- --hostname 127.0.0.1 --port 3000
```

Create the public tunnel:

```powershell
cloudflared tunnel --url http://127.0.0.1:3000
```

Share the `trycloudflare.com` URL that `cloudflared` prints. Keep the backend, frontend, and `cloudflared` processes running while people are testing.

## Backend Setup

Create and activate a virtual environment, then install dependencies:

```powershell
python -m venv florence-env
.\florence-env\Scripts\Activate.ps1
pip install -r requirements.txt
```

Run the backend:

```powershell
.\florence-env\Scripts\python.exe -m uvicorn api:app --reload --host 0.0.0.0 --port 8001
```

Run backend tests:

```powershell
.\florence-env\Scripts\python.exe -m unittest tests.test_api
```

## Frontend Setup

Install dependencies:

```powershell
cd frontend
npm install
```

Run the frontend:

```powershell
npm run dev
```

Build the frontend:

```powershell
npm run build
```

The app is available at `http://localhost:3000` by default.

## Environment Variables

Backend variables:

- `FLORENCE_MODEL_ID` - override the default Florence model repo id
- `DEMO_LOCAL_FILES_ONLY` - set to `1`, `true`, or `yes` to disable on-demand downloads

Frontend variables:

- `NEXT_PUBLIC_API_BASE_URL` - browser-facing API base URL, default is `/api/demo`
- `INTERNAL_API_BASE_URL` - Next.js rewrite target for the private backend, default is `http://127.0.0.1:8001`

## Notes

- The first model run may download model files unless `DEMO_LOCAL_FILES_ONLY` is enabled.
- The bundled sample image is served from `/default-image`.
- This repo ignores generated files like the Python virtual environment, `node_modules`, and Next.js build output so commits stay clean.

## Public Cloudflare Demo

Use this flow when you want to share one public browser link while keeping the FastAPI backend private on your machine.

1. Start the backend on loopback only and prefer cached models for a more reliable public demo:

```powershell
$env:DEMO_LOCAL_FILES_ONLY="1"
.\florence-env\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8001
```

2. Build the frontend:

```powershell
cd frontend
npm run build
```

3. Start the frontend in production mode:

```powershell
$env:NEXT_PUBLIC_API_BASE_URL="/api/demo"
$env:INTERNAL_API_BASE_URL="http://127.0.0.1:8001"
npm run start -- --hostname 127.0.0.1 --port 3000
```

4. Warm the demos locally before sharing so the first public visitor does not wait on model load:

```powershell
curl.exe -s http://127.0.0.1:3000/api/demo/health
curl.exe -s -X POST -F "model_id=snowflake-arctic-xs-grammar-classifier" -F "text_input=This release notes is cleaner than the draft we shipped yesterday." http://127.0.0.1:3000/api/demo/analyze
curl.exe -s -X POST -F "model_id=xlm-roberta-large" -F "text_input=The capital of France is <mask>." http://127.0.0.1:3000/api/demo/analyze
curl.exe -s -X POST -F "model_id=detr-resnet-50" -F "use_default=true" -F "threshold=0.9" http://127.0.0.1:3000/api/demo/analyze
curl.exe -s -X POST -F "model_id=bart-large-mnli" -F "text_input=The support team needs help triaging tickets." -F "candidate_labels=support,sales,engineering" -F "multi_label=false" http://127.0.0.1:3000/api/demo/analyze
```

5. Expose only the frontend through Cloudflare Tunnel:

```powershell
cloudflared tunnel --url http://127.0.0.1:3000
```

Cloudflare will print a temporary public URL that you can share with testers.

Important notes:

- The public URL only works while the backend, frontend, and `cloudflared` processes are all running.
- Browser traffic reaches the backend through the frontend rewrite at `/api/demo/*`, so no second public backend link is needed.
- If a model is not already cached and `DEMO_LOCAL_FILES_ONLY=1` is set, that model will fail instead of downloading on demand.
