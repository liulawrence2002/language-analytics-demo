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

- `NEXT_PUBLIC_API_BASE_URL` - backend base URL, default is `http://localhost:8001`

## Notes

- The first model run may download model files unless `DEMO_LOCAL_FILES_ONLY` is enabled.
- The bundled sample image is served from `/default-image`.
- This repo ignores generated files like the Python virtual environment, `node_modules`, and Next.js build output so commits stay clean.
