# Beginner-Friendly Windows VS Code Setup & Execution Guide

This guide uses the exact verified commands for Windows PowerShell inside VS Code.

---

## Prerequisites

- **Python 3.13.x** (verified with `Python 3.13.5`)
- **Node.js 22.x & npm 10.x** (verified with `Node v22.18.0`, `npm 10.9.3`)
- **VS Code** with the Python & ES7+ React extensions (optional but helpful)

---

## 1. Open Project in VS Code

1. Open VS Code.
2. Click **File → Open Folder…** and select `c:\Users\ASUS\Downloads\ai1`.
3. Open a PowerShell terminal (**Terminal → New Terminal**).

---

## 2. Backend Setup (Terminal 1)

```powershell
cd c:\Users\ASUS\Downloads\ai1\backend

# Create virtual environment (only needed once)
python -m venv .venv

# Activate virtual environment
.\.venv\Scripts\Activate.ps1

# Install exact compatible dependencies
pip install -r requirements.txt
```

> **Important Compatibility Note:** Keep `numpy>=2.1.0,<2.4.0` (`2.3.5` verified). `numpy 2.6.0` breaks TensorFlow `2.22.1` on import due to `np.issubdtype` changing to a C builtin.

### Start the FastAPI Backend

```powershell
cd c:\Users\ASUS\Downloads\ai1\backend
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Verify in your browser:
- Health Check: `http://127.0.0.1:8000/api/health`
- Interactive Swagger Docs: `http://127.0.0.1:8000/docs`

---

## 3. Frontend Setup (Terminal 2)

Open a **second** PowerShell terminal (**Terminal → New Terminal**):

```powershell
cd c:\Users\ASUS\Downloads\ai1\frontend

# Install npm packages (only needed once)
npm install

# Start Vite development server
npm run dev -- --host 127.0.0.1 --port 5173
```

Open **`http://127.0.0.1:5173`** in Chrome/Edge.

---

## 4. Running Automated Tests & Production Build

### Backend Test Suite (`pytest`)
```powershell
cd c:\Users\ASUS\Downloads\ai1\backend
.\.venv\Scripts\python.exe -m pytest -v
```

### Frontend TypeScript & Vite Production Build
```powershell
cd c:\Users\ASUS\Downloads\ai1\frontend
npm run build
```

---

## 5. Reproducing Module 2 Data & Training (Optional)

The trained artifacts are already present in `backend/artifacts/`. To re-run from raw NOAA CSVs:

```powershell
cd c:\Users\ASUS\Downloads\ai1
backend\.venv\Scripts\python.exe backend\ml\audit_raw_data.py
backend\.venv\Scripts\python.exe backend\ml\clean_data.py
backend\.venv\Scripts\python.exe backend\ml\run_eda.py
backend\.venv\Scripts\python.exe backend\ml\train_hab_classifier.py
backend\.venv\Scripts\python.exe backend\ml\train_hab_forecaster.py
```

---

## 6. Common Troubleshooting

| Issue | Fix |
|---|---|
| `Unable to reach FastAPI backend` in UI | Make sure Terminal 1 (`uvicorn`) is running on port `8000`. |
| First `Classify Micrograph` click takes ~20s | Normal on CPU-only laptops — TensorFlow imports and loads `Best_model.keras` once. Later calls take ~1.7s. |
| PowerShell blocks `Activate.ps1` | Skip activation and call `.\.venv\Scripts\python.exe` directly (works every time!). |
| `AttributeError: builtin_function_or_method...` on `import tensorflow` | Run `.\.venv\Scripts\python.exe -m pip install "numpy>=2.1.0,<2.4.0"`. |
| Port `8000` or `5173` already in use | Close the earlier terminal or pass `--port 8001` / `--port 5174`. |
