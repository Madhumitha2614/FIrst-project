# Airline Passenger Satisfaction — End-to-End ML Project & Web App

An end-to-end machine learning project that trains and compares four classification models on the **Airline Passenger Satisfaction** dataset (`129,880` rows, `24` columns), saves the winning **XGBoost** model (`96.49%` test accuracy, `0.9954` test ROC-AUC), and serves real-time predictions through a **FastAPI** backend and a **React (Vite)** interactive web interface.

---

## Project Structure

```text
Airline_web/
├── data/
│   └── airline_passenger_satisfaction.csv   # Raw Kaggle dataset (129,880 x 24)
├── notebooks/
│   └── ml_pipeline.py                     # All 11 numbered ML pipeline steps (# %% cells)
├── eda_charts/                            # Generated EDA, ROC, comparison & importance PNGs
├── models/
│   ├── best_model.joblib                  # Winning XGBClassifier
│   ├── scaler.joblib                      # StandardScaler fitted on training split only
│   ├── encoders.joblib                    # LabelEncoders + OneHotEncoder bundle
│   ├── feature_columns.joblib             # Exact ordered feature column list (23 features)
│   └── model_metadata.joblib              # Model name, metrics, and metadata
├── backend/
│   ├── main.py                            # FastAPI server (GET /health, POST /predict)
│   └── requirements.txt                   # Backend Python dependencies
├── frontend/
│   ├── index.html
│   ├── package.json
│   ├── vite.config.js
│   └── src/
│       ├── App.jsx                        # Interactive form with sliders, dropdowns & result badge
│       ├── App.css
│       └── main.jsx
├── requirements.txt                       # Full Python dependencies
└── README.md
```

---

## Setup & Installation (Windows, Local Open-Source Stack)

### 1. Python Environment
Install dependencies from the project root:

```powershell
C:\ProgramData\anaconda3\python.exe -m pip install -r requirements.txt
```

*(If `python` is already on your `PATH`, you can run `pip install -r requirements.txt`.)*

### 2. Run the ML Pipeline (Steps 1–11)
Executes data exploration, cleaning, EDA chart generation (`eda_charts/`), encoding, 80/20 stratified splitting, feature scaling, training/evaluation of all four classifiers, feature importance extraction, and model artifact persistence (`models/`):

```powershell
C:\ProgramData\anaconda3\python.exe notebooks/ml_pipeline.py
```

---

## Running the Web Application

### 1. Start the FastAPI Backend (`port 8000`)
From the repository root (`D:\Airline_web`):

```powershell
C:\ProgramData\anaconda3\python.exe -m uvicorn backend.main:app --reload --port 8000
```

*(Or from inside `backend/`: `uvicorn main:app --reload --port 8000` if `uvicorn` is on `PATH`.)*

Endpoints:
- `GET http://localhost:8000/health` → `{"status": "ok", "model": "XGBoost"}`
- `POST http://localhost:8000/predict` → returns `{"prediction": "satisfied" | "neutral or dissatisfied", "probability_satisfied": <float>}`

### 2. Start the React + Vite Frontend (`port 5173`)
From `D:\Airline_web\frontend`:

```powershell
cd frontend
npm install
npm run dev
```

*(On Windows PowerShell if `npm.ps1` is blocked by execution policy, use `npm.cmd install` and `npm.cmd run dev`.)*

Then open [http://localhost:5173](http://localhost:5173) in your browser.

---

## Model Comparison Results (Test Set, 25,976 Rows)

| Model | Train Accuracy | Test Accuracy | Gap (Train - Test) | Precision | Recall | F1 Score | Train ROC-AUC | Test ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (Winner)** | **0.9749** | **0.9649** | **0.0100** | **0.9737** | **0.9448** | **0.9590** | **0.9980** | **0.9954** |
| Random Forest | 0.9703 | 0.9592 | 0.0111 | 0.9657 | 0.9394 | 0.9524 | 0.9973 | 0.9932 |
| Decision Tree | 0.9519 | 0.9485 | 0.0033 | 0.9562 | 0.9239 | 0.9398 | 0.9914 | 0.9873 |
| Logistic Regression | 0.8736 | 0.8773 | -0.0037 | 0.8717 | 0.8415 | 0.8563 | 0.9258 | 0.9295 |

- **Winner:** **XGBoost** achieved the highest test accuracy (`96.49%`), highest F1 score (`0.9590`), and highest ROC-AUC (`0.9954`).
- **Generalization Check:** Regularized hyperparameters keep the train-to-test accuracy gap at `<= 1.11%` across all four models, confirming neither overfitting nor underfitting.

---

## Top Satisfaction Drivers (Step 11)

Top features ranked by **XGBoost** importance (with **Random Forest** comparison in parentheses):
1. **Online Boarding** — `0.2706` (`0.2159` in Random Forest)
2. **Type of Travel** — `0.1451` (`0.1169`)
3. **In-flight Wifi Service** — `0.1137` (`0.1507`)
4. **Customer Type** — `0.0891` (`0.0377`)
5. **Class (`Class_Economy`)** — `0.0755` (`0.0821`)
6. **In-flight Entertainment** — `0.0610` (`0.0586`)

Both XGBoost and Random Forest agree that digital pre-flight and in-flight connectivity experiences are the primary drivers of passenger satisfaction, led by **Online Boarding** and **In-flight Wifi Service**. Trip context also plays a decisive role: **Type of Travel** (`Business` 58.37% satisfied vs. `Personal` 10.13%) and cabin **Class** (`Business` 69.44% satisfied vs. `Economy` 18.77%) strongly segment flyer expectations. **Customer Type** (Returning 47.81% vs. First-time 23.97%) and **In-flight Entertainment** further separate satisfied passengers from dissatisfied ones, whereas physical seat comfort and leg room play secondary roles and delays/gender have smaller direct split importance.
