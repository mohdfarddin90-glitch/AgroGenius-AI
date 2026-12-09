# AgroGenius AI – Smart Agriculture Advisory Platform (AFR01)

A full-stack, AI-powered Smart Agriculture Advisory Platform built with **React.js (PWA)**, **Python FastAPI**, **MongoDB / MongoDB Atlas**, **Scikit-learn**, and **Live Weather (Open-Meteo)**.

## Architecture Overview

```text
agrogenius-ai/
├── backend/
│   ├── app/
│   │   ├── main.py                 # FastAPI entrypoint, CORS, routers, health
│   │   ├── core/
│   │   │   ├── config.py           # Environment configuration (no secrets in frontend)
│   │   │   └── security.py         # Bcrypt hashing & JWT auth helpers
│   │   ├── db/
│   │   │   └── mongodb.py          # Async Motor MongoDB connection & indexes
│   │   ├── models/
│   │   │   └── schemas.py          # Pydantic v2 request/response models
│   │   ├── routers/                # API route modules (auth, farms, crops, irrigation, weather, assistant, analytics, soil_to_harvest, qr)
│   │   └── services/               # ML inference, FAO-56 irrigation, Open-Meteo weather, multilingual AgroAI, Soil-to-Harvest, reports
│   ├── ml/
│   │   ├── data/                   # Agronomic dataset & crop knowledge profiles
│   │   ├── artifacts/              # Trained scikit-learn pipeline (.joblib) & real CV metrics JSON
│   │   └── train_model.py          # Model training, cross-validation & evaluation script
│   ├── tests/                      # Automated backend & ML verification suite
│   ├── requirements.txt
│   ├── render.yaml                 # Render deployment blueprint
│   └── .env.example
├── frontend/
│   ├── public/
│   │   ├── manifest.json           # PWA manifest
│   │   └── sw.js                   # Service worker for offline caching
│   ├── src/
│   │   ├── api/                    # Axios/fetch API client
│   │   ├── components/             # Sidebar, Topbar, WeatherWidget, AnimatedBg, QRModal, etc.
│   │   ├── context/                # AuthContext, ThemeContext (Light/Dark), LanguageContext (EN/HI/KN)
│   │   ├── pages/                  # Dashboard, CropAI, Irrigation, Weather, AgroAI, Farms, SoilToHarvest, Analytics, QRAccess, Auth
│   │   └── styles/                 # Responsive green & white design system + dark mode
│   ├── vercel.json                 # Vercel SPA rewrite & headers config
│   └── .env.example
└── docs/
    └── DEPLOYMENT.md               # Step-by-step MongoDB Atlas + Render + Vercel + QR setup
```
