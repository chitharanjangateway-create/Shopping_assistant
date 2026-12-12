# AI-Based Smart Shopping Assistant Using SVM and VADER Sentiment Analysis for Intelligent Product Recommendation

A full-stack AI-powered e-commerce and intelligent product recommendation web application built with **React.js**, **Python Flask**, **MongoDB Atlas**, **Scikit-learn (TF-IDF + SVM)**, and **NLTK VADER Sentiment Analysis**.

---

## Table of Contents
1. [Architecture & Technology Stack](#architecture--technology-stack)
2. [Project Folder Structure](#project-folder-structure)
3. [MongoDB Atlas Configuration & Seeding](#mongodb-atlas-configuration--seeding)
4. [Dataset Preparation & SVM Training](#dataset-preparation--svm-training)
5. [VADER & Intelligent Recommendation Formula](#vader--intelligent-recommendation-formula)
6. [Running the Application Locally](#running-the-application-locally)
7. [REST API Reference](#rest-api-reference)
8. [Automated Testing](#automated-testing)
9. [Production Deployment Guide](#production-deployment-guide)

---

## Architecture & Technology Stack

- **Frontend:** React 18 (Vite), React Router DOM, Bootstrap 5, Axios, Chart.js (`chart.js` + `react-chartjs-2`), React Icons, React Toastify, HTML5, CSS3, ES6+
- **Backend:** Python 3, Flask, Flask-CORS, Flask-JWT-Extended, Werkzeug
- **Database:** MongoDB Atlas (PyMongo + `dnspython`)
- **AI / Machine Learning:**
  - **SVM Classifier:** `TfidfVectorizer` (unigrams + bigrams, max 5,000 features) + `LinearSVC` (`class_weight="balanced"`), serialized with Joblib
  - **VADER Sentiment Analysis:** NLTK `SentimentIntensityAnalyzer` (`vader_lexicon`)
  - **NLP Preprocessing:** Contraction expansion, URL/HTML/symbol stripping, negation-preserving stopword removal, and WordNet lemmatization (`Pandas`, `NumPy`, `NLTK`)

---

## Project Folder Structure

```text
AI-Smart-Shopping-Assistant/
├── frontend/
│   ├── public/
│   │   └── _redirects
│   ├── src/
│   │   ├── admin/
│   │   │   ├── AdminLogin.jsx
│   │   │   ├── CategoryManagement.jsx
│   │   │   ├── Dashboard.jsx
│   │   │   ├── ProductManagement.jsx
│   │   │   ├── RecommendationAnalytics.jsx
│   │   │   ├── ReviewManagement.jsx
│   │   │   ├── SentimentAnalytics.jsx
│   │   │   └── UserManagement.jsx
│   │   ├── assets/
│   │   ├── components/
│   │   │   ├── AdminLayout.jsx
│   │   │   ├── ChartSetup.js
│   │   │   ├── Footer.jsx
│   │   │   ├── LoadingSpinner.jsx
│   │   │   ├── Navbar.jsx
│   │   │   ├── ProductCard.jsx
│   │   │   ├── ProtectedRoute.jsx
│   │   │   ├── ReviewCard.jsx
│   │   │   └── SearchBar.jsx
│   │   ├── context/
│   │   │   └── AuthContext.jsx
│   │   ├── hooks/
│   │   │   └── useDebounce.js
│   │   ├── pages/
│   │   │   ├── Comparison.jsx
│   │   │   ├── Home.jsx
│   │   │   ├── Login.jsx
│   │   │   ├── ProductDetails.jsx
│   │   │   ├── Products.jsx
│   │   │   ├── Profile.jsx
│   │   │   ├── Recommendations.jsx
│   │   │   ├── Register.jsx
│   │   │   ├── Reviews.jsx
│   │   │   ├── SentimentAnalysis.jsx
│   │   │   └── ShoppingHistory.jsx
│   │   ├── services/
│   │   │   ├── api.js
│   │   │   ├── authService.js
│   │   │   ├── productService.js
│   │   │   ├── recommendationService.js
│   │   │   └── reviewService.js
│   │   ├── App.jsx
│   │   ├── index.css
│   │   └── main.jsx
│   ├── .env
│   ├── .env.example
│   ├── index.html
│   ├── package.json
│   ├── vercel.json
│   └── vite.config.js
├── backend/
│   ├── config/
│   │   ├── database.py
│   │   └── seed.py
│   ├── controllers/
│   │   ├── admin_controller.py
│   │   ├── ai_controller.py
│   │   ├── auth_controller.py
│   │   ├── category_controller.py
│   │   ├── product_controller.py
│   │   ├── recommendation_controller.py
│   │   └── review_controller.py
│   ├── middleware/
│   │   ├── auth_middleware.py
│   │   └── error_handler.py
│   ├── ml/
│   │   ├── dataset/
│   │   │   ├── README.md
│   │   │   ├── prepare_dataset.py
│   │   │   └── product_reviews.csv
│   │   ├── models/
│   │   │   ├── model_metrics.json
│   │   │   ├── svm_model.pkl
│   │   │   └── tfidf_vectorizer.pkl
│   │   ├── preprocess.py
│   │   ├── sentiment_analysis.py
│   │   ├── svm_classifier.py
│   │   └── train_model.py
│   ├── models/
│   │   ├── category_model.py
│   │   ├── product_model.py
│   │   ├── recommendation_model.py
│   │   ├── review_model.py
│   │   └── user_model.py
│   ├── routes/
│   │   ├── admin_routes.py
│   │   ├── ai_routes.py
│   │   ├── auth_routes.py
│   │   ├── category_routes.py
│   │   ├── product_routes.py
│   │   ├── recommendation_routes.py
│   │   ├── review_routes.py
│   │   └── system_routes.py
│   ├── services/
│   │   ├── admin_service.py
│   │   ├── auth_service.py
│   │   ├── category_service.py
│   │   ├── product_service.py
│   │   ├── recommendation_service.py
│   │   └── review_service.py
│   ├── tests/
│   │   └── test_app_suite.py
│   ├── uploads/
│   ├── utils/
│   │   ├── helpers.py
│   │   ├── responses.py
│   │   ├── upload.py
│   │   └── validators.py
│   ├── .env
│   ├── .env.example
│   ├── app.py
│   ├── Procfile
│   ├── requirements.txt
│   └── wsgi.py
└── README.md
```

---

## MongoDB Atlas Configuration & Seeding

1. Create a free cluster in [MongoDB Atlas](https://www.mongodb.com/cloud/atlas).
2. Create a database user and whitelist your IP (or `0.0.0.0/0` for development) under **Network Access**.
3. Copy `backend/.env.example` to `backend/.env` and update `MONGODB_URI` and `JWT_SECRET_KEY`:
   ```env
   MONGODB_URI=mongodb+srv://<username>:<password>@<cluster>.mongodb.net/smart_shopping_assistant?retryWrites=true&w=majority
   MONGODB_DB_NAME=smart_shopping_assistant
   JWT_SECRET_KEY=replace_with_a_long_random_secret_key
   ```
4. Seed initial categories, products, preferences, sample reviews (analyzed via SVM & VADER), and demo accounts:
   ```powershell
   cd backend
   .\venv\Scripts\python.exe config\seed.py
   ```
   - **Demo Admin:** `admin@smartshop.ai` / `Admin@123`
   - **Demo Customer:** `customer@smartshop.ai` / `Customer@123`

---

## Dataset Preparation & SVM Training

The labeled review dataset lives at `backend/ml/dataset/product_reviews.csv` (`162` unique reviews: `70` Positive, `46` Neutral, `46` Negative).

1. Download NLTK corpora (`vader_lexicon`, `stopwords`, `wordnet`):
   ```powershell
   .\venv\Scripts\python.exe -c "import nltk; nltk.download('vader_lexicon'); nltk.download('stopwords'); nltk.download('wordnet')"
   ```
2. Validate/prepare the dataset:
   ```powershell
   .\venv\Scripts\python.exe ml\dataset\prepare_dataset.py
   ```
3. Train and evaluate the TF-IDF + `LinearSVC` model (`80/20` stratified split, no test leakage):
   ```powershell
   .\venv\Scripts\python.exe ml\train_model.py
   ```
   **Observed Held-Out Test Metrics (`129` train / `33` test):**
   - **Accuracy:** `93.94%`
   - **Precision (Weighted):** `95.04%`
   - **Recall (Weighted):** `93.94%`
   - **F1-Score (Weighted):** `93.91%`

---

## VADER & Intelligent Recommendation Formula

- **VADER Classification Thresholds:**
  - `compound >= 0.05` &rarr; **Positive**
  - `compound <= -0.05` &rarr; **Negative**
  - `-0.05 < compound < 0.05` &rarr; **Neutral**
- **Weighted Recommendation Score (`0–100` scale):**
  $$\text{Score} = 0.30(\text{Rating}) + 0.25(\text{SVM + VADER Sentiment}) + 0.20(\text{Category/Brand Preference}) + 0.15(\text{Budget Fit}) + 0.10(\text{Popularity})$$
  Cold-start products with few or zero reviews use Bayesian smoothing / neutral priors so rankings remain balanced and explainable.

---

## Running the Application Locally

### 1. Start the Python Flask Backend
```powershell
cd backend
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```
Backend runs at `http://localhost:5000` (`GET http://localhost:5000/api/health`).

### 2. Start the React Frontend
```powershell
cd frontend
npm install
npm run dev
```
Frontend runs at `http://localhost:5173`.

---

## REST API Reference

| Module | Method & Path | Access |
|---|---|---|
| System | `GET /api/health`, `GET /api/status` | Public |
| Auth | `POST /api/auth/register`, `POST /api/auth/login`, `POST /api/auth/forgot-password` | Public |
| Auth | `GET /api/auth/profile`, `PUT /api/auth/profile`, `PUT /api/auth/preferences` | Authenticated |
| Categories | `GET /api/categories`, `GET /api/categories/<category_id>` | Public |
| Categories | `POST /api/categories`, `PUT /api/categories/<category_id>`, `DELETE /api/categories/<category_id>` | Admin |
| Products | `GET /api/products`, `GET /api/products/search`, `GET /api/products/brands`, `GET /api/products/category/<category_id>`, `GET /api/products/<product_id>`, `POST /api/products/compare` | Public / Optional Auth |
| Products | `POST /api/products`, `PUT /api/products/<product_id>`, `DELETE /api/products/<product_id>` | Admin |
| Reviews | `GET /api/reviews/<product_id>` | Public |
| Reviews | `POST /api/reviews`, `GET /api/reviews/my-reviews`, `PUT /api/reviews/<review_id>`, `DELETE /api/reviews/<review_id>` | Authenticated (Owner / Admin) |
| AI / ML | `POST /api/ai/analyze-sentiment`, `POST /api/ai/predict-svm`, `POST /api/ai/analyze-review`, `GET /api/ai/product-sentiment/<product_id>`, `GET /api/ai/model-metrics` | Public |
| Recommendations | `GET /api/recommendations/top-rated`, `GET /api/recommendations/trending`, `GET /api/recommendations/similar/<product_id>` | Public |
| Recommendations | `GET /api/recommendations/personalized`, `GET /api/recommendations/history` | Authenticated |
| Admin | `GET /api/admin/dashboard`, `GET /api/admin/users`, `PUT /api/admin/users/<user_id>/status`, `GET /api/admin/products`, `GET /api/admin/reviews`, `GET /api/admin/sentiment-statistics`, `GET /api/admin/recommendation-statistics` | Admin |

---

## Automated Testing

Run the full API, ML, and security test suite from the project root:
```powershell
backend\venv\Scripts\python.exe -m unittest discover -s backend\tests -p "test_*.py" -v
```

---

## Production Deployment Guide

1. **Backend (Render / Railway / Cloud VM):**
   - Root directory: `backend`
   - Build command: `pip install -r requirements.txt && pip install gunicorn && python -m nltk.downloader vader_lexicon stopwords wordnet && python ml/train_model.py`
   - Start command: `gunicorn wsgi:application --bind 0.0.0.0:$PORT --workers 2` (configured in `backend/Procfile`)
   - Set environment variables: `MONGODB_URI`, `MONGODB_DB_NAME`, `JWT_SECRET_KEY`, `CORS_ORIGINS=https://your-frontend-domain.com`, `FLASK_ENV=production`
2. **Frontend (Vercel / Netlify):**
   - Root directory: `frontend`
   - Build command: `npm run build`
   - Output directory: `dist`
   - Set environment variable: `VITE_API_BASE_URL=https://your-backend-domain.com/api`
   - SPA routing is preconfigured via `frontend/vercel.json` and `frontend/public/_redirects`.
