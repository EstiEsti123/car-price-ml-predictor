# Car Price ML Predictor 🚗✨

An End-to-End Machine Learning web application that predicts the market value of used cars based on historical data. This project features a clean, responsive user interface connected to a modern Python backend powering a predictive AI model.

---

## 🚀 Features
* **AI-Powered Predictions:** Uses a trained Machine Learning model (`RandomForestRegressor`) to estimate car prices.
* **Feature Importance Insights:** Dynamically identifies and displays the top factor influencing the specific car's valuation (e.g., Original Price, Year).
* **Modern Tech Stack:** Fast asynchronous API communication with lightweight, beautiful frontend design.
* **Full CORS Support:** Ready for seamless communication between frontend and backend environments.

---

## 🛠️ Tech Stack

### Frontend
* **HTML5 & CSS3:** Clean, centered card-based UI with interactive success/error state handling.
* **JavaScript (ES6):** Asynchronous `Fetch API` for sending payload requests to the backend server.

### Backend & Machine Learning
* **Python:** Core programming language.
* **FastAPI:** High-performance, modern web framework for building APIs.
* **Scikit-Learn:** Used for data preprocessing (`StandardScaler`, `get_dummies`) and building the regression model (`RandomForestRegressor`).
* **Pandas:** For structural data manipulation and CSV parsing.
* **Uvicorn:** Lightning-fast ASGI server implementation.

---

## 📊 How It Works
1. **Data Processing:** When the server boots up, it loads `car data.csv`, cleans missing entries, encodes categorical variables, and normalizes numerical features using `StandardScaler`.
2. **Model Training:** A Random Forest model trains instantly on the dataset, achieving high-accuracy predictions on car depreciation curves.
3. **API Request:** The user inputs the car's manufacture year, original price, and current mileage. The frontend sends this data via a POST request to `/predict`.
4. **Insight Generation:** The backend predicts the value, evaluates feature importances to determine the biggest price driver, and responds with a JSON payload.

---

## 💻 Getting Started

### Prerequisites
* Python 3.8+
* A modern web browser

### Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/YOUR-USERNAME/car-price-ml-predictor.git](https://github.com/YOUR-USERNAME/car-price-ml-predictor.git)
   cd car-price-ml-predictor
