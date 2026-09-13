<div align="center">

# 🚌 MobiTicket
### Public Transport Demand Forecasting & Capacity Intelligence

*An enterprise-grade machine learning platform for predicting intercity passenger seat demand, optimizing fleet dispatch schedules, and maximizing route revenue across East African transit corridors.*

<p align="center">
  <a href="#-quick-start">Quick Start</a> •
  <a href="#-key-features">Key Features</a> •
  <a href="#-model-performance">Model Performance</a> •
  <a href="#-tech-stack">Tech Stack</a> •
  <a href="#-api-reference">API</a> •
  <a href="#-author">Author</a>
</p>

[![Python Version](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.2%2B-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Random Forest](https://img.shields.io/badge/Model-Random_Forest-10B981?style=flat-square)](https://scikit-learn.org/)
[![Flask](https://img.shields.io/badge/Flask-3.x-000000?style=flat-square&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square)](LICENSE)

</div>

---

## ⚡ Overview

In regional transit networks, fluctuating passenger demand leads to either overcrowded vehicles or costly under-utilized trips. **MobiTicket Demand Intelligence** is a complete data science and predictive analytics platform trained on over **51,000 passenger bookings** across 17 regional towns connecting into Nairobi, Kenya.

- 🎯 **Seat Demand Forecasting**: Simulates scheduled rides to predict expected seat bookings and occupancy rates.
- 💰 **Revenue Estimation**: Computes dynamic route revenue projections based on historical ticket pricing.
- 📈 **Route Analytics**: Analyzes peak departure timeframes, day-of-week trends, and route popularity rankings.
- 🌐 **Interactive Dashboard**: Sleek web interface with live prediction simulation and responsive telemetry charts.

---

## 📊 Model Performance & Metrics

The production model was trained, tuned, and evaluated across multiple regressors (Linear Regression, Gradient Boosting, and Random Forest) using 5-fold cross-validation and Grid Search.

| Metric | Score | Practical Meaning |
|:---|:---|:---|
| **$R^2$ Score** | **`67.5%`** | Explains over two-thirds of ticket booking variance |
| **Mean Absolute Error (MAE)** | **`±3.1 seats`** | Typical error margin per vehicle dispatch |
| **Root Mean Squared Error (RMSE)** | **`4.98 seats`** | Low penalty on extreme outlier departures |
| **Training Records** | **`51,645`** | Booking events across 17 origins |

### 🔍 Key Demand Drivers (Feature Importance)
1. **Departure Time (Minutes)**: `27.5%` (Early morning and late evening peaks dominate sales)
2. **Route Popularity Index**: `26.3%` (High-density hubs like Kisii and Rongo vs. feeder towns)
3. **Origin Station**: `11.3%` (Geographical passenger density)
4. **Calendar Periodicity**: `21.5%` (Week of year, day of month, and month-end travel surges)

---

## 🛠️ Tech Stack

| Layer | Technology | Purpose |
|:---|:---|:---|
| **Machine Learning** | Scikit-Learn, Random Forest, NumPy | Regression model, label encoders, standard scaling |
| **Data Processing** | Pandas, SciPy | Aggregations, feature engineering, statistical metrics |
| **Web Server & API** | Python, Flask, Flask-CORS | Interactive prediction endpoints & static dashboard |
| **Frontend UI** | HTML5, CSS3, Chart.js 4, Google Fonts | Responsive operational command center |

---

## 🚀 Quick Start

Get the MobiTicket platform running in under 2 minutes:

### 1. Clone & Navigate
```bash
git clone https://github.com/ganagowda24/Capstone.git
cd Capstone
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Launch Dashboard & API
```bash
python run.py
```

> 🌐 **Dashboard**: Open **[http://localhost:5002](http://localhost:5002)** in your browser.

---

## 📡 API Reference

<details>
<summary><b>🔍 View REST API Endpoints</b></summary>
<br>

| Method | Endpoint | Description | Payload Sample |
|:---|:---|:---|:---|
| `GET` | `/` | Web prediction interface | None |
| `GET` | `/api/health` | Model status & loaded feature columns | None |
| `GET` | `/api/stats` | Route popularity & model metrics | None |
| `POST` | `/api/predict` | Real-time seat demand inference | See below |

#### Sample Prediction Request (`POST /api/predict`):
```json
{
  "travel_from": "Kisii",
  "car_type": "Bus",
  "travel_date": "2026-10-15",
  "travel_time": "07:30",
  "max_capacity": 49
}
```

#### Sample Response:
```json
{
  "success": true,
  "predicted_seats": 28.4,
  "max_capacity": 49,
  "occupancy_rate": 58.0,
  "estimated_revenue": 22720,
  "route_popularity": 3020
}
```

</details>

---

## 📂 Project Structure

```text
Capstone/
├── .gitignore                      # Git ignore rules for virtualenvs, caches & IDEs
├── README.md                       # Platform documentation
├── requirements.txt                # Python package dependencies
├── run.py                          # Unified platform runner
├── app.py                          # Flask REST API & Web Dashboard
├── capstone_project.py             # Full Data Science pipeline & EDA script
├── ds_capstone.md                  # Detailed data science technical report
├── mobiticket_demand_model.pkl     # Pre-trained Random Forest model artifacts
└── train_revised.csv               # Historical ticket booking dataset (51k+ records)
```

---

## 👨‍💻 Author

**Gana Gowda**
- **GitHub**: [@ganagowda24](https://github.com/ganagowda24)
- **Repository**: [Capstone](https://github.com/ganagowda24/Capstone)
- **Email**: [ganagowda24@gmail.com](mailto:ganagowda24@gmail.com)

---

## 📄 License

Distributed under the **MIT License**. See `LICENSE` for details.
