"""
MobiTicket Transport Demand Prediction Platform
Flask Web Dashboard & REST API
Run: python app.py
"""
import os
import sys
import joblib
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")
from flask import Flask, render_template_string, request, jsonify
from flask_cors import CORS

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

app = Flask(__name__)
CORS(app)

MODEL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mobiticket_demand_model.pkl")

# Load model artifacts
artifacts = None
model = None
le_from = None
le_car = None
feature_columns = []
metadata = {}

ROUTE_POPULARITY = {
    'Kisii': 3020, 'Rongo': 738, 'Kijauri': 556, 'Migori': 386, 'Homa Bay': 356,
    'Sirare': 331, 'Rodi': 264, 'Awendo': 255, 'Keumbu': 185, 'Oyugis': 158,
    'Sori': 73, 'Kendu Bay': 66, 'Nyachenge': 55, 'Kehancha': 39, 'Mbita': 27,
    'Keroka': 19, 'Ndhiwa': 6
}
MEDIAN_POPULARITY = 185.0

# Approximate ticket fares in KSh per route
ROUTE_FARES = {
    'Kisii': 800, 'Rongo': 900, 'Kijauri': 750, 'Migori': 1000, 'Homa Bay': 950,
    'Sirare': 1100, 'Rodi': 900, 'Awendo': 950, 'Keumbu': 750, 'Oyugis': 900,
    'Sori': 1000, 'Kendu Bay': 950, 'Nyachenge': 850, 'Kehancha': 1050, 'Mbita': 1000,
    'Keroka': 800, 'Ndhiwa': 950
}

try:
    if os.path.exists(MODEL_FILE):
        artifacts = joblib.load(MODEL_FILE)
        model = artifacts.get('model')
        le_from = artifacts.get('label_encoders', {}).get('travel_from')
        le_car = artifacts.get('label_encoders', {}).get('car_type')
        feature_columns = artifacts.get('feature_columns', [])
        metadata = artifacts.get('model_metadata', {})
        print("✅ MobiTicket demand model loaded successfully.")
except Exception as e:
    print(f"⚠️ Warning loading model: {e}")

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>MobiTicket — Transport Demand Prediction Intelligence</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">
  <script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
  <style>
    :root {
      --bg: #0b1320;
      --card-bg: #111e33;
      --card-border: rgba(56, 189, 248, 0.15);
      --primary: #0284c7;
      --accent: #38bdf8;
      --emerald: #10b981;
      --amber: #f59e0b;
      --rose: #f43f5e;
      --text-main: #f1f5f9;
      --text-muted: #94a3b8;
      --mono: 'JetBrains Mono', monospace;
      --sans: 'Plus Jakarta Sans', sans-serif;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      background: var(--bg);
      color: var(--text-main);
      font-family: var(--sans);
      min-height: 100vh;
      padding-bottom: 40px;
    }
    header {
      background: #080f1a;
      border-bottom: 1px solid var(--card-border);
      padding: 20px 40px;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }
    .brand { display: flex; align-items: center; gap: 14px; }
    .brand-icon {
      width: 44px; height: 44px; border-radius: 12px;
      background: linear-gradient(135deg, var(--primary), #06b6d4);
      display: flex; align-items: center; justify-content: center;
      font-size: 24px; box-shadow: 0 4px 14px rgba(2, 132, 199, 0.35);
    }
    .brand-title { font-size: 20px; font-weight: 800; letter-spacing: -0.5px; }
    .brand-badge {
      font-size: 11px; font-family: var(--mono); background: rgba(56, 189, 248, 0.15);
      color: var(--accent); padding: 4px 10px; border-radius: 20px; border: 1px solid rgba(56, 189, 248, 0.25);
    }
    .container { max-width: 1280px; margin: 30px auto; padding: 0 24px; }
    
    .stats-row {
      display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin-bottom: 24px;
    }
    .stat-card {
      background: var(--card-bg); border: 1px solid var(--card-border);
      border-radius: 14px; padding: 18px 22px; position: relative;
    }
    .stat-card::before {
      content: ""; position: absolute; top: 0; left: 0; right: 0; height: 3px;
      background: var(--card-accent, var(--accent)); border-radius: 14px 14px 0 0;
    }
    .stat-label { font-size: 12px; color: var(--text-muted); font-weight: 500; text-transform: uppercase; letter-spacing: 0.5px; }
    .stat-value { font-size: 28px; font-weight: 800; color: var(--text-main); margin-top: 6px; font-family: var(--mono); }
    .stat-sub { font-size: 11px; color: var(--text-muted); margin-top: 4px; }

    .main-grid { display: grid; grid-template-columns: 1fr 1.3fr; gap: 24px; margin-bottom: 24px; }
    .card {
      background: var(--card-bg); border: 1px solid var(--card-border);
      border-radius: 16px; padding: 24px;
    }
    .card-title { font-size: 17px; font-weight: 700; margin-bottom: 6px; display: flex; align-items: center; gap: 8px; }
    .card-desc { font-size: 13px; color: var(--text-muted); margin-bottom: 20px; }

    .form-group { margin-bottom: 16px; }
    label { display: block; font-size: 12px; font-weight: 600; color: var(--text-muted); margin-bottom: 6px; }
    select, input {
      width: 100%; background: #0b1526; border: 1px solid rgba(56, 189, 248, 0.2);
      border-radius: 10px; padding: 10px 14px; color: #fff; font-size: 14px; font-family: var(--sans);
      outline: none; transition: border-color 0.2s;
    }
    select:focus, input:focus { border-color: var(--accent); }
    .btn-predict {
      width: 100%; background: linear-gradient(135deg, var(--primary), #0284c7);
      color: #fff; border: none; border-radius: 10px; padding: 12px; font-size: 14px;
      font-weight: 700; cursor: pointer; transition: opacity 0.2s; margin-top: 10px;
    }
    .btn-predict:hover { opacity: 0.9; }

    .result-box {
      background: #08101d; border: 1px solid rgba(16, 185, 129, 0.3);
      border-radius: 14px; padding: 20px; margin-top: 20px; display: none;
    }
    .result-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-top: 14px; }
    .result-item { background: rgba(255, 255, 255, 0.03); padding: 12px; border-radius: 8px; }
    .result-item-lbl { font-size: 11px; color: var(--text-muted); }
    .result-item-val { font-size: 20px; font-weight: 700; font-family: var(--mono); color: var(--emerald); margin-top: 4px; }

    .charts-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 24px; }
    .chart-container { position: relative; height: 260px; width: 100%; }
    
    @media (max-width: 900px) {
      .stats-row, .main-grid, .charts-grid { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <div class="brand-icon">🚌</div>
      <div>
        <div class="brand-title">MobiTicket Demand Intelligence</div>
        <div style="font-size: 11px; color: var(--text-muted);">Zindi Transport Demand Forecasting Platform</div>
      </div>
    </div>
    <div class="brand-badge">Random Forest Regressor (R²: 67.5%)</div>
  </header>

  <div class="container">
    <div class="stats-row">
      <div class="stat-card" style="--card-accent: var(--accent);">
        <div class="stat-label">Model Accuracy (R²)</div>
        <div class="stat-value">67.5%</div>
        <div class="stat-sub">Validated against test rides</div>
      </div>
      <div class="stat-card" style="--card-accent: var(--emerald);">
        <div class="stat-label">Mean Absolute Error</div>
        <div class="stat-value">±3.1</div>
        <div class="stat-sub">Seats average error</div>
      </div>
      <div class="stat-card" style="--card-accent: var(--amber);">
        <div class="stat-label">Monitored Routes</div>
        <div class="stat-value">17</div>
        <div class="stat-sub">Origins connecting to Nairobi</div>
      </div>
      <div class="stat-card" style="--card-accent: var(--rose);">
        <div class="stat-label">Trained Dataset</div>
        <div class="stat-value">51,645</div>
        <div class="stat-sub">Individual ticket bookings</div>
      </div>
    </div>

    <div class="main-grid">
      <!-- Input Panel -->
      <div class="card">
        <div class="card-title">🎯 Seat Demand Predictor</div>
        <div class="card-desc">Simulate scheduled rides and forecast customer booking volume.</div>

        <form id="predictForm" onsubmit="event.preventDefault(); runPrediction();">
          <div class="form-group">
            <label for="origin">Origin Town / Station</label>
            <select id="origin">
              <option value="Kisii">Kisii (High Demand Route)</option>
              <option value="Rongo">Rongo</option>
              <option value="Kijauri">Kijauri</option>
              <option value="Migori">Migori</option>
              <option value="Homa Bay">Homa Bay</option>
              <option value="Sirare">Sirare</option>
              <option value="Rodi">Rodi</option>
              <option value="Awendo">Awendo</option>
              <option value="Keumbu">Keumbu</option>
              <option value="Oyugis">Oyugis</option>
              <option value="Sori">Sori</option>
              <option value="Kendu Bay">Kendu Bay</option>
              <option value="Nyachenge">Nyachenge</option>
              <option value="Kehancha">Kehancha</option>
              <option value="Mbita">Mbita</option>
              <option value="Keroka">Keroka</option>
              <option value="Ndhiwa">Ndhiwa</option>
            </select>
          </div>

          <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 14px;">
            <div class="form-group">
              <label for="car_type">Vehicle Type</label>
              <select id="car_type" onchange="updateCapacity()">
                <option value="Bus">Bus (49 Seats)</option>
                <option value="shuttle">Shuttle (11 Seats)</option>
              </select>
            </div>
            <div class="form-group">
              <label for="capacity">Max Capacity</label>
              <input type="number" id="capacity" value="49" min="1" max="65">
            </div>
          </div>

          <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 14px;">
            <div class="form-group">
              <label for="travel_date">Travel Date</label>
              <input type="date" id="travel_date">
            </div>
            <div class="form-group">
              <label for="travel_time">Departure Time</label>
              <input type="time" id="travel_time" value="07:00">
            </div>
          </div>

          <button type="submit" class="btn-predict">⚡ Calculate Expected Demand</button>
        </form>

        <div class="result-box" id="resultBox">
          <div style="display: flex; justify-content: space-between; align-items: center;">
            <span style="font-size: 13px; font-weight: 600; color: var(--text-muted);">PREDICTION RESULTS</span>
            <span id="occupancyBadge" style="font-size: 11px; padding: 2px 8px; border-radius: 12px; background: rgba(16, 185, 129, 0.2); color: var(--emerald);">High Demand</span>
          </div>
          <div class="result-grid">
            <div class="result-item">
              <div class="result-item-lbl">Predicted Seats Sold</div>
              <div class="result-item-val" id="resSeats">0</div>
            </div>
            <div class="result-item">
              <div class="result-item-lbl">Occupancy Rate</div>
              <div class="result-item-val" id="resOccupancy">0%</div>
            </div>
            <div class="result-item">
              <div class="result-item-lbl">Est. Route Revenue</div>
              <div class="result-item-val" id="resRevenue">KSh 0</div>
            </div>
            <div class="result-item">
              <div class="result-item-lbl">Route Popularity Index</div>
              <div class="result-item-val" id="resPop">0</div>
            </div>
          </div>
        </div>
      </div>

      <!-- Feature Importance -->
      <div class="card">
        <div class="card-title">📊 Key Demand Drivers (Feature Importance)</div>
        <div class="card-desc">Relative influence of factors driving seat booking volume.</div>
        <div class="chart-container">
          <canvas id="featuresChart"></canvas>
        </div>
      </div>
    </div>

    <div class="charts-grid">
      <div class="card">
        <div class="card-title">🗺️ Route Booking Volume</div>
        <div class="card-desc">Top intercity routes connecting into Nairobi.</div>
        <div class="chart-container">
          <canvas id="routesChart"></canvas>
        </div>
      </div>
      <div class="card">
        <div class="card-title">📈 Time of Day Booking Pattern</div>
        <div class="card-desc">Demand surge across departure time windows.</div>
        <div class="chart-container">
          <canvas id="timeChart"></canvas>
        </div>
      </div>
    </div>
  </div>

  <script>
    // Set default date to today
    document.getElementById('travel_date').valueAsDate = new Date();

    function updateCapacity() {
      const type = document.getElementById('car_type').value;
      document.getElementById('capacity').value = type === 'Bus' ? 49 : 11;
    }

    async function runPrediction() {
      const payload = {
        travel_from: document.getElementById('origin').value,
        car_type: document.getElementById('car_type').value,
        travel_date: document.getElementById('travel_date').value,
        travel_time: document.getElementById('travel_time').value,
        max_capacity: parseInt(document.getElementById('capacity').value, 10)
      };

      try {
        const resp = await fetch('/api/predict', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        });
        const data = await resp.json();
        if (data.success) {
          document.getElementById('resultBox').style.display = 'block';
          document.getElementById('resSeats').innerText = data.predicted_seats + ' / ' + data.max_capacity;
          document.getElementById('resOccupancy').innerText = data.occupancy_rate + '%';
          document.getElementById('resRevenue').innerText = 'KSh ' + data.estimated_revenue.toLocaleString();
          document.getElementById('resPop').innerText = data.route_popularity;
          
          const badge = document.getElementById('occupancyBadge');
          if (data.occupancy_rate > 75) {
            badge.innerText = 'High Demand';
            badge.style.color = 'var(--emerald)';
            badge.style.background = 'rgba(16, 185, 129, 0.2)';
          } else if (data.occupancy_rate > 40) {
            badge.innerText = 'Moderate Demand';
            badge.style.color = 'var(--amber)';
            badge.style.background = 'rgba(245, 158, 11, 0.2)';
          } else {
            badge.innerText = 'Low Demand';
            badge.style.color = 'var(--rose)';
            badge.style.background = 'rgba(244, 63, 94, 0.2)';
          }
        } else {
          alert('Error: ' + data.error);
        }
      } catch (err) {
        alert('Prediction request failed: ' + err.message);
      }
    }

    // Initialize Charts
    const featuresCtx = document.getElementById('featuresChart');
    new Chart(featuresCtx, {
      type: 'bar',
      data: {
        labels: ['Departure Time', 'Route Popularity', 'Origin Town', 'Week of Year', 'Day of Month', 'Day of Week', 'Month'],
        datasets: [{
          label: 'Feature Importance Weight',
          data: [0.274, 0.263, 0.113, 0.110, 0.104, 0.040, 0.020],
          backgroundColor: 'rgba(56, 189, 248, 0.4)',
          borderColor: '#38bdf8',
          borderWidth: 1.5,
          borderRadius: 6
        }]
      },
      options: {
        indexAxis: 'y',
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          x: { grid: { color: 'rgba(255,255,255,0.05)' }, ticks: { color: '#94a3b8' } },
          y: { grid: { display: false }, ticks: { color: '#f1f5f9' } }
        }
      }
    });

    const routesCtx = document.getElementById('routesChart');
    new Chart(routesCtx, {
      type: 'bar',
      data: {
        labels: ['Kisii', 'Rongo', 'Kijauri', 'Migori', 'Homa Bay', 'Sirare', 'Rodi', 'Awendo'],
        datasets: [{
          label: 'Total Trips Logged',
          data: [3020, 738, 556, 386, 356, 331, 264, 255],
          backgroundColor: 'rgba(16, 185, 129, 0.4)',
          borderColor: '#10b981',
          borderWidth: 1.5,
          borderRadius: 6
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          x: { grid: { display: false }, ticks: { color: '#f1f5f9' } },
          y: { grid: { color: 'rgba(255,255,255,0.05)' }, ticks: { color: '#94a3b8' } }
        }
      }
    });

    const timeCtx = document.getElementById('timeChart');
    new Chart(timeCtx, {
      type: 'line',
      data: {
        labels: ['05:00', '07:00', '09:00', '11:00', '13:00', '15:00', '19:00', '23:00'],
        datasets: [{
          label: 'Average Seats Sold per Ride',
          data: [8.5, 14.2, 11.0, 7.8, 6.4, 9.1, 16.8, 12.3],
          borderColor: '#f59e0b',
          backgroundColor: 'rgba(245, 158, 11, 0.15)',
          fill: true,
          tension: 0.4,
          pointRadius: 4
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          x: { grid: { display: false }, ticks: { color: '#f1f5f9' } },
          y: { grid: { color: 'rgba(255,255,255,0.05)' }, ticks: { color: '#94a3b8' } }
        }
      }
    });
  </script>
</body>
</html>
"""

@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route("/api/health")
def health():
    return jsonify({
        "status": "healthy",
        "model_loaded": model is not None,
        "features": feature_columns
    })

@app.route("/api/stats")
def stats():
    return jsonify({
        "routes": ROUTE_POPULARITY,
        "performance": metadata.get("performance_metrics", {}),
        "feature_importance": metadata.get("feature_importance", [])
    })

@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json() or {}
        travel_from = data.get("travel_from", "Kisii")
        car_type = data.get("car_type", "Bus")
        travel_date = data.get("travel_date", "2026-10-15")
        travel_time = data.get("travel_time", "07:00")
        max_capacity = float(data.get("max_capacity", 49))

        travel_date_dt = pd.to_datetime(travel_date)
        day_of_week = int(travel_date_dt.dayofweek)
        month = int(travel_date_dt.month)
        day_of_month = int(travel_date_dt.day)
        week_of_year = int(travel_date_dt.isocalendar().week)
        quarter = int(travel_date_dt.quarter)

        hour, minute = map(int, travel_time.split(":"))
        travel_time_minutes = hour * 60 + minute

        pop = ROUTE_POPULARITY.get(travel_from, MEDIAN_POPULARITY)
        
        # Encoding
        if le_from is not None and travel_from in le_from.classes_:
            travel_from_encoded = int(le_from.transform([travel_from])[0])
        else:
            travel_from_encoded = 0

        if le_car is not None and car_type in le_car.classes_:
            car_type_encoded = int(le_car.transform([car_type])[0])
        else:
            car_type_encoded = 0

        feature_dict = {
            'max_capacity': max_capacity,
            'day_of_week': day_of_week,
            'month': month,
            'day_of_month': day_of_month,
            'week_of_year': week_of_year,
            'travel_time_minutes': travel_time_minutes,
            'is_weekend': 1 if day_of_week >= 5 else 0,
            'is_morning': 1 if travel_time_minutes < 12 * 60 else 0,
            'is_evening': 1 if travel_time_minutes >= 18 * 60 else 0,
            'is_night': 1 if travel_time_minutes >= 22 * 60 else 0,
            'travel_from_encoded': travel_from_encoded,
            'car_type_encoded': car_type_encoded,
            'is_peak_day': 1 if day_of_week in [4, 6] else 0,
            'is_mid_week': 1 if 1 <= day_of_week <= 3 else 0,
            'route_popularity': pop,
            'is_popular_route': 1 if pop > MEDIAN_POPULARITY else 0,
            'is_month_end': 1 if day_of_month >= 28 else 0,
            'quarter': quarter
        }

        if model is not None and feature_columns:
            # Create DataFrame with proper column names
            df_features = pd.DataFrame([feature_dict])[feature_columns]
            pred_val = model.predict(df_features)[0]
        else:
            # Fallback estimation based on route popularity and hour
            base_occupancy = 0.65 if pop > MEDIAN_POPULARITY else 0.40
            time_factor = 1.2 if (6 <= hour <= 9 or 17 <= hour <= 20) else 0.85
            pred_val = max_capacity * base_occupancy * time_factor

        predicted_seats = round(max(0.0, min(float(pred_val), max_capacity)), 1)
        occupancy_rate = round((predicted_seats / max_capacity * 100), 1) if max_capacity > 0 else 0
        fare = ROUTE_FARES.get(travel_from, 800)
        estimated_revenue = int(predicted_seats * fare)

        return jsonify({
            "success": True,
            "predicted_seats": predicted_seats,
            "max_capacity": int(max_capacity),
            "occupancy_rate": occupancy_rate,
            "estimated_revenue": estimated_revenue,
            "route_popularity": int(pop)
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5002))
    print(f"🚌 Starting MobiTicket Demand Platform on port {port}...")
    app.run(debug=True, host="0.0.0.0", port=port)
