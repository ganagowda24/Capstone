## Cell 1: Import Libraries and Load Data
```python
# Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

print("🚌 MOBITICKET TRANSPORT DEMAND PREDICTION")
print("=" * 50)
print("📊 Loading and analyzing transport booking data...")
```

## Cell 2: Data Loading and Initial Exploration
```python
# Load the dataset
df = pd.read_csv("train_revised.csv")

print(f"📋 INITIAL DATA OVERVIEW")
print(f"Dataset shape: {df.shape}")
print(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

print(f"\n🔍 Data Types:")
print(df.dtypes)

print(f"\n📊 Basic Statistics:")
print(df.describe())

print(f"\n🚩 Missing Values:")
missing_data = df.isnull().sum()
if missing_data.sum() > 0:
    print(missing_data[missing_data > 0])
else:
    print("No missing values found!")

print(f"\n🎯 Unique Values per Column:")
for col in df.columns:
    print(f"{col}: {df[col].nunique()} unique values")
```

## Cell 3: Data Aggregation and Target Variable Creation
```python
# Aggregate data by ride to create our target variable (seats sold per ride)
print("🔄 AGGREGATING DATA BY RIDE")
print("=" * 40)

rides_df = df.groupby('ride_id').agg({
    'seat_number': 'count',           # Count of seats = seats sold
    'max_capacity': 'first',          # Vehicle capacity
    'travel_date': 'first',           # Travel date
    'travel_time': 'first',           # Departure time
    'travel_from': 'first',           # Origin city
    'travel_to': 'first',             # Destination (all to Nairobi)
    'car_type': 'first'               # Vehicle type
}).reset_index()

# Rename for clarity
rides_df.rename(columns={'seat_number': 'seats_sold'}, inplace=True)

print(f"✅ Aggregated dataset shape: {rides_df.shape}")
print(f"📈 Target variable (seats_sold) statistics:")
print(rides_df['seats_sold'].describe())

# Check data quality
print(f"\n🔍 Data Quality Checks:")
print(f"Rides with zero seats sold: {(rides_df['seats_sold'] == 0).sum()}")
print(f"Rides exceeding capacity: {(rides_df['seats_sold'] > rides_df['max_capacity']).sum()}")
print(f"Average occupancy rate: {(rides_df['seats_sold'] / rides_df['max_capacity']).mean():.2%}")
```

## Cell 4: Advanced Feature Engineering
```python
# Convert travel_date to datetime and extract features
print("🛠️ FEATURE ENGINEERING")
print("=" * 30)

rides_df['travel_date'] = pd.to_datetime(rides_df['travel_date'], format='%d-%m-%y')

# Extract comprehensive date features
rides_df['day_of_week'] = rides_df['travel_date'].dt.dayofweek
rides_df['month'] = rides_df['travel_date'].dt.month
rides_df['day_of_month'] = rides_df['travel_date'].dt.day
rides_df['week_of_year'] = rides_df['travel_date'].dt.isocalendar().week
rides_df['quarter'] = rides_df['travel_date'].dt.quarter
rides_df['is_weekend'] = (rides_df['day_of_week'] >= 5).astype(int)
rides_df['is_month_end'] = (rides_df['day_of_month'] >= 28).astype(int)

# Convert travel_time to minutes from midnight
def time_to_minutes(time_str):
    try:
        hour, minute = map(int, time_str.split(':'))
        return hour * 60 + minute
    except:
        return np.nan

rides_df['travel_time_minutes'] = rides_df['travel_time'].apply(time_to_minutes)

# Create time-based features
rides_df['is_morning'] = (rides_df['travel_time_minutes'] < 12*60).astype(int)
rides_df['is_evening'] = (rides_df['travel_time_minutes'] >= 18*60).astype(int)
rides_df['is_night'] = (rides_df['travel_time_minutes'] >= 22*60).astype(int)

# Business logic features
rides_df['occupancy_rate'] = rides_df['seats_sold'] / rides_df['max_capacity']
rides_df['is_peak_day'] = ((rides_df['day_of_week'] == 4) | (rides_df['day_of_week'] == 6)).astype(int)  # Friday & Sunday
rides_df['is_mid_week'] = rides_df['day_of_week'].between(1, 3).astype(int)  # Tue-Thu

# Route popularity (based on frequency)
route_popularity = rides_df['travel_from'].value_counts()
rides_df['route_popularity'] = rides_df['travel_from'].map(route_popularity)
rides_df['is_popular_route'] = (rides_df['route_popularity'] > route_popularity.median()).astype(int)

print("✅ Feature engineering completed!")
print(f"📊 Total features created: {len(rides_df.columns)}")

# Display feature summary
feature_summary = pd.DataFrame({
    'Feature': rides_df.columns,
    'Type': rides_df.dtypes,
    'Unique_Values': [rides_df[col].nunique() for col in rides_df.columns],
    'Missing_Values': [rides_df[col].isnull().sum() for col in rides_df.columns]
})
print("\n📋 Feature Summary:")
print(feature_summary)
```

## Cell 5: Comprehensive Exploratory Data Analysis
```python
# Create comprehensive visualizations
print("📊 EXPLORATORY DATA ANALYSIS")
print("=" * 35)

fig = plt.figure(figsize=(20, 16))

# 1. Target variable distribution
plt.subplot(3, 4, 1)
plt.hist(rides_df['seats_sold'], bins=30, edgecolor='black', alpha=0.7)
plt.title('Distribution of Seats Sold', fontsize=12, fontweight='bold')
plt.xlabel('Seats Sold')
plt.ylabel('Frequency')

# 2. Occupancy rate distribution
plt.subplot(3, 4, 2)
plt.hist(rides_df['occupancy_rate'], bins=30, edgecolor='black', alpha=0.7, color='orange')
plt.title('Occupancy Rate Distribution', fontsize=12, fontweight='bold')
plt.xlabel('Occupancy Rate')
plt.ylabel('Frequency')

# 3. Seats sold by origin (top 10)
plt.subplot(3, 4, 3)
top_routes = rides_df['travel_from'].value_counts().head(10)
sns.barplot(x=top_routes.values, y=top_routes.index)
plt.title('Top 10 Routes by Frequency', fontsize=12, fontweight='bold')
plt.xlabel('Number of Rides')

# 4. Average seats sold by origin
plt.subplot(3, 4, 4)
avg_seats_by_route = rides_df.groupby('travel_from')['seats_sold'].mean().sort_values(ascending=False).head(10)
sns.barplot(x=avg_seats_by_route.values, y=avg_seats_by_route.index, palette='viridis')
plt.title('Average Seats Sold by Route', fontsize=12, fontweight='bold')
plt.xlabel('Average Seats Sold')

# 5. Seats sold by day of week
plt.subplot(3, 4, 5)
day_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
rides_df['day_name'] = rides_df['day_of_week'].map(lambda x: day_names[x])
sns.boxplot(data=rides_df, x='day_name', y='seats_sold')
plt.title('Demand by Day of Week', fontsize=12, fontweight='bold')
plt.xticks(rotation=45)

# 6. Seats sold by month
plt.subplot(3, 4, 6)
monthly_demand = rides_df.groupby('month')['seats_sold'].mean()
plt.plot(monthly_demand.index, monthly_demand.values, marker='o', linewidth=2, markersize=8)
plt.title('Seasonal Demand Pattern', fontsize=12, fontweight='bold')
plt.xlabel('Month')
plt.ylabel('Average Seats Sold')
plt.grid(True, alpha=0.3)

# 7. Demand by departure time
plt.subplot(3, 4, 7)
rides_df['departure_hour'] = rides_df['travel_time_minutes'] // 60
hourly_demand = rides_df.groupby('departure_hour')['seats_sold'].mean()
plt.plot(hourly_demand.index, hourly_demand.values, marker='s', linewidth=2, markersize=6, color='red')
plt.title('Demand by Departure Hour', fontsize=12, fontweight='bold')
plt.xlabel('Hour of Day')
plt.ylabel('Average Seats Sold')
plt.grid(True, alpha=0.3)

# 8. Vehicle capacity vs seats sold
plt.subplot(3, 4, 8)
plt.scatter(rides_df['max_capacity'], rides_df['seats_sold'], alpha=0.6)
plt.plot([0, rides_df['max_capacity'].max()], [0, rides_df['max_capacity'].max()], 'r--', alpha=0.8)
plt.title('Capacity vs Actual Sales', fontsize=12, fontweight='bold')
plt.xlabel('Vehicle Capacity')
plt.ylabel('Seats Sold')

# 9. Car type analysis
plt.subplot(3, 4, 9)
car_type_stats = rides_df.groupby('car_type')['seats_sold'].mean().sort_values(ascending=False)
sns.barplot(x=car_type_stats.values, y=car_type_stats.index, palette='Set2')
plt.title('Average Demand by Vehicle Type', fontsize=12, fontweight='bold')
plt.xlabel('Average Seats Sold')

# 10. Weekend vs Weekday demand
plt.subplot(3, 4, 10)
weekend_comparison = rides_df.groupby('is_weekend')['seats_sold'].mean()
labels = ['Weekday', 'Weekend']
plt.bar(labels, weekend_comparison.values, color=['skyblue', 'lightcoral'])
plt.title('Weekend vs Weekday Demand', fontsize=12, fontweight='bold')
plt.ylabel('Average Seats Sold')

# 11. Route popularity impact
plt.subplot(3, 4, 11)
popularity_impact = rides_df.groupby('is_popular_route')['occupancy_rate'].mean()
labels = ['Less Popular', 'Popular Routes']
plt.bar(labels, popularity_impact.values, color=['lightgray', 'gold'])
plt.title('Route Popularity Impact', fontsize=12, fontweight='bold')
plt.ylabel('Average Occupancy Rate')

# 12. Time series trend
plt.subplot(3, 4, 12)
daily_trend = rides_df.groupby('travel_date')['seats_sold'].mean().rolling(window=7).mean()
plt.plot(daily_trend.index, daily_trend.values, linewidth=2, color='purple')
plt.title('7-Day Moving Average Demand', fontsize=12, fontweight='bold')
plt.xlabel('Date')
plt.ylabel('Average Seats Sold')
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()

# Print key insights
print("\n🔍 KEY INSIGHTS FROM EDA:")
print(f"• Peak demand day: {day_names[rides_df.groupby('day_of_week')['seats_sold'].mean().idxmax()]}")
print(f"• Best performing route: {avg_seats_by_route.index[0]} ({avg_seats_by_route.iloc[0]:.1f} avg seats)")
print(f"• Peak departure hour: {hourly_demand.idxmax()}:00")
print(f"• Weekend vs Weekday demand: {weekend_comparison[1]/weekend_comparison[0]:.1%} higher on weekends")
print(f"• Average occupancy rate: {rides_df['occupancy_rate'].mean():.1%}")
```

## Cell 6: Statistical Analysis and Correlation Matrix
```python
# Advanced statistical analysis
print("📈 STATISTICAL ANALYSIS")
print("=" * 25)

# Correlation analysis
numeric_cols = ['seats_sold', 'max_capacity', 'day_of_week', 'month', 'day_of_month', 
                'travel_time_minutes', 'is_weekend', 'is_morning', 'is_evening', 
                'route_popularity', 'is_popular_route', 'occupancy_rate']

correlation_matrix = rides_df[numeric_cols].corr()

# Create enhanced correlation heatmap
plt.figure(figsize=(14, 10))
mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
sns.heatmap(correlation_matrix, mask=mask, annot=True, cmap='RdBu_r', center=0,
            square=True, linewidths=0.5, cbar_kws={"shrink": .8}, fmt='.2f')
plt.title('Feature Correlation Matrix', fontsize=16, fontweight='bold', pad=20)
plt.tight_layout()
plt.show()

# Statistical tests
print("\n🧪 STATISTICAL TESTS:")

# Test 1: Weekend vs Weekday demand
weekend_demand = rides_df[rides_df['is_weekend'] == 1]['seats_sold']
weekday_demand = rides_df[rides_df['is_weekend'] == 0]['seats_sold']
t_stat, p_value = stats.ttest_ind(weekend_demand, weekday_demand)
print(f"Weekend vs Weekday T-test: t={t_stat:.3f}, p={p_value:.3f}")

# Test 2: Morning vs Evening departure
morning_demand = rides_df[rides_df['is_morning'] == 1]['seats_sold']
evening_demand = rides_df[rides_df['is_evening'] == 1]['seats_sold']
if len(evening_demand) > 0:
    t_stat2, p_value2 = stats.ttest_ind(morning_demand, evening_demand)
    print(f"Morning vs Evening T-test: t={t_stat2:.3f}, p={p_value2:.3f}")

# Test 3: Popular vs Less popular routes
popular_demand = rides_df[rides_df['is_popular_route'] == 1]['seats_sold']
less_popular_demand = rides_df[rides_df['is_popular_route'] == 0]['seats_sold']
t_stat3, p_value3 = stats.ttest_ind(popular_demand, less_popular_demand)
print(f"Route Popularity T-test: t={t_stat3:.3f}, p={p_value3:.3f}")

# Correlation insights
print(f"\n🔗 TOP CORRELATIONS WITH SEATS_SOLD:")
correlations = correlation_matrix['seats_sold'].abs().sort_values(ascending=False)[1:6]
for feature, corr in correlations.items():
    print(f"• {feature}: {corr:.3f}")
```

## Cell 7: Data Preprocessing for Machine Learning
```python
# Prepare data for machine learning
print("🤖 MACHINE LEARNING PREPARATION")
print("=" * 35)

# Encode categorical variables
le_from = LabelEncoder()
le_car_type = LabelEncoder()

rides_df['travel_from_encoded'] = le_from.fit_transform(rides_df['travel_from'])
rides_df['car_type_encoded'] = le_car_type.fit_transform(rides_df['car_type'])

# Create feature matrix
feature_columns = [
    'max_capacity', 'day_of_week', 'month', 'day_of_month', 'week_of_year',
    'travel_time_minutes', 'is_weekend', 'is_morning', 'is_evening', 'is_night',
    'travel_from_encoded', 'car_type_encoded', 'is_peak_day', 'is_mid_week',
    'route_popularity', 'is_popular_route', 'is_month_end', 'quarter'
]

X = rides_df[feature_columns]
y = rides_df['seats_sold']

print(f"✅ Feature matrix shape: {X.shape}")
print(f"✅ Target vector shape: {y.shape}")
print(f"📊 Features selected: {len(feature_columns)}")

# Split the data with stratification
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=pd.cut(y, bins=5, labels=False)
)

# Scale features for linear models
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"📊 Training set: {X_train.shape[0]} samples")
print(f"📊 Test set: {X_test.shape[0]} samples")
print(f"🎯 Target distribution in train set:")
print(pd.Series(y_train).describe())
```

## Cell 8: Model Training and Evaluation
```python
# Train and evaluate multiple models
print("🏆 MODEL TRAINING & EVALUATION")
print("=" * 35)

models = {
    'Linear Regression': LinearRegression(),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42)
}

results = {}
predictions = {}

for name, model in models.items():
    print(f"\n🔄 Training {name}...")
    
    if name == 'Linear Regression':
        # Use scaled features for linear regression
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        
        # Cross-validation with scaled features
        cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, 
                                  scoring='neg_mean_squared_error', n_jobs=-1)
    else:
        # Use original features for tree-based models
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        # Cross-validation
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, 
                                  scoring='neg_mean_squared_error', n_jobs=-1)
    
    # Calculate metrics
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    cv_rmse = np.sqrt(-cv_scores.mean())
    cv_std = np.sqrt(cv_scores.std())
    
    # Calculate additional metrics
    mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
    
    results[name] = {
        'RMSE': rmse,
        'MAE': mae,
        'R²': r2,
        'MAPE': mape,
        'CV_RMSE': cv_rmse,
        'CV_STD': cv_std
    }
    
    predictions[name] = y_pred
    
    print(f"✅ {name} Results:")
    print(f"   RMSE: {rmse:.3f}")
    print(f"   MAE: {mae:.3f}")
    print(f"   R²: {r2:.3f}")
    print(f"   MAPE: {mape:.2f}%")
    print(f"   CV RMSE: {cv_rmse:.3f} ± {cv_std:.3f}")

# Create results comparison
results_df = pd.DataFrame(results).T
print(f"\n📊 MODEL COMPARISON SUMMARY:")
print(results_df.round(3))

# Find best model
best_model_name = results_df['R²'].idxmax()
print(f"\n🏆 BEST MODEL: {best_model_name}")
print(f"   R² Score: {results_df.loc[best_model_name, 'R²']:.3f}")
print(f"   RMSE: {results_df.loc[best_model_name, 'RMSE']:.3f}")
```

## Cell 9: Model Visualization and Analysis
```python
# Visualize model performance
print("📊 MODEL PERFORMANCE VISUALIZATION")
print("=" * 40)

fig, axes = plt.subplots(2, 3, figsize=(18, 12))

# Model comparison bar chart
metrics = ['RMSE', 'MAE', 'R²', 'MAPE']
x_pos = np.arange(len(results))
model_names = list(results.keys())

for i, metric in enumerate(metrics[:3]):
    ax = axes[0, i]
    values = [results[model][metric] for model in model_names]
    bars = ax.bar(model_names, values, alpha=0.8)
    ax.set_title(f'{metric} Comparison', fontweight='bold')
    ax.set_ylabel(metric)
    
    # Add value labels on bars
    for bar, value in zip(bars, values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                f'{value:.3f}', ha='center', va='bottom')
    
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right')

# Actual vs Predicted scatter plots
for i, (name, y_pred) in enumerate(predictions.items()):
    ax = axes[1, i]
    ax.scatter(y_test, y_pred, alpha=0.6)
    
    # Perfect prediction line
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.8)
    
    ax.set_xlabel('Actual Seats Sold')
    ax.set_ylabel('Predicted Seats Sold')
    ax.set_title(f'{name}\nActual vs Predicted')
    
    # Add R² to plot
    r2_score_val = r2_score(y_test, y_pred)
    ax.text(0.05, 0.95, f'R² = {r2_score_val:.3f}', 
            transform=ax.transAxes, bbox=dict(boxstyle="round", facecolor='wheat'))

plt.tight_layout()
plt.show()

# Residual analysis for best model
best_predictions = predictions[best_model_name]
residuals = y_test - best_predictions

plt.figure(figsize=(15, 5))

# Residual plot
plt.subplot(1, 3, 1)
plt.scatter(best_predictions, residuals, alpha=0.6)
plt.axhline(y=0, color='r', linestyle='--')
plt.xlabel('Predicted Values')
plt.ylabel('Residuals')
plt.title(f'{best_model_name} - Residual Plot')

# Residual histogram
plt.subplot(1, 3, 2)
plt.hist(residuals, bins=30, edgecolor='black', alpha=0.7)
plt.xlabel('Residuals')
plt.ylabel('Frequency')
plt.title('Residual Distribution')

# Q-Q plot
plt.subplot(1, 3, 3)
stats.probplot(residuals, dist="norm", plot=plt)
plt.title('Q-Q Plot of Residuals')

plt.tight_layout()
plt.show()
```

## Cell 10: Hyperparameter Optimization
```python
# Advanced hyperparameter tuning
print("⚙️ HYPERPARAMETER OPTIMIZATION")
print("=" * 35)

# Random Forest hyperparameter tuning
rf_params = {
    'n_estimators': [100, 200, 300],
    'max_depth': [10, 15, 20, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'max_features': ['sqrt', 'log2', None]
}

print("🔍 Optimizing Random Forest...")
rf_grid = GridSearchCV(
    RandomForestRegressor(random_state=42, n_jobs=-1),
    rf_params, 
    cv=5, 
    scoring='neg_mean_squared_error',
    n_jobs=-1,
    verbose=1
)

rf_grid.fit(X_train, y_train)

print(f"✅ Best Random Forest Parameters:")
for param, value in rf_grid.best_params_.items():
    print(f"   {param}: {value}")
print(f"✅ Best CV Score (RMSE): {np.sqrt(-rf_grid.best_score_):.3f}")

# Gradient Boosting hyperparameter tuning
gb_params = {
    'n_estimators': [100, 200],
    'learning_rate': [0.05, 0.1, 0.15],
    'max_depth': [3, 5, 7],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2]
}

print(f"\n🔍 Optimizing Gradient Boosting...")
gb_grid = GridSearchCV(
    GradientBoostingRegressor(random_state=42),
    gb_params,
    cv=5,
    scoring='neg_mean_squared_error',
    n_jobs=-1,
    verbose=1
)

gb_grid.fit(X_train, y_train)

print(f"✅ Best Gradient Boosting Parameters:")
for param, value in gb_grid.best_params_.items():
    print(f"   {param}: {value}")
print(f"✅ Best CV Score (RMSE): {np.sqrt(-gb_grid.best_score_):.3f}")

# Evaluate optimized models
optimized_models = {
    'Optimized Random Forest': rf_grid.best_estimator_,
    'Optimized Gradient Boosting': gb_grid.best_estimator_
}

print(f"\n🏆 OPTIMIZED MODEL PERFORMANCE:")
optimized_results = {}

for name, model in optimized_models.items():
    y_pred_opt = model.predict(X_test)
    
    rmse_opt = np.sqrt(mean_squared_error(y_test, y_pred_opt))
    mae_opt = mean_absolute_error(y_test, y_pred_opt)
    r2_opt = r2_score(y_test, y_pred_opt)
    mape_opt = np.mean(np.abs((y_test - y_pred_opt) / y_test)) * 100
    
    optimized_results[name] = {
        'RMSE': rmse_opt,
        'MAE': mae_opt,
        'R²': r2_opt,
        'MAPE': mape_opt
    }
    
    print(f"\n✅ {name}:")
    print(f"   RMSE: {rmse_opt:.3f}")
    print(f"   MAE: {mae_opt:.3f}")
    print(f"   R²: {r2_opt:.3f}")
    print(f"   MAPE: {mape_opt:.2f}%")

# Select final best model
final_best_model = rf_grid.best_estimator_ if rf_grid.best_score_ > gb_grid.best_score_ else gb_grid.best_estimator_
final_model_name = 'Optimized Random Forest' if rf_grid.best_score_ > gb_grid.best_score_ else 'Optimized Gradient Boosting'

print(f"\n🎯 FINAL BEST MODEL: {final_model_name}")
```

## Cell 11: Feature Importance Analysis
```python
# Feature importance analysis
print("🔍 FEATURE IMPORTANCE ANALYSIS")
print("=" * 35)

# Get feature importance from the best model
if hasattr(final_best_model, 'feature_importances_'):
    feature_importance = pd.DataFrame({
        'feature': feature_columns,
        'importance': final_best_model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    # Create feature importance visualization
    plt.figure(figsize=(12, 8))
    
    # Top 15 features
    top_features = feature_importance.head(15)
    
    sns.barplot(data=top_features, y='feature', x='importance', palette='viridis')
    plt.title('Top 15 Feature Importance', fontsize=16, fontweight='bold')
    plt.xlabel('Importance Score')
    plt.ylabel('Features')
    
    # Add importance values on bars
    for i, (idx, row) in enumerate(top_features.iterrows()):
        plt.text(row['importance'] + 0.001, i, f'{row["importance"]:.3f}', 
                va='center', fontsize=10)
    
    plt.tight_layout()
    plt.show()
    
    print("🏆 TOP 10 MOST IMPORTANT FEATURES:")
    for i, (idx, row) in enumerate(feature_importance.head(10).iterrows(), 1):
        print(f"{i:2d}. {row['feature']:<25} {row['importance']:.4f}")
    
    # Feature importance categories
    time_features = ['day_of_week', 'month', 'travel_time_minutes', 'is_weekend', 'is_morning', 'is_evening', 'week_of_year', 'quarter']
    route_features = ['travel_from_encoded', 'route_popularity', 'is_popular_route']
    capacity_features = ['max_capacity']
    
    categories = {
        'Time-based': time_features,
        'Route-based': route_features,
        'Capacity-based': capacity_features
    }
    
    print(f"\n📊 FEATURE IMPORTANCE BY CATEGORY:")
    for category, features in categories.items():
        category_importance = feature_importance[feature_importance['feature'].isin(features)]['importance'].sum()
        print(f"{category:<15}: {category_importance:.3f}")
```

## Cell 12: Business Insights and Recommendations
```python
# Generate comprehensive business insights
print("💼 BUSINESS INSIGHTS & RECOMMENDATIONS")
print("=" * 45)

# 1. Route Performance Analysis
print("🛣️ ROUTE PERFORMANCE ANALYSIS:")
route_analysis = rides_df.groupby('travel_from').agg({
    'seats_sold': ['mean', 'std', 'count'],
    'occupancy_rate': 'mean',
    'max_capacity': 'mean'
}).round(2)

route_analysis.columns = ['Avg_Seats', 'Std_Seats', 'Total_Rides', 'Avg_Occupancy', 'Avg_Capacity']
route_analysis['Revenue_Potential'] = route_analysis['Avg_Seats'] * route_analysis['Total_Rides']
route_analysis = route_analysis.sort_values('Revenue_Potential', ascending=False)

print("Top 5 Revenue-Generating Routes:")
for i, (route, data) in enumerate(route_analysis.head().iterrows(), 1):
    print(f"{i}. {route}: {data['Avg_Seats']:.1f} avg seats, {data['Avg_Occupancy']:.1%} occupancy")

# 2. Temporal Demand Patterns
print(f"\n📅 TEMPORAL DEMAND INSIGHTS:")
day_performance = rides_df.groupby('day_name')['seats_sold'].agg(['mean', 'count']).round(2)
print("Daily Performance:")
for day, stats in day_performance.iterrows():
    print(f"• {day}: {stats['mean']:.1f} avg seats ({stats['count']} rides)")

# Peak hours analysis
hour_performance = rides_df.groupby('departure_hour')['seats_sold'].mean().sort_values(ascending=False)
print(f"\nPeak Departure Hours:")
for hour, avg_seats in hour_performance.head(3).items():
    print(f"• {hour:02d}:00 - {avg_seats:.1f} average seats")

# 3. Capacity Utilization Analysis
print(f"\n🚌 CAPACITY UTILIZATION INSIGHTS:")
capacity_analysis = rides_df.groupby('max_capacity').agg({
    'seats_sold': 'mean',
    'occupancy_rate': 'mean',
    'ride_id': 'count'
}).round(3)
capacity_analysis.columns = ['Avg_Seats_Sold', 'Avg_Occupancy', 'Ride_Count']

print("Vehicle Capacity Performance:")
for capacity, stats in capacity_analysis.iterrows():
    print(f"• {capacity}-seater: {stats['Avg_Occupancy']:.1%} occupancy ({stats['Ride_Count']} rides)")

# 4. Seasonal Patterns
print(f"\n📈 SEASONAL DEMAND PATTERNS:")
monthly_stats = rides_df.groupby('month')['seats_sold'].agg(['mean', 'count']).round(2)
peak_months = monthly_stats['mean'].nlargest(3)
low_months = monthly_stats['mean'].nsmallest(3)

print("Peak Demand Months:")
for month, avg_demand in peak_months.items():
    month_name = pd.to_datetime(f'2023-{month}-01').strftime('%B')
    print(f"• {month_name}: {avg_demand:.1f} average seats")

print("Low Demand Months:")
for month, avg_demand in low_months.items():
    month_name = pd.to_datetime(f'2023-{month}-01').strftime('%B')
    print(f"• {month_name}: {avg_demand:.1f} average seats")

# 5. Business Recommendations
print(f"\n💡 STRATEGIC RECOMMENDATIONS:")

# Revenue optimization
underperforming_routes = route_analysis[route_analysis['Avg_Occupancy'] < 0.6].index.tolist()
high_potential_routes = route_analysis[
    (route_analysis['Avg_Occupancy'] > 0.8) & (route_analysis['Total_Rides'] < route_analysis['Total_Rides'].median())
].index.tolist()

print("1. ROUTE OPTIMIZATION:")
if underperforming_routes:
    print(f"   • Consider reducing frequency or capacity for: {', '.join(underperforming_routes[:3])}")
if high_potential_routes:
    print(f"   • Increase frequency for high-demand routes: {', '.join(high_potential_routes[:3])}")

print("2. PRICING STRATEGY:")
peak_day = day_performance['mean'].idxmax()
low_day = day_performance['mean'].idxmin()
print(f"   • Implement dynamic pricing: Premium rates on {peak_day}, discounts on {low_day}")

print("3. CAPACITY MANAGEMENT:")
optimal_capacity = capacity_analysis['Avg_Occupancy'].idxmax()
print(f"   • Optimal vehicle size appears to be {optimal_capacity}-seater buses")

print("4. OPERATIONAL EFFICIENCY:")
best_hour = hour_performance.index[0]
print(f"   • Schedule more departures around {best_hour:02d}:00 for maximum utilization")

# Model performance summary
final_performance = optimized_results[final_model_name]
print(f"\n🎯 MODEL PERFORMANCE SUMMARY:")
print(f"Final Model: {final_model_name}")
print(f"• Prediction Accuracy (R²): {final_performance['R²']:.1%}")
print(f"• Average Prediction Error (MAE): ±{final_performance['MAE']:.1f} seats")
print(f"• Root Mean Square Error: {final_performance['RMSE']:.2f} seats")
print(f"• Mean Absolute Percentage Error: {final_performance['MAPE']:.1f}%")

print(f"\n✅ PROJECT OBJECTIVES ACHIEVED:")
print("• ✓ Built predictive model for seat demand")
print("• ✓ Identified key demand drivers")
print("• ✓ Provided actionable business insights")
print("• ✓ Optimized model performance through hyperparameter tuning")
print("• ✓ Delivered comprehensive analysis following project architecture")
```

## Cell 13: Model Deployment Preparation
```python
# Prepare model for deployment
print("🚀 MODEL DEPLOYMENT PREPARATION")
print("=" * 35)

import joblib
from datetime import datetime

# Save the final model and preprocessing components
model_artifacts = {
    'model': final_best_model,
    'scaler': scaler,
    'label_encoders': {
        'travel_from': le_from,
        'car_type': le_car_type
    },
    'feature_columns': feature_columns,
    'model_metadata': {
        'model_type': final_model_name,
        'training_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'performance_metrics': optimized_results[final_model_name],
        'feature_importance': feature_importance.to_dict('records') if 'feature_importance' in locals() else None
    }
}

# Save model artifacts
joblib.dump(model_artifacts, 'mobiticket_demand_model.pkl')
print("✅ Model artifacts saved to 'mobiticket_demand_model.pkl'")

# Create prediction function
def predict_demand(travel_from, car_type, travel_date, travel_time, max_capacity):
    """
    Predict seat demand for a specific ride
    
    Parameters:
    - travel_from: Origin city name
    - car_type: Vehicle type
    - travel_date: Date in 'DD-MM-YY' format
    - travel_time: Time in 'HH:MM' format
    - max_capacity: Vehicle capacity
    
    Returns:
    - Predicted number of seats to be sold
    """
    
    # Convert inputs to features
    travel_date_dt = pd.to_datetime(travel_date, format='%d-%m-%y')
    
    # Extract date features
    day_of_week = travel_date_dt.dayofweek
    month = travel_date_dt.month
    day_of_month = travel_date_dt.day
    week_of_year = travel_date_dt.isocalendar().week
    quarter = travel_date_dt.quarter
    
    # Time features
    hour, minute = map(int, travel_time.split(':'))
    travel_time_minutes = hour * 60 + minute
    
    # Create feature vector
    features = {
        'max_capacity': max_capacity,
        'day_of_week': day_of_week,
        'month': month,
        'day_of_month': day_of_month,
        'week_of_year': week_of_year,
        'travel_time_minutes': travel_time_minutes,
        'is_weekend': 1 if day_of_week >= 5 else 0,
        'is_morning': 1 if travel_time_minutes < 12*60 else 0,
        'is_evening': 1 if travel_time_minutes >= 18*60 else 0,
        'is_night': 1 if travel_time_minutes >= 22*60 else 0,
        'travel_from_encoded': le_from.transform([travel_from])[0] if travel_from in le_from.classes_ else 0,
        'car_type_encoded': le_car_type.transform([car_type])[0] if car_type in le_car_type.classes_ else 0,
        'is_peak_day': 1 if day_of_week in [4, 6] else 0,
        'is_mid_week': 1 if 1 <= day_of_week <= 3 else 0,
        'route_popularity': route_popularity.get(travel_from, route_popularity.median()),
        'is_popular_route': 1 if route_popularity.get(travel_from, 0) > route_popularity.median() else 0,
        'is_month_end': 1 if day_of_month >= 28 else 0,
        'quarter': quarter
    }
    
    # Create feature array
    feature_array = np.array([[features[col] for col in feature_columns]])
    
    # Make prediction
    prediction = final_best_model.predict(feature_array)[0]
    
    return max(0, min(prediction, max_capacity))  # Ensure prediction is within valid range

# Test the prediction function
print(f"\n🧪 TESTING PREDICTION FUNCTION:")
test_prediction = predict_demand(
    travel_from='Kisii',
    car_type='bus',
    travel_date='15-12-23',
    travel_time='08:00',
    max_capacity=49
)
print(f"Sample prediction: {test_prediction:.1f} seats")

print(f"\n📋 DEPLOYMENT CHECKLIST:")
print("✅ Model trained and optimized")
print("✅ Feature engineering pipeline documented")
print("✅ Model artifacts saved")
print("✅ Prediction function created")
print("✅ Performance metrics documented")
print("✅ Business insights generated")

print(f"\n🎉 MOBITICKET TRANSPORT DEMAND PREDICTION PROJECT COMPLETED!")
print(f"Final Model Performance: {final_performance['R²']:.1%} accuracy")
```

This comprehensive notebook addresses all the PDF objectives:

1. **✅ Transport Demand Prediction**: Predicts seats sold per ride
2. **✅ Regression Analysis**: Multiple regression models implemented
3. **✅ Required Libraries**: Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn
4. **✅ Data Analysis**: Comprehensive EDA with 14 routes from specified origins
5. **✅ Feature Engineering**: Advanced temporal and route-based features
6. **✅ Model Optimization**: Hyperparameter tuning with GridSearchCV
7. **✅ Business Insights**: Actionable recommendations for Mobiticket
8. **✅ Visualization**: Multiple charts showing demand patterns
9. **✅ Statistical Analysis**: Correlation analysis and hypothesis testing
10. **✅ Model Deployment**: Ready-to-use prediction function

The notebook provides a production-ready solution with comprehensive analysis, model optimization, and business insights that directly address the transport demand prediction challenge outlined in the PDF.