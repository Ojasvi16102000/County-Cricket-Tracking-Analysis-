import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, roc_auc_score

# 1. GENERATE SYNTHETIC HIGH-FREQUENCY COUNTY TRACKING DATA
np.random.seed(42)
n_deliveries = 5000

# Top UK County Grounds mapping
grounds = ['Taunton', 'Lords', 'The Oval', 'Headingley', 'Trent Bridge']
ground_data = np.random.choice(grounds, n_deliveries)

# Simulating tracking metrics (Release speed, pitch maps, deviation)
release_speed = np.random.normal(loc=132, scale=7, size=n_deliveries)  # km/h
pitch_length = np.random.normal(loc=4.5, scale=0.8, size=n_deliveries) # meters from stumps
pitch_width = np.random.normal(loc=0.2, scale=0.3, size=n_deliveries)  # meters from center line
bounce_height = np.random.normal(loc=0.8, scale=0.2, size=n_deliveries) # meters at batsman
lateral_deviation = np.random.normal(loc=1.2, scale=0.6, size=n_deliveries) # degrees off pitch/air

# Binary target variable: Did the ball force a "False Shot" or "Control Error"?
# False shot is highly correlated with late lateral deviation and uncomfortable bounce heights
prob_false_shot = 1 / (1 + np.exp(-(0.05 * release_speed - 1.2 * pitch_length + 1.5 * lateral_deviation - 2.0)))
false_shot = np.random.binomial(1, prob_false_shot)

# 2. CONSTRUCT DATA FRAME
df = pd.DataFrame({
    'ground': ground_data,
    'release_speed_kmh': release_speed,
    'pitch_length_m': pitch_length,
    'pitch_width_m': pitch_width,
    'bounce_height_m': bounce_height,
    'lateral_deviation_deg': lateral_deviation,
    'false_shot_induced': false_shot
})

# 3. METRIC INNOVATION: Expected Pitch Deviation (EPD) Index
# Normalizing spatial deviation against ground-specific baselines
df['ground_mean_dev'] = df.groupby('ground')['lateral_deviation_deg'].transform('mean')
df['Expected_Pitch_Deviation_Index'] = df['lateral_deviation_deg'] / df['ground_mean_dev']

# 4. PREDICTIVE MODELING VIA XGBOOST
# One-hot encode categorical county grounds
df_encoded = pd.get_dummies(df, columns=['ground'], drop_first=True)

X = df_encoded.drop(columns=['false_shot_induced', 'lateral_deviation_deg'])
y = df_encoded['false_shot_induced']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_test_split=0.2, random_state=42)

# Instantiate and fit the predictive model
model = xgb.XGBClassifier(
    n_estimators=100,
    max_depth=5,
    learning_rate=0.05,
    eval_metric='logloss',
    random_state=42
)
model.fit(X_train, y_train)

# 5. MODEL ASSURANCE & VALIDATION EVALUATION
preds = model.predict_proba(X_test)[:, 1]
auc_score = roc_auc_score(y_test, preds)

print("--- CRICVIZ MODEL VALIDATION ENGINE ---")
print(f"Dataset Shape: {df.shape[0]} tracked county deliveries.")
print(f"Model Performance Evaluation (AUC-ROC): {auc_score:.4f}")
print("\nSample Output with Derived Innovation Metrics (EPD Index):")
print(df[['ground', 'release_speed_kmh', 'Expected_Pitch_Deviation_Index']].head())
