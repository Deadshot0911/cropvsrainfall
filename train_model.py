import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib

# -------- LOAD DATA --------
# You can replace with real dataset later
data = pd.DataFrame({
    'rainfall': np.random.randint(50, 300, 200),
    'temp': np.random.randint(15, 40, 200),
    'humidity': np.random.randint(30, 90, 200),
    'irrigation': np.random.randint(10, 100, 200),
    'soil': np.random.randint(1, 3, 200),
    'crop': np.random.randint(1, 3, 200),
    'yield': np.random.randint(20, 150, 200)
})

X = data.drop('yield', axis=1)
y = data['yield']

# -------- SPLIT --------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# -------- MODELS --------
rf = RandomForestRegressor()
ridge = Ridge()
nn = MLPRegressor(max_iter=500)

# -------- SCALING --------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# -------- TRAIN --------
rf.fit(X_train, y_train)
ridge.fit(X_train_scaled, y_train)
nn.fit(X_train_scaled, y_train)

# -------- SAVE --------
joblib.dump(rf, "rf.pkl")
joblib.dump(ridge, "ridge.pkl")
joblib.dump(nn, "nn.pkl")
joblib.dump(scaler, "scaler.pkl")

print("✅ Models trained and saved!")
