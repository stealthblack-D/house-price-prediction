import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# -----------------------------
# 1. Dataset (House Size vs Price)
# -----------------------------
# Size in square feet
X = np.array([500, 800, 1000, 1200, 1500, 1800, 2000]).reshape(-1, 1)

# Price in thousands
y = np.array([50, 80, 100, 120, 150, 180, 200])

# -----------------------------
# 2. Create and Train Model
# -----------------------------
model = LinearRegression()
model.fit(X, y)

# -----------------------------
# 3. Make Predictions
# -----------------------------
y_pred = model.predict(X)

# Predict for new house
new_size = 1600
predicted_price = model.predict([[new_size]])

# -----------------------------
# 4. Evaluation
# -----------------------------
mse = mean_squared_error(y, y_pred)
r2 = r2_score(y, y_pred)

# -----------------------------
# 5. Print Results
# -----------------------------
print("===== House Price Prediction Model =====")
print(f"Predicted price for {new_size} sq.ft: {predicted_price[0]:.2f} thousand")
print(f"Mean Squared Error: {mse:.4f}")
print(f"R² Score: {r2:.4f}")

# -----------------------------
# 6. Plot and Save
# -----------------------------
plt.scatter(X, y)
plt.plot(X, y_pred)
plt.xlabel("House Size (sq.ft)")
plt.ylabel("Price (thousands)")
plt.title("Linear Regression - House Price Prediction")

plt.savefig("house_price_regression_plot.png")
print("Plot saved as house_price_regression_plot.png")
os.system("xdg-open house_price_regression_plot.png")
