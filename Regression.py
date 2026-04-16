# basic imports (kept minimal)
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt


# creating some sample data
np.random.seed(7)   # just to keep results same every time

rows = 55   # slightly random number > 50

df = pd.DataFrame()

df["area_sqft"] = np.random.randint(600, 2800, rows)
df["num_bedrooms"] = np.random.randint(1, 5, rows)
df["age_years"] = np.random.randint(0, 25, rows)

# price logic (just assuming some relation, not perfect)
df["price_lakhs"] = (
    0.045 * df["area_sqft"] +
    9 * df["num_bedrooms"] -
    0.7 * df["age_years"] +
    np.random.normal(0, 6, rows)   # added noise so it’s not too clean
)

# model building
X = df[["area_sqft", "num_bedrooms", "age_years"]]
y = df["price_lakhs"]

lr = LinearRegression()
lr.fit(X, y)

print("Intercept value:", lr.intercept_)

print("\nFeature coefficients:")
for i in range(len(X.columns)):
    print(X.columns[i], "->", lr.coef_[i])

# predictions
pred = lr.predict(X)

print("\nChecking first few predictions:")
for i in range(5):
    print("Actual:", round(y.iloc[i],2), "| Pred:", round(pred[i],2))


# evaluation metrics
mae = mean_absolute_error(y, pred)
rmse = np.sqrt(mean_squared_error(y, pred))
r2 = lr.score(X, y)

print("\nMetrics:")
print("MAE =", round(mae,2))
print("RMSE =", round(rmse,2))
print("R2 =", round(r2,3))


# my understanding:
# MAE -> avg error (easy to understand)
# RMSE -> gives more weight if error is large
# R2 -> tells how much model is able to explain price variation


# residuals
res = y - pred

plt.figure()
plt.hist(res, bins=8)
plt.title("Residuals distribution")
plt.xlabel("error (actual - predicted)")
plt.ylabel("count")
plt.show()

