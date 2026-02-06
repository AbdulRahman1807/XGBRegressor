import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib


df=pd.read_csv('house_prices.csv')

print(f"Number of rows: {df.shape[0]}")
print(f"Number of columns: {df.shape[1]}")

print(df.head())
print(df.dtypes)
print(df.isnull().sum())
print(df.describe())

import matplotlib.pyplot as plt

plt.figure(figsize=(10,6))
plt.hist(df['SalePrice'], bins=30, edgecolor='black')
plt.title('Distribution of SalePrice')
plt.xlabel('SalePrice')
plt.ylabel('Frequency')
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()

sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap of Features')
plt.show()
# Step 1: Split data
x=df.drop('SalePrice',axis=1)
y=df['SalePrice']   
x_train,x_test,y_train,y_test = train_test_split(x,y,train_size=0.8,random_state=42)

# Function to evaluate models
def evaluate_model(model, x_test, y_test):
    y_pred = model.predict(x_test)
    r2 = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    print(f"R2 Score: {r2:.4f}")
    print(f"Mean Squared Error (MSE): {mse:.4f}")
    print(f"Mean Absolute Error (MAE): {mae:.4f}")
    return r2, mse, mae

model = LinearRegression()
model.fit(x_train,y_train)
y_pred = model.predict(x_test)
evaluate_model(model,x_test,y_test)

model = DecisionTreeRegressor()
model.fit(x_train,y_train)
y_pred = model.predict(x_test)
evaluate_model(model,x_test,y_test)

model = XGBRegressor(n_estimators=100)
model.fit(x_train,y_train)
y_pred = model.predict(x_test)

evaluate_model(model,x_test,y_test)

print(df.corr())

model = XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=5, subsample=0.7, colsample_bytree=0.7)
model.fit(x_train,y_train)
y_pred = model.predict(x_test)

evaluate_model(model,x_test,y_test)     

joblib.dump(model, "house_price_model.pkl")
joblib.dump(x_train.columns.tolist(), "model_features.pkl")