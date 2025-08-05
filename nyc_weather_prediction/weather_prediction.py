
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Generate mock weather data
dates = pd.date_range(start='1/1/2020', end='1/1/2025', freq='D')
np.random.seed(0)
temperature = np.random.normal(loc=60, scale=15, size=len(dates))  # Mock temperature data
rainfall = np.random.choice([0, 0.1, 0.2, 0.3], size=len(dates))  # Mock rainfall data

data = pd.DataFrame({'Date': dates, 'Temperature': temperature, 'Rainfall': rainfall})

# Prepare features and target
X = data[['Temperature', 'Rainfall']]
y = (data['Temperature'] * 1.2 + data['Rainfall'] * 10 + np.random.normal(scale=5, size=len(data))).ravel()

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

def build_model(X_train, y_train, **kwargs):
    model = LinearRegression(**kwargs)
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, X_test, y_test, **kwargs):
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    print("Mean Squared Error:", mse)
    print("R-Squared:", r2)
    # Optionally plot if requested in kwargs
    if kwargs.get('plot', True):
        sns.scatterplot(x=y_test, y=y_pred)
        plt.xlabel("Actual")
        plt.ylabel("Predicted")
        plt.title("Actual vs Predicted Temperature")
        plt.show()
    return mse, r2, y_pred

# Build and evaluate model using kwargs
model = build_model(X_train, y_train)
mse, r2, y_pred = evaluate_model(model, X_test, y_test, plot=True)
