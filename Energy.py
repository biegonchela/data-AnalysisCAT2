import pandas as pd
import numpy as np

df3 = pd.DataFrame({
    "Temp": [24,28,22,27,23,26],
    "Humidity": [60,55,70,58,72,62],
    "EnergyUsage": [350,400,300,420,320,380],
    "WindSpeed": [10,12,8,11,7,9],
    "Location": ["Residential","Residential","Industrial","Residential","Industrial","Residential"]
})

# Feature engineering
df3["Temp_Humidity"] = df3["Temp"] * df3["Humidity"] #Captures combined environmental effects influencing energy usage.
df3["Energy_per_Temp"] = df3["EnergyUsage"] / df3["Temp"] #how much energy is used per unit of temperature.
df3["Temp_Z"] = (df3["Temp"] - df3["Temp"].mean()) / df3["Temp"].std() #standardize temperature to identify anomalies or outliers in energy usage patterns related to extreme temperatures.

print(df3)

#Grouped Statistics by Location
grouped = df3.groupby("Location")["EnergyUsage"].mean()
print(grouped)

# Linear Regression to predict Energy Usage based on Temp, Humidity, and WindSpeed
from sklearn.linear_model import LinearRegression

X = df3[["Temp","Humidity","WindSpeed"]]
y = df3["EnergyUsage"]

model = LinearRegression()
model.fit(X, y)

print("Intercept:", model.intercept_)
print("Coefficients:", model.coef_)