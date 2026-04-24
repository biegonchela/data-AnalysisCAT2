import pandas as pd
import numpy as np

# Dataset
df = pd.DataFrame({
    "Pulse": [72,85,60,78,65,90],
    "Systolic": [120,135,110,125,115,140],
    "Diastolic": [80,85,70,78,75,90],
    "Cholesterol": [190,220,180,200,210,230]
})

# Statistics
mean_pulse = df["Pulse"].mean()
median_pulse = df["Pulse"].median()
variance_pulse = df["Pulse"].var()
std_pulse = df["Pulse"].std()

print("Mean:", mean_pulse)
print("Median:", median_pulse)
print("Variance:", variance_pulse)
print("Std Dev:", std_pulse)

# covariance
cov_matrix = df[["Pulse", "Systolic","Diastolic"]].cov()
print(f"Covariance Matrix:{cov_matrix}")

#Eigen decomposition
eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)
print("Eigenvalues:", eigenvalues)
print("Eigenvectors:", eigenvectors)

#Cholestral variability and interquartile range
cholesterol_variability = df["Cholesterol"].var()
cholesterol_iqr = df["Cholesterol"].quantile(0.75) - df["Cholesterol"].quantile(0.25)
print("Cholesterol Variability:", cholesterol_variability)
print("Cholesterol IQR:", cholesterol_iqr)

#pulse anomaly detection using z-score
df["Pulse_Z"] = (df["Pulse"] - df["Pulse"].mean()) / df["Pulse"].std()

# Detect anomalies
anomalies = df[np.abs(df["Pulse_Z"]) > 2]

print(df[["Pulse","Pulse_Z"]])
print("Anomalies:\n", anomalies)