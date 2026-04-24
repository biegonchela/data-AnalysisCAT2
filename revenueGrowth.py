import pandas as pd
import numpy as np

df2 = pd.DataFrame({
    "UnitsSold": [200,230,210,250,220,260],
    "Revenue": [4000,4600,4200,5000,4400,5200],
    "Customers": [120,140,130,150,135,160]
})

#Revenue Growth Rate
growth_rates = df2["Revenue"].pct_change() * 100
print(growth_rates)


# dispersion measures for Customers
print("Customers Variance:", df2["Customers"].var())
print("Customers Std Dev:", df2["Customers"].std())
print("Customers Range:", df2["Customers"].max() - df2["Customers"].min())


# dispersion measures for Revenue
print("Revenue Variance:", df2["Revenue"].var())
print("Revenue Std Dev:", df2["Revenue"].std())
print("Revenue Range:", df2["Revenue"].max() - df2["Revenue"].min())

#Pearson's correlation between UnitsSold and Revenue
correlation = df2["UnitsSold"].corr(df2["Revenue"])
print("Correlation:", correlation)