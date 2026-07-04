import pandas as pd
data = pd.read_csv("C:\\Users\\HP\\Downloads\\niveditaa\\test.csv")
print(data.head())
print(data.info())
print(data.describe())
print(data.isnull().sum())
print(data.columns)

X= data.drop("Placement_Status",axis=1)
Y=data["Placement_Status"]
print(X.head())
print(Y.head())
print(data.columns.tolist())