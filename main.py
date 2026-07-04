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

from sklearn.preprocessing import LabelEncoder
le=LabelEncoder()
data["Gender"]=le.fit_transform(data["Gender"])
data["Degree"]=le.fit_transform(data["Degree"])
data["Branch"]=le.fit_transform(data["Branch"])
data["Placement_Status"]=le.fit_transform(data["Placement_Status"])


print(data.head())

X=data.drop("Placement_Status",axis=1)
Y=data["Placement_Status"]
print(X.head())
print(Y.head())

from sklearn.model_selection import train_test_split
X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=42)
print(X_train.shape)
print(X_test.shape)

from sklearn.linear_model import LogisticRegression
model=LogisticRegression(max_iter=1000)
model.fit(X_train,Y_train)
print("Model Trained Successfully")
from sklearn.metrics import accuracy_score
Y_pred=model.predict(X_test)
print("Prediction:",Y_pred[:10])
print("Actual:",Y_test[:10].values)
accuracy=accuracy_score(Y_test,Y_pred)

print("Accuracy:",accuracy)
from sklearn.linear_model import LogisticRegression
model=LogisticRegression(max_iter=5000)
