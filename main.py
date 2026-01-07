import kagglehub
path = kagglehub.dataset_download("debajyotipodder/co2-emission-by-vehicles")

import os
import pandas as pd
x = os.listdir(path)
df = pd.read_csv(path +'/' + x[0])
df
x = os.listdir(path)
x

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from sklearn.metrics import accuracy_score

X = df.drop('CO2 Emissions(g/km)', axis=1)
y = df['CO2 Emissions(g/km)']
X,y

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42)

# catagorie = X_train.selecet.
X_train_encode = pd.get_dummies(X_train,drop_first=True)
X_test_encode = pd.get_dummies(X_test,drop_first=True)

X_test_encode, X_test_encode = X_train_encode.align(X_test_encode)

model = LinearRegression()
model.fit(X_train_encode, y_train)
pred = model.predict(X_test_encode)
acc = r2_score(y_test,pred)