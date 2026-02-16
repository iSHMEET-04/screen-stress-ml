import pandas as pd
import os
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

base_dir= os.path.dirname(os.path.abspath(__file__))
data= os.path.join(base_dir, '..','data', 'screen_stress.csv')
df= pd.read_csv(data)
print(df.head())
df=df.drop('User_ID',axis=1)
categorical_cols= ['Gender', 'Occupation', 'Device_Type']
df["High_Stress"] = df["Stress_Level"].apply(lambda x: 1 if x >= 7 else 0)

X = df.drop(["Stress_Level", "High_Stress"], axis=1)
y = df["High_Stress"]

for col in categorical_cols:
    le= LabelEncoder()
    df[col]= le.fit_transform(df[col])
print(df)
X= df.drop('High_Stress',axis=1)
y= df['High_Stress']

X_train, X_test, y_train, y_test= train_test_split(X,y,  test_size=0.2, random_state= 42)

model= RandomForestRegressor()
model.fit(X_train, y_train)
preds= model.predict(X_test)
print(mean_absolute_error(y_test, preds))