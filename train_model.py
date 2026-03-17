import pandas as pd

# Dataload
df= pd.read_csv("GermanCredit.csv", na_values="?")

# Separating
x=df.drop("credit_risk",axis=1)
y=df["credit_risk"]

# Encoding
x_encoded=pd.get_dummies(x, drop_first=True)
x_encoded.columns = x_encoded.columns.str.replace(r"[\[\]<]", "", regex=True)

# train_test_split
from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split(
    x_encoded,y,test_size=0.2,random_state=42)

# Scale
from sklearn.preprocessing import StandardScaler
scaler=StandardScaler()
x_train_scale=scaler.fit_transform(x_train)
x_test_scale=scaler.transform(x_test)

# Model 1
from sklearn.linear_model import LogisticRegression
model=LogisticRegression()
model.fit(x_train_scale,y_train)
y_pred=model.predict(x_test_scale)

# Model 2
from sklearn.ensemble import RandomForestClassifier
rf_model=RandomForestClassifier(
    n_estimators=200,
    random_state=42
)
rf_model.fit(x_train,y_train)
y_pred_rf=rf_model.predict(x_test)


# Model 3
from xgboost import XGBClassifier
xgb_model=XGBClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=4,
    random_state=42,
    eval_metric="logloss"
)
xgb_model.fit(x_train,y_train)
y_pred_xgb=xgb_model.predict(x_test)


# Model save
import joblib
joblib.dump(rf_model,"credit_risk.pkl")
joblib.dump(x_encoded.columns,"feature_columns.pkl")