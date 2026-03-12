import pandas as pd
data = pd.read_csv(r"E:\DATA_FOR_ML\framingham.csv")
print(data.head())
print(data.columns)

def classify_bp(sys, dia):
    if sys >= 140 or dia >= 90:
        return "Hypertension"      # Stage 2 + Crisis
    elif sys >= 120:
        return "Pre_Hypertension"  # Elevated + Stage 1
    else:
        return "Normal"

def apply_stage(row):
    return classify_bp(row["sysBP"], row["diaBP"])

data["hypertension_stage"] = data.apply(apply_stage, axis=1)
print(data["hypertension_stage"].value_counts())
data = data.drop(["sysBP" , "diaBP","TenYearCHD"] , axis = 1)
print(data.columns)

print(data.info())
print(data.describe())


import matplotlib.pyplot as plt
data["hypertension_stage"].value_counts().plot(kind="bar")
plt.title("Hypertension Stage Distribution")
plt.xlabel("stage")
plt.ylabel("Count")
plt.show()


data["age"].hist(bins=5)
plt.title("Age distribution")
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.show()


data["education"].value_counts().plot(kind="bar")
plt.show()
data["education"].hist(bins=15)
plt.title("distribution of education")
plt.show()
print(data["education"].mode())
data["education"].fillna(data["education"].mode()[0], inplace=True)
print(data["education"].isnull().sum())


data["currentSmoker"].value_counts().plot(kind = "pie")
plt.title("distribution of smoker")
plt.show()


data["cigsPerDay"].hist(bins= 20)
plt.show()
data["cigsPerDay"].fillna(data["cigsPerDay"].median(), inplace= True)
print(data["cigsPerDay"].isnull().sum())


data["diabetes"].value_counts().plot(kind="bar")
plt.show()
print(data["diabetes"].isnull().sum())


print(data["BPMeds"].isnull().sum())
data["BPMeds"].fillna(data["BPMeds"].median(), inplace=True)
print(data['BPMeds'].isnull().sum())


data["totChol"].hist(bins = 20)
plt.show()
data["totChol"].fillna(data["totChol"].median(), inplace=True)
print(data["totChol"].isnull().sum())


data["BMI"].hist(bins=45)
plt.show()
data["BMI"].fillna(data["BMI"].median(), inplace = True)
print(data["BMI"].isnull().sum())


data["heartRate"].hist(bins = 20)
plt.show()
data["heartRate"].fillna(data["heartRate"].median(), inplace=True)
print(data["heartRate"].isnull().sum())


data["glucose"].hist(bins = 15)
plt.show()
data["glucose"].fillna(data["glucose"].median(), inplace=True)
print(data["glucose"].isnull().sum())


data["age"].hist(bins=20)
plt.show()


print(data[["prevalentStroke","prevalentHyp"]].isnull().sum())


print(data.dtypes)

from sklearn.preprocessing import LabelEncoder
label = LabelEncoder()
data["hypertension_stage"] = label.fit_transform(data["hypertension_stage"])

X = data.drop("hypertension_stage" , axis=1)
y = data["hypertension_stage"]

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# from imblearn.over_sampling import SMOTE
# sm = SMOTE(random_state=42)
# X_train_res, y_train_res = sm.fit_resample(X_train, y_train)
# print(pd.Series(y_train_res).value_counts())


from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train_res_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


from sklearn.linear_model import LogisticRegression
model = LogisticRegression(class_weight="balanced",max_iter=1000 )
model.fit(X_train_res_scaled,y_train)
y_pred = model.predict(X_test_scaled)


from sklearn.metrics import accuracy_score, confusion_matrix,classification_report
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:", confusion_matrix(y_test, y_pred))
print("Classification Report:", classification_report(y_test, y_pred))

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score , classification_report , confusion_matrix


model1 = RandomForestClassifier(n_estimators= 250,class_weight="balanced",
                                criterion= "gini", bootstrap=True , n_jobs=-1) # -1 -> ALL AVAILABLE CPU CORE     # BOOTSTRAP -> WITH REPLACEMENT

model1.fit(X_train , y_train)

y_pred1 = model1.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred1))
print("Confusion Matrix:", confusion_matrix(y_test, y_pred1))
print("Classification Report:", classification_report(y_test, y_pred1))


from sklearn.ensemble import GradientBoostingClassifier
model2 = GradientBoostingClassifier(n_estimators=200,
                                    random_state=42,
                                    learning_rate=0.1,
                                    max_depth = 3)

model2.fit(X_train_res_scaled,y_train)
y_pred_gb = model2.predict(X_test_scaled)

from sklearn.metrics import classification_report, accuracy_score

print("Accuracy:", accuracy_score(y_test, y_pred_gb))
print(classification_report(y_test, y_pred_gb))

import joblib

joblib.dump(model2, "hypertension_model.pkl")
joblib.dump(scaler, "scaler.pkl")







