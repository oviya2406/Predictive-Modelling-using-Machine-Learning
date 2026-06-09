import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split

from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
df = pd.read_csv("data/train.csv")

print(df.head())

print(df.info())

print(df.shape)

print(df.columns)

# Fill missing Age values
df["Age"] = df["Age"].fillna(
    df["Age"].median()
)

# Fill missing Embarked values
df["Embarked"] = df["Embarked"].fillna(
    df["Embarked"].mode()[0]
)

# Remove Cabin column
df.drop("Cabin", axis=1, inplace=True)

print(df.isnull().sum())

df["Sex"] = df["Sex"].map(
    {
        "male":0,
        "female":1
    }
)

df = pd.get_dummies(
    df,
    columns=["Embarked"],
    drop_first=True
)

# Target column
y = df["Survived"]

# Features
X = df[
    [
        "Pclass",
        "Sex",
        "Age",
        "SibSp",
        "Parch",
        "Fare"
    ]
]

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)

from sklearn.tree import DecisionTreeClassifier

model = DecisionTreeClassifier()

model.fit(
    X_train,
    y_train
)

print("Model trained successfully!")

predictions = model.predict(X_test)

print(predictions[:10])

from sklearn.metrics import accuracy_score

accuracy = accuracy_score(
    y_test,
    predictions
)

print("Accuracy:", accuracy)

from sklearn.metrics import confusion_matrix

cm = confusion_matrix(
    y_test,
    predictions
)

print("Confusion Matrix:")
print(cm)

plt.figure(figsize=(6,5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d"
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.savefig(
    "charts/confusion_matrix.png"
)

plt.close()

importance = pd.Series(
    model.feature_importances_,
    index=X.columns
)

plt.figure(figsize=(8,5))

importance.sort_values().plot(
    kind="barh"
)

plt.title(
    "Feature Importance"
)

plt.savefig(
    "charts/feature_importance.png"
)

plt.close()

import pickle

pickle.dump(
    model,
    open(
        "models/titanic_model.pkl",
        "wb"
    )
)

print("Model saved successfully!")

df.to_csv(
    "cleaned_data/cleaned_titanic.csv",
    index=False
)

print("Cleaned dataset saved!")