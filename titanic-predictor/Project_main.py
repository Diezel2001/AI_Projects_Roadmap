# %%
import pandas as pd
import numpy as np
from scipy.stats import chi2_contingency
from sklearn.preprocessing import LabelEncoder


# %%
# Paths to your CSV files
train_path = "data/train.csv"
test_path = "data/test.csv"

# Load the datasets
train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

# Peek at the data
print("Train shape:", train_df.shape)
print("Test shape:", test_df.shape)
print(train_df.head())


#%%
def replace_titles(title, sex):
    if title in ['Don', 'Major', 'Capt', 'Jonkheer', 'Rev', 'Col', 'Sir']:
        return 'Mr'
    elif title in ['Countess', 'Mme', 'Lady']:
        return 'Mrs'
    elif title in ['Mlle', 'Ms']:
        return 'Miss'
    elif title == 'Dr':
        return 'Mr' if sex == 0 else 'Mrs'  # since male=0, female=1
    else:
        return title
        
# === Helper: Cramér's V ===
# correlation between two categorical data
def cramers_v(x, y):
    table = pd.crosstab(x, y)
    chi2, p, dof, expected = chi2_contingency(table)
    n = table.sum().sum()
    return np.sqrt(chi2 / (n * (min(table.shape) - 1)))

# prepare data
def preprocess(df):
    df = df.copy()
    # Fill missing Age with median
    df["Age"] = df["Age"].fillna(df["Age"].median())
    # Fill missing Fare with median (test set might need this)
    df["Fare"] = df["Fare"].fillna(df["Fare"].median())
    # Fill missing Embarked with most common value
    df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
    # Extract Titles from Names
    df["Name"] = df["Name"].str.extract(r' ([A-Za-z]+)\.', expand=False)
    df["Name"] = df.apply(lambda row: replace_titles(row["Name"], row["Sex"]), axis=1)

    # Encode the cleaned titles
    df["Name"] = LabelEncoder().fit_transform(df["Name"])
    # Convert Sex to 0/1
    df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
    # Encode Embarked (C=0, Q=1, S=2)
    df["Embarked"] = LabelEncoder().fit_transform(df["Embarked"])

    df["Cabin"] = df["Cabin"].fillna("Z")
    df["Cabin"] = df["Cabin"].str[0]
    df["Cabin"], _ = pd.factorize(df["Cabin"])

    df["FamilySize"] = df["Parch"] + df["SibSp"]

    # Drop columns not needed
    df = df.drop(["PassengerId", "Parch", "SibSp", "Ticket"], axis=1, errors="ignore")
    
    return df



# %%
print(preprocess(train_df)["Name"].unique())
# %%
train_df_preprocessed = preprocess(train_df)

# Numeric to Numeric Correlation
print("Age-Survived:    {:.3f}".format(train_df_preprocessed["Survived"].corr(train_df_preprocessed["Age"])))
print("Fare-Survived:   {:.3f}".format(train_df_preprocessed["Survived"].corr(train_df_preprocessed["Fare"])))
print("Sex-Survived:    {:.3f}".format(train_df_preprocessed["Survived"].corr(train_df_preprocessed["Sex"])))

# Categorical to Categorical Correlation
print("Title-Survived:  {:.3f}".format(cramers_v(train_df_preprocessed["Survived"], train_df_preprocessed["Name"])))
print("Pclass-Survived: {:.3f}".format(cramers_v(train_df_preprocessed["Survived"], train_df_preprocessed["Pclass"])))
# print("SibSp-Survived:  {:.3f}".format(cramers_v(train_df_preprocessed["Survived"], train_df_preprocessed["SibSp"])))
# print("Parch-Survived:  {:.3f}".format(cramers_v(train_df_preprocessed["Survived"], train_df_preprocessed["Parch"])))
# print("FamilySize-Survived:  {:.3f}".format(cramers_v(train_df_preprocessed["Survived"], train_df_preprocessed["FamilySize"])))
print("Cabin-Survived:  {:.3f}".format(cramers_v(train_df_preprocessed["Survived"], train_df_preprocessed["Cabin"])))
print("Embarked-Survived: {:.3f}".format(cramers_v(train_df_preprocessed["Survived"], train_df_preprocessed["Embarked"])))

# %%
X = train_df_preprocessed.drop("Survived", axis=1)
y = train_df_preprocessed["Survived"]

from sklearn.model_selection import train_test_split

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# %%
from sklearn.linear_model import LogisticRegression
LRmodel = LogisticRegression(max_iter=1000)
LRmodel.fit(X_train, y_train)

from sklearn.ensemble import RandomForestClassifier
RFCmodel = RandomForestClassifier(n_estimators=200, random_state=42)
RFCmodel.fit(X_train, y_train)

from sklearn.ensemble import GradientBoostingClassifier
GBCmodel = GradientBoostingClassifier(n_estimators=200, random_state=42)
GBCmodel.fit(X_train, y_train)

from sklearn.svm import SVC
SVCmodel = SVC(kernel="rbf", probability=True, random_state=42)
SVCmodel.fit(X_train, y_train)

from sklearn.neighbors import KNeighborsClassifier
KNNmodel = KNeighborsClassifier(n_neighbors=5)
KNNmodel.fit(X_train, y_train)

from sklearn.metrics import accuracy_score, precision_score

print("LR Validation Accuracy:  ", accuracy_score(y_val, LRmodel.predict(X_val)))
print("LR Validation Precision: ", precision_score(y_val, LRmodel.predict(X_val)))

print("RFC Validation Accuracy: ", accuracy_score(y_val, RFCmodel.predict(X_val)))
print("RFC Validation Precision:", precision_score(y_val, RFCmodel.predict(X_val)))

print("GBC Validation Accuracy: ", accuracy_score(y_val, GBCmodel.predict(X_val)))
print("GBC Validation Precision:", precision_score(y_val, GBCmodel.predict(X_val)))

print("SVC Validation Accuracy: ", accuracy_score(y_val, SVCmodel.predict(X_val)))
print("SVC Validation Precision:", precision_score(y_val, SVCmodel.predict(X_val)))

print("KNN Validation Accuracy: ", accuracy_score(y_val, KNNmodel.predict(X_val)))
print("KNN Validation Precision:", precision_score(y_val, KNNmodel.predict(X_val)))


# %%
test_df_preprocessed = preprocess(test_df)  # same preprocessing as train
# Predictions for each model
LR_preds = LRmodel.predict(test_df_preprocessed)
RFC_preds = RFCmodel.predict(test_df_preprocessed)
GBC_preds = GBCmodel.predict(test_df_preprocessed)
SVC_preds = SVCmodel.predict(test_df_preprocessed)
KNN_preds = KNNmodel.predict(test_df_preprocessed)
# %%
# Example: Create submission files for each model
pd.DataFrame({
    "PassengerId": test_df["PassengerId"],
    "Survived": LR_preds
}).to_csv("submission_LR.csv", index=False)

pd.DataFrame({
    "PassengerId": test_df["PassengerId"],
    "Survived": RFC_preds
}).to_csv("submission_RFC.csv", index=False)

pd.DataFrame({
    "PassengerId": test_df["PassengerId"],
    "Survived": GBC_preds
}).to_csv("submission_GBC.csv", index=False)

pd.DataFrame({
    "PassengerId": test_df["PassengerId"],
    "Survived": SVC_preds
}).to_csv("submission_SVC.csv", index=False)

pd.DataFrame({
    "PassengerId": test_df["PassengerId"],
    "Survived": KNN_preds
}).to_csv("submission_KNN.csv", index=False)

