# ΜΕΡΟΣ Α - Κατηγοριοποίηση
import pandas as pd
from sklearn.model_selection import cross_validate
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE

df = pd.read_csv("Sleep_health_and_lifestyle_dataset.csv")
df.dropna(subset=['Sleep Disorder'], inplace=True)

X = df.drop("Sleep Disorder", axis=1)
y = df["Sleep Disorder"]

categorical_cols = X.select_dtypes(include=['object']).columns
numeric_cols = X.select_dtypes(exclude=['object']).columns

preprocessor = ColumnTransformer([
    ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols),
    ('num', 'passthrough', numeric_cols)
])

models = {
    "Decision Tree (C4.5)": DecisionTreeClassifier(criterion="entropy", random_state=42),
    "k-NN": KNeighborsClassifier(n_neighbors=5),
    "Naive Bayes": GaussianNB(),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "AdaBoost": AdaBoostClassifier(n_estimators=100, random_state=42)
}

results = []
for name, model in models.items():
    pipeline = Pipeline([
        ('preprocessing', preprocessor),
        ('scaler', StandardScaler(with_mean=False)),
        ('smote', SMOTE(random_state=42)),
        ('classifier', model)
    ])
    scores = cross_validate(pipeline, X, y, cv=5, scoring=['accuracy', 'f1_macro'])
    results.append({
        "Algorithm": name,
        "Accuracy": scores['test_accuracy'].mean(),
        "F1_macro": scores['test_f1_macro'].mean()
    })

print(pd.DataFrame(results))
