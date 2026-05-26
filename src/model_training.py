import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score

# ---------------- LOAD DATASET ----------------

df = pd.read_csv('data/heart.csv')

# ---------------- FEATURES & TARGET ----------------

X = df.drop('target', axis=1)
y = df['target']

# ---------------- TRAIN TEST SPLIT ----------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ---------------- FEATURE SCALING ----------------

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------- HYPERPARAMETER TUNING ----------------

params = {
    'criterion': ['gini', 'entropy'],
    'max_depth': [3,5,7,10],
    'min_samples_split': [2,5,10]
}

grid_search = GridSearchCV(
    DecisionTreeClassifier(),
    param_grid=params,
    cv=5,
    scoring='accuracy',
    n_jobs=-1
)

grid_search.fit(X_train_scaled, y_train)

# ---------------- BEST MODEL ----------------

model = grid_search.best_estimator_

print("Best Parameters:")
print(grid_search.best_params_)

# ---------------- PREDICTION ----------------

y_pred = model.predict(X_test_scaled)

accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)

# ---------------- SAVE MODEL ----------------

pickle.dump(model, open('models/decision_tree_model.pkl', 'wb'))
pickle.dump(scaler, open('models/scaler.pkl', 'wb'))

print("Model Saved Successfully")