from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.metrics import r2_score, accuracy_score, confusion_matrix, classification_report, make_scorer, f1_score

def train_random_forest_classifier(X_train,y_train):
    rf = RandomForestClassifier(random_state=42, n_jobs=-1)
    
    param_grid = {
        "n_estimators": [100,200,300],
        "max_depth":[None,4,5,6],
        "min_samples_split":[2,3,5],
        "min_samples_leaf":[1,2,5],
        "criterion":['gini']
    }
    
    scorer = make_scorer(f1_score)
    
    random_search = RandomizedSearchCV(
        estimator=rf,
        param_distributions=param_grid,
        n_iter=20,
        scoring=scorer,
        cv=3,
        n_jobs=-1,
        random_state=42,
        verbose=2
    )
    
    random_search.fit(X_train, y_train)
    return random_search

def evaluate_model(model, X_test, y_test, model_name):
    y_pred = model.predict(X_test)
    print(f"\n {model_name} Performance:")
    print(f"Accuracy: {accuracy_score(y_test,y_pred)}")
    print(f"Classification Report:\n{classification_report(y_test,y_pred)}")