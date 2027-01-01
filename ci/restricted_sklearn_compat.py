"""Active DRB port of historical pkboost_sklearn/test_sklearn_compat.py. Original evidence preserved separately."""
import numpy as np
from sklearn.datasets import make_classification, make_regression
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from drb_rs.sklearn import DRBClassifier, DRBRegressor


def test_basic_classifier():
    """Test 1: Basic classifier API"""
    print("Test 1: Basic classifier API")

    X, y = make_classification(n_samples=1000, n_features=20, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    clf = DRBClassifier(n_estimators=200, learning_rate=0.1)
    print(f"[OK] Initialization: {type(clf).__name__}")

    clf.fit(X_train, y_train, verbose=False)
    print(f"[OK] Fit complete: {clf.n_trees_} trees")

    y_pred = clf.predict(X_test)
    print(f"[OK] Predict shape: {y_pred.shape}")

    y_proba = clf.predict_proba(X_test)
    assert y_proba.shape == (len(X_test), 2) and np.isfinite(y_proba).all()
    print(f"[OK] Predict_proba shape: {y_proba.shape}")

    accuracy = clf.score(X_test, y_test)
    assert 0 <= accuracy <= 1
    print(f"[OK] Score (accuracy): {accuracy:.4f}")

    print(f"[OK] Feature importances: {clf.feature_importances_.shape}")
    print(f"[OK] Classes: {clf.classes_}")

    print("\n[PASS] TEST 1 PASSED")


def test_pipeline():
    """Test 2: Pipeline integration"""
    print("Test 2: Pipeline integration")

    X, y = make_classification(n_samples=1000, n_features=20, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', DRBClassifier(n_estimators=100)),
    ])

    print("[OK] Pipeline created")

    pipeline.fit(X_train, y_train)
    print("[OK] Pipeline fitted")

    accuracy = pipeline.score(X_test, y_test)
    assert 0 <= accuracy <= 1
    print(f"[OK] Pipeline accuracy: {accuracy:.4f}")

    print("\n[PASS] TEST 2 PASSED")


def test_cross_validation():
    """Test 3: Cross-validation"""
    print("Test 3: Cross-validation")

    X, y = make_classification(n_samples=500, n_features=20, random_state=42)

    clf = DRBClassifier(n_estimators=100, learning_rate=0.1)

    for scoring in ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']:
        scores = cross_val_score(clf, X, y, cv=3, scoring=scoring)
        assert np.isfinite(scores).all()
        print(f"[OK] {scoring:12s}: {scores.mean():.4f} (+/- {scores.std():.4f})")

    print("\n[PASS] TEST 3 PASSED")


def test_grid_search():
    """Test 4: GridSearchCV"""
    print("Test 4: GridSearchCV")

    X, y = make_classification(n_samples=500, n_features=20, random_state=42)

    param_grid = {
        'n_estimators': [50, 100],
        'learning_rate': [0.05, 0.1],
        'max_depth': [4, 6],
    }

    clf = DRBClassifier()
    grid = GridSearchCV(clf, param_grid, cv=3, scoring='accuracy', verbose=0)

    print(f"[OK] Testing {len(param_grid['n_estimators']) * len(param_grid['learning_rate']) * len(param_grid['max_depth'])} combinations")

    grid.fit(X, y)
    assert np.isfinite(grid.best_score_)

    print(f"[OK] Best score: {grid.best_score_:.4f}")
    print(f"[OK] Best params: {grid.best_params_}")

    print("\n[PASS] TEST 4 PASSED")


def test_regressor():
    """Test 5: Regressor"""
    print("Test 5: Regressor")

    X, y = make_regression(n_samples=1000, n_features=20, noise=10, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    reg = DRBRegressor(objective="mse")
    reg.fit(X_train, y_train, verbose=False)

    r2 = reg.score(X_test, y_test)
    assert np.isfinite(r2)
    print(f"[OK] R2 Score: {r2:.4f}")

    scores = cross_val_score(reg, X, y, cv=3, scoring='r2')
    assert np.isfinite(scores).all()
    print(f"[OK] CV R2 Score: {scores.mean():.4f} (+/- {scores.std():.4f})")

    print("\n[PASS] TEST 5 PASSED")


if __name__ == "__main__":
    np.random.seed(42)
    test_basic_classifier()
    print("completed test_basic_classifier")
    test_pipeline()
    print("completed test_pipeline")
    test_cross_validation()
    print("completed test_cross_validation")
    test_grid_search()
    print("completed test_grid_search")
    test_regressor()
    print("completed test_regressor")
