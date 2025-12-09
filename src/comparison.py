import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.ensemble import RandomForestClassifier as SkRandomForest

from randomforestimpl.skeleton import RandomForestClassifier


def compare_random_forests():
    # ---- Load dataset ----
    iris = load_iris()
    X = iris.data
    y = iris.target

    # ---- Train/test split ----
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.3,
        random_state=150,
        stratify=y,
    )

    # ---- Our implementation ----
    my_rf = RandomForestClassifier(
        n_estimators=5,
        max_depth=3,
        bootstrap=True,
        random_state=300,
    )
    my_rf.fit(X_train, y_train)
    y_pred_my = my_rf.predict(X_test)
    acc_my = accuracy_score(y_test, y_pred_my)

    # ---- sklearn implementation ----
    sk_rf = SkRandomForest(
        n_estimators=5,
        max_depth=3,
        bootstrap=True,
        random_state=300,
    )
    sk_rf.fit(X_train, y_train)
    y_pred_sk = sk_rf.predict(X_test)
    acc_sk = accuracy_score(y_test, y_pred_sk)

    # ---- Print comparison ----
    print("===== Random Forest Comparison on Iris =====")
    print(f"My implementation accuracy:       {acc_my:.3f}")
    print(f"scikit-learn implementation acc: {acc_sk:.3f}")
    print()

    print("===== Confusion Matrix (my implementation) =====")
    print(confusion_matrix(y_test, y_pred_my))
    print()

    print("===== Confusion Matrix (scikit-learn) =====")
    print(confusion_matrix(y_test, y_pred_sk))
    print()

    print("===== Classification Report (my implementation) =====")
    print(classification_report(y_test, y_pred_my))
    print()

    print("===== Classification Report (sklearn) =====")
    print(classification_report(y_test, y_pred_sk))
    print()


if __name__ == "__main__":
    compare_random_forests()
