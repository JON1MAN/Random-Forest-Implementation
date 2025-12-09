import randomforestimpl
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier as SkRandomForest

from randomforestimpl.skeleton import DecisionTreeClassifier, RandomForestClassifier


def test_decision_tree_simple_dataset():
    # simple AND problem
    X = np.array([[0, 0],
                  [0, 1],
                  [1, 0],
                  [1, 1]])
    y = np.array([0, 0, 0, 1])  # only (1,1) -> 1

    tree = DecisionTreeClassifier(max_depth=2, random_state=42)
    tree.fit(X, y)
    yPred = tree.predict(X)
    assert np.array_equal(yPred, y)


def test_random_forest_on_iris_parity_with_sklearn():
    iris = load_iris()
    X, y = iris.data, iris.target

    XTrain, XTest, YTrain, YTest = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    my_rf = RandomForestClassifier(
        n_estimators=50,
        max_depth=5,
        min_samples_split=2,
        bootstrap=True,
        random_state=42,
    )
    my_rf.fit(XTrain, YTrain)
    y_pred_my = my_rf.predict(XTest)
    acc_my = accuracy_score(YTest, y_pred_my)

    sk_rf = SkRandomForest(
        n_estimators=50,
        max_depth=5,
        min_samples_split=2,
        bootstrap=True,
        random_state=42,
    )
    sk_rf.fit(XTrain, YTrain)
    y_pred_sk = sk_rf.predict(XTest)
    acc_sk = accuracy_score(YTest, y_pred_sk)

    # Our implementation should be reasonably close to sklearn
    # (not identical, but not much worse)
    assert acc_my >= 0.9
    assert acc_my >= acc_sk - 0.1  # no more than 12 percentage points worse


def test_random_state_reproducibility():
    iris = load_iris()
    X, y = iris.data, iris.target

    rf1 = RandomForestClassifier(n_estimators=10, random_state=0)
    rf2 = RandomForestClassifier(n_estimators=10, random_state=0)

    rf1.fit(X, y)
    rf2.fit(X, y)

    pred1 = rf1.predict(X)
    pred2 = rf2.predict(X)

    assert np.array_equal(pred1, pred2)

