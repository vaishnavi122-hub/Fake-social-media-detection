import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, learning_curve
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_curve, auc, precision_score, recall_score, f1_score
from sklearn.model_selection import GridSearchCV
from sklearn import preprocessing
import matplotlib.pyplot as plt
import gender_guesser.detector as gender
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, BaggingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression

def predict_sex(name):
    sex = name.apply(lambda x: 'male' if 'mr' in x.lower() else 'female' if 'ms' in x.lower() else 'unknown')
    sex_dict = {'male': 1, 'female': 0, 'unknown': -1}
    sex_code = sex.map(sex_dict).fillna(-1).astype(int)  # Fill missing values with -1 and convert to int
    return sex_code

def extract_features(x):
    lang_list = list(enumerate(np.unique(x['lang'])))
    lang_dict = {name: i for i, name in lang_list}
    x.loc[:, 'lang_code'] = x['lang'].map(lambda x: lang_dict[x]).astype(int)
    x.loc[:, 'sex_code'] = predict_sex(x['name'])
    feature_columns_to_use = ['statuses_count', 'followers_count', 'friends_count', 'favourites_count', 'listed_count', 'sex_code', 'lang_code']
    x = x.loc[:, feature_columns_to_use]
    x = x.apply(pd.to_numeric, errors='coerce')
    imputer = SimpleImputer(strategy='mean')
    x = imputer.fit_transform(x)
    return x

def plot_learning_curve(estimator, title, X, y, ylim=None, cv=None, n_jobs=1, train_sizes=np.linspace(.1, 1.0, 5)):
    plt.figure()
    plt.title(title)
    if ylim is not None:
        plt.ylim(*ylim)
    plt.xlabel("Training examples")
    plt.ylabel("Score")
    train_sizes, train_scores, test_scores = learning_curve(estimator, X, y, cv=cv, n_jobs=n_jobs, train_sizes=train_sizes)
    train_scores_mean = np.mean(train_scores, axis=1)
    train_scores_std = np.std(train_scores, axis=1)
    test_scores_mean = np.mean(test_scores, axis=1)
    test_scores_std = np.std(test_scores, axis=1)
    plt.grid()
    plt.fill_between(train_sizes, train_scores_mean - train_scores_std, train_scores_mean + train_scores_std, alpha=0.1, color="r")
    plt.fill_between(train_sizes, test_scores_mean - test_scores_std, test_scores_mean + test_scores_std, alpha=0.1, color="g")
    plt.plot(train_sizes, train_scores_mean, 'o-', color="r", label="Training score")
    plt.plot(train_sizes, test_scores_mean, 'o-', color="g", label="Cross-validation score")
    plt.legend(loc="best")
    return plt

def plot_confusion_matrix(cm, title='Confusion matrix', cmap=plt.cm.Blues):
    target_names = ['Fake']
    plt.imshow(cm, interpolation='nearest', cmap=cmap)
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(target_names))
    plt.xticks(tick_marks, target_names, rotation=45)
    plt.yticks(tick_marks, target_names)
    plt.tight_layout()
    plt.ylabel('True label')
    plt.xlabel('Predicted label')

def plot_roc_curve(y_test, y_pred):
    false_positive_rate, true_positive_rate, thresholds = roc_curve(y_test, y_pred)
    roc_auc = auc(false_positive_rate, true_positive_rate)
    plt.title('Receiver Operating Characteristic')
    plt.plot(false_positive_rate, true_positive_rate, 'b', label='AUC = %0.2f' % roc_auc)
    plt.legend(loc='lower right')
    plt.plot([0, 1], [0, 1], 'r--')
    plt.xlim([-0.1, 1.2])
    plt.ylim([-0.1, 1.2])
    plt.ylabel('True Positive Rate')
    plt.xlabel('False Positive Rate')
    plt.show()

def train(X_train, y_train, X_test, y_test, algorithm):
    if algorithm == "Logistic Regression":
        clf = LogisticRegression(random_state=44)
    elif algorithm == "SVM":
        clf = SVC(random_state=44, probability=True)
    elif algorithm == "Decision Tree":
        clf = DecisionTreeClassifier(random_state=44)
    elif algorithm == "Random Forest":
        clf = RandomForestClassifier(random_state=44)
    elif algorithm == "Gradient Boosting":
        clf = GradientBoostingClassifier(random_state=44)
    elif algorithm == "AdaBoost":
        clf = AdaBoostClassifier(random_state=44)
    elif algorithm == "Bagging":
        base_estimator = DecisionTreeClassifier(random_state=44)
        clf = BaggingClassifier(base_estimator=base_estimator, n_estimators=50, random_state=44)
    elif algorithm == "KNN":
        clf = KNeighborsClassifier(n_neighbors=5)
    elif algorithm == "Naive Bayes":
        clf = GaussianNB()
    else:
        raise ValueError("Invalid algorithm selected")

    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    best_estimator = clf
    scores = accuracy_score(y_train, clf.predict(X_train))
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')
    return y_test, y_pred, best_estimator, scores, precision, recall, f1