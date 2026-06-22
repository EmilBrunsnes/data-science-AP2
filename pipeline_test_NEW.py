
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import OneHotEncoder, StandardScaler, RobustScaler, PowerTransformer, PolynomialFeatures
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression as logreg, RidgeClassifier
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.metrics import classification_report, RocCurveDisplay, confusion_matrix, roc_curve, recall_score, ConfusionMatrixDisplay
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.utils import resample
import numpy as np
RNG = 42

df = pd.read_csv(r"C:\Users\emilb\Documents\DesEng 2025\Data Science\AP2\datas\clean_heart_disease.csv")
df = df.drop('Unnamed: 0',axis = 1)
x = df.drop('num',axis = 1)
y = df['num']

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.2, random_state = RNG)

#PREPROCESSOR
numerical_columns = ['age','trestbps','chol','thalach','oldpeak']
categorical_columns = ['cp','fbs','restecg','exang','thal','slope']

mice_imputer = IterativeImputer(max_iter=10, random_state=42)
numerical_pipeline = Pipeline([
    ('imputer', IterativeImputer(max_iter=10, random_state=RNG)),
    ('scaler',RobustScaler()),
    ])
    
categorical_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='constant', fill_value=-1)),
    ('ohe', OneHotEncoder(drop = None))])
    

preprocessor = ColumnTransformer([
    ("cat", categorical_pipeline, categorical_columns),
    ("num", numerical_pipeline, numerical_columns)],
    n_jobs = -1
)

#PIPELINE
best_model = Pipeline([
    ('scaler',preprocessor),
    ('model',logreg(penalty = 'elasticnet', solver= 'saga', C = 0.05, l1_ratio=0.05, max_iter = 50000))
])
best_model.fit(x_train, y_train)
y_pred = (best_model.predict_proba(x_test)[:,1] > 0.47)
print(classification_report(y_test,y_pred))
print(confusion_matrix(y_test,y_pred))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    display_labels=["Healthy", "Heart Disease"],
    cmap="Blues"
)

plt.title("Confusion Matrix")
plt.show()
'''
recall_scores = []
for i in range(10000):
    y_test_resampled, y_pred_resampled = resample(y_test,y_pred)
    score = recall_score(y_test_resampled, y_pred_resampled)
    recall_scores.append(score)

lower = np.percentile(recall_scores, 2.5)
upper = np.percentile(recall_scores, 97.5)
mean = np.percentile(recall_scores, 50)
print(lower,mean,upper)
plt.hist(recall_scores, bins = 15, alpha = 0.8)
plt.title("True positive rate confidence interval")
plt.axvline(lower, color = 'black', linestyle = 'dotted', label = '2.5th percentile')
plt.axvline(upper, color = 'black', linestyle = 'dotted',label = '97.5th percentile')
plt.axvline(mean, color = 'black', linestyle = 'dotted',label = 'Mean')
plt.xlabel("True positive rate")
plt.ylabel("Frequency density")
plt.legend()
plt.show()'''


features = best_model.named_steps['scaler'].get_feature_names_out() #get feature names after onehotencoder
coeffs = best_model.named_steps['model'].coef_[0] 

feature_summary = pd.DataFrame({
    'Feature': features,
    'Weight' : coeffs,
    'Odds ratio': 2.71828**coeffs
}).sort_values(by='Weight', key = abs, ascending = False)

print(feature_summary)

'''fpr, tpr, thresholds = roc_curve(y_test, y_pred)
tnr = 1 - fpr

plt.figure(figsize=(9, 6))
plt.plot(thresholds, tpr, color='green', label='TPR')
plt.plot(thresholds, tnr, color='red', label='TNR')
plt.xlabel("Threshold")
plt.ylabel("Rate")
plt.grid(True, which = 'both')
plt.title("True postive rate vs False postiive rate")
plt.minorticks_on()
plt.legend()

plt.show()'''