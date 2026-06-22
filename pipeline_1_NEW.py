
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import OneHotEncoder, StandardScaler, RobustScaler, PowerTransformer, PolynomialFeatures
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression as logreg, RidgeClassifier
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.metrics import classification_report, RocCurveDisplay, confusion_matrix
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import IterativeImputer, SimpleImputer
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
    #('interact', PolynomialFeatures(degree = 2, interaction_only = False)),
    ('scaler',RobustScaler())])
    
categorical_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='constant', fill_value=-1)), #[]
    ('ohe', OneHotEncoder(handle_unknown='ignore'))])
    

preprocessor = ColumnTransformer([
    ("cat", categorical_pipeline, categorical_columns),
    ("num", numerical_pipeline, numerical_columns)],
    n_jobs = -1
)

#PIPELINE
pipe = Pipeline([
    ('scaler',preprocessor),
    #('smote',SMOTE(random_state = RNG)),
    ('model',logreg(penalty = 'elasticnet', solver= 'saga', max_iter = 50000))
])

parameters = {
    'scaler__num__scaler': [StandardScaler(), RobustScaler(), PowerTransformer()],
    #'smote': [
    #    SMOTE(random_state=RNG, k_neighbors=5),
    #    'passthrough'
    #],
    'model__l1_ratio': [0.05, 0.1, 0.15],
    'model__C' : [0.05, 0.1, 0.15],
    'model__class_weight' : [None, 'balanced']
}

grid_search = GridSearchCV(estimator = pipe, param_grid = parameters, cv = 5, scoring = 'roc_auc', n_jobs=-1, verbose = 1)
grid_search.fit(x_train,y_train)
best_model = grid_search.best_estimator_

y_pred = best_model.predict(x_test)
print(classification_report(y_test,y_pred))
print(confusion_matrix(y_test,y_pred))

results = pd.DataFrame(grid_search.cv_results_)
print(
    results[
        ['mean_test_score',
         'std_test_score',
         'rank_test_score']
    ].sort_values('rank_test_score').head()
)
#sorted_results = results[['params', 'mean_test_score', 'rank_test_score']].sort_values(by='rank_test_score')
#sorted_results.to_csv(r"C:\Users\emilb\Documents\DesEng 2025\Data Science\AP2\datas\model_results.csv")

'''features = best_model.named_steps['scaler'].get_feature_names_out() #get feature names after onehotencoder
coeffs = best_model.named_steps['model'].coef_[0] 

feature_summary = pd.DataFrame({
    'Feature': features,
    'Weight' : coeffs
}).sort_values(by='Weight', key = abs, ascending = False)'''

#print(feature_summary)
#print("parameters:")
#print(grid_search.best_params_)
RocCurveDisplay.from_estimator(best_model, x_test, y_test)
plt.plot([0,1],[0,1], color = 'black',linestyle = "--")
plt.show()