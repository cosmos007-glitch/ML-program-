import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv(r'C:\Users\suman\Downloads\airline_dataset.zip')
df.head()
# print(df)


df_clean = df.dropna(subset = [      
        'revenue_usd_m',
        'passengers_carried_m',
        'fuel_cost_usd_m',
        'fuel_cost_pct_revenue',
        'fleet_size',
        'daily_fuel_consumption_bbl', 
        'net_profit_usd_m'])

X = df_clean[[      
        'revenue_usd_m',
        'passengers_carried_m',
        'fuel_cost_usd_m',
        'fuel_cost_pct_revenue',
        'fleet_size',
        'daily_fuel_consumption_bbl']]

y = df_clean['net_profit_usd_m']

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.3, random_state = 45)

# X is input features (independent variables), y is target (dependent variable), test_size is This decides how much data goes to testing like if test_size = 0.3 the 30% test data and remaining 70% training data, random_state is to fix the data it is not there then every time we will get different data on every run

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)   # fit_tranform() learn + apply
X_test = scaler.transform(X_test)         # transform() apply only 

from sklearn.linear_model import Lasso
from sklearn.model_selection import GridSearchCV

lasso = Lasso()
parameters = {'alpha':[0.1, 0.28, 0.5, 3]}
lassocv = GridSearchCV(lasso, parameters, scoring = 'neg_mean_squared_error', cv = 5)

lassocv.fit(X_train, y_train)
print(lassocv.best_params_)
print(lassocv.best_score_)

lasso_pred = lassocv.predict(X_test) # Model learned patterns from X_train, It has already “seen” this data from lassocv.fit(X_train, y_train) this line of code
print(lasso_pred)                    # and now it is going to predict the 
                                     # X_test is unseen data

import seaborn as sns

sns.displot(lasso_pred - y_test, kde = True)   # lasso_pred -----> prediction value, y_test ----> actual value 
plt.title("Lasso Regression")                  # So, error or residual = prediction value - actual value
plt.show()

from sklearn.metrics import r2_score
# score = r2_score(y_test, lasso_pred)
# print("The r^2 score is: ", score)

train_pred = lassocv.predict(X_train)

print("Train R2:", r2_score(y_train, train_pred))
print("Test R2:", r2_score(y_test, lasso_pred))

