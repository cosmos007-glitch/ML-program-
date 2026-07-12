from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
import numpy as np

x_train = np.array([1,2,3,4,5])
y_train = np.array([2,4,5,4,5])

ridge_regressor = Ridge()


parameters = {'alpha':[1,2,5,10,20,30,40,50,60,80]}
ridgecv = GridSearchCV(ridge_regressor,parameters,scoring='neg_mean_squared_error',cv = 5)
ridgecv.fit(x_train, y_train)

print(ridgecv.best_params_)