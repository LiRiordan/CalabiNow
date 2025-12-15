from hyperopt import fmin, Trials, hp, tpe, STATUS_OK
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from torch import nn

### We will adapt the xgb tuner code for this.
# class CNNTuner():
#     def __init__(self, X, Y, name, early = 30):
#         self.X = X
#         self.Y = Y
#         self.name = name
#         self.early = early
#         self.n_est = 'n_estimators'
#         self.max_d = 'max_depth'
#         self.mcw = 'min_child_weight'
#         self.npt = 'num_parallel_tree'
#         self.lr = 'learning_rate'
#         self.params = {'objective': 'binary_logistic',
#                        self.n_est : hp.quniform(self.n_est, 50, 300, 50), 
#                        self.max_d: hp.quniform(self.max_d, 4, 10, 1),
#                        self.mcw: hp.quniform(self.mcw, 0, 200, 20), 
#                        self.npt: hp.quniform(self.npt, 2, 5, 1), 
#                        self.lr: hp.loguniform(self.lr, -4, -1)}
#         self.seed = 100
#         self.test_size = 0.2
#         self.X_train, self.X_test, self.Y_train, self.Y_test = train_test_split(self.X, self.Y, 
#                                                                                 test_size = self.test_size, random_state=self.seed)
#         self.evals = 5
#         self.trial = Trials()

#     def objective(self, params):
#         clf = XGBClassifier(n_estimators = int(params[self.n_est]), objective = params["objective"], 
#                             max_depth = int(params[self.max_d]), learning_rate = params[self.lr],
#                             num_parallel_tree = int(params[self.npt]),
#                             early_stopping_rounds = self.early)
#         clf.fit(self.X_train, self.Y_train, eval_set = [(self.X_test, self.Y_test)])
#         prediction = clf.predict(self.X_test)
#         accuracy = mean_squared_error(self.Y_test, prediction)
#         return {'loss': accuracy, 'status': STATUS_OK}
    
#     def optimise(self):
#         print(f'Initialising optimiser for {self.name}')
#         bst_par = fmin(fn = self.objective, space = self.params, algo = tpe.suggest, 
#                        max_evals = self.evals, trials = self.trial)
#         print(f'Optimiser completed for {self.name}')
#         return {self.n_est: bst_par[self.n_est], self.max_d: bst_par[self.max_d],
#                 self.lr: bst_par[self.lr], self.mcw: bst_par[self.mcw],
#                 self.npt: bst_par[self.npt]}