from xgboost import XGBClassifier

class XGBoostTrainer():
    def __init__(self, params, X_train, Y_train, name):
        self.n_est = 'n_estimators'
        self.max_d = 'max_depth'
        self.mcw = 'min_child_weight'
        self.npt = 'num_parallel_tree'
        self.lr = 'learning_rate'
        self.params = params
        self.X_train = X_train
        self.Y_train = Y_train
        self.name = name

    def train(self):
        self.Model = XGBClassifier(objective = 'binary:logistic', n_estimators = int(self.params[self.n_est]),
                                   max_depth = int(self.params[self.max_d]), learning_rate = self.params[self.lr],
                                   min_child_weight = int(self.params[self.mcw]), 
                                   num_parallel_tree = int(self.params[self.npt]))
        self.Model.fit(self.X_train, self.Y_train)
        self.Model.save_model(self.name)
        print(f'Model for {self.name} saved')
        
