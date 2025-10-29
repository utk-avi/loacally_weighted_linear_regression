import math
import numpy as np
import matplotlib.pyplot as plt
import utility as util
from linear_mode1 import LinearModel


x_train, y_train = util.load_dataset('ds5_train.csv', add_intercept=True)
x_test, y_test = util.load_dataset('ds5_test.csv', add_intercept=True)
x_valid, y_valid = util.load_dataset('ds5_valid.csv', add_intercept=True)

plt.xlabel('x1')
plt.ylabel('y')

class LWR(LinearModel):
    def __init__(self,tau):
        super().__init__()
        self.tau = tau
        self.x = None
        self.y = None
    
    def fit(self, x, y):
        self.x = x
        self.y = y
    
    def predict(self, x):
        l,n = x.shape

        w_vector = np.exp(-np.linalg.norm(self.x - np.reshape(x, (l,-1,n)), ord=2, axis=2)**2 / (2 * self.tau ** 2))

        w = np.apply_along_axis(np.diag, axis=1, arr=w_vector)
        theta = np.linalg.inv(self.x.T @ w @ self.x) @ self.x.T @ w @ self.y

        return np.einsum('ij,ij->i', x, theta)
    
clf = LWR(tau=0.05)
clf.fit(x_train, y_train)

def plot(x, y_label, y_pred, title):
    plt.plot(x[:, 1], y_pred, 'ro', label='Predicted')
    plt.plot(x[:, 1], y_label, 'bx', label='label')
    plt.suptitle(title, fontsize=12)
    plt.legend(loc ='upper left')
    plt.show()

y_valid_pred = clf.predict(x_valid)
plot(x_valid, y_valid, y_valid_pred, 'LWR on validation data')

mse = np.mean((y_valid_pred - y_valid) ** 2)
print(f'LWR validation MSE: {mse}')