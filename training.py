import pickle
from sklearn.metrics import classification_report, confusion_matrix

import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import numpy as np


data_dict = pickle.load(open('data.pickle', 'rb'))

data = np.asarray(data_dict['data'])
labels = np.asarray(data_dict['labels'])

x_train, x_test, y_train, y_test = train_test_split(data, labels, test_size=0.2, shuffle=True, stratify=labels)

model = RandomForestClassifier()

model.fit(x_train, y_train)

y_predict = model.predict(x_test)

score = accuracy_score(y_predict, y_test)

print('{}% of samples were classified correctly !'.format(score * 100))

print(classification_report(y_test, y_predict))

conf = confusion_matrix(y_pred=y_predict,y_true=y_test)

plt.title("Random Forest Classifier")
ax= plt.subplot()
sns.heatmap(conf, annot=True, fmt="", linewidths=2, cmap="Blues")
ax.set_xlabel('Predicted');
ax.set_ylabel('Real');
plt.show()

f = open('model.p', 'wb')
pickle.dump({'model': model}, f)
f.close()
