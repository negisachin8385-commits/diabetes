import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import f1_score
from sklearn.metrics import recall_score
from sklearn.metrics import confusion_matrix
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
df=pd.read_csv("diabetes.csv")
print(df)

# first five rows
print('-----------first five rows------------')
print(df.head())

# last first rows
print('------------last five rows-----------')
print(df.tail())

# info
print('-------------info----------------------')
print(df.info())

# describe
print('--------------describe----------------')
print(df.describe())

# check missing value
print('------------check missing values---------')
print(df.isnull().sum())

# check shape
print('-------------check shape---------------')
print(df.shape)

# check duplicate values
print('--------------check duplicate values------')
print(df.duplicated().sum())

# split data into feature and target variables
print('----------split data into features and target variables------')
x=df.drop("Outcome",axis=1)
print(x)

y=df["Outcome"]
print(y)

# befor smote technique bar chart
print('------------bar chart-------')
count_class=y.value_counts()
print("--------------each class's count-----------\n",count_class)
plt.bar(count_class.index,count_class.values)
plt.xlabel("value count")
plt.ylabel("class's")
plt.title('Diabetes patients')
plt.show()

# imbalance data smote technique
smote=SMOTE(sampling_strategy="minority",random_state=42)
x,y=smote.fit_resample(x,y)
y.value_counts()

# # after smote technique
print('----------after smote technique-------')
count_class_sm=y.value_counts() 
print("---------------each class's count----------\n",count_class_sm)
plt.bar( count_class_sm.index,count_class_sm.values)
plt.xlabel("value count")
plt.ylabel("class's")
plt.title("Diabetes patients")
plt.show()

# minmax scaler
print('------------minmax scaler------------')
sm=MinMaxScaler()
x_sm=sm.fit_transform(x)
print(x_sm)

# split data into train and test
print('---------------split data into train and test-----------')
x_train,x_test,y_train,y_test=train_test_split(x_sm,y, random_state=42, shuffle=True,train_size=0.8)

print("x_train",x_train)
print("x_test.shape",x_test.shape)
print("x_train.shape",x_train.shape)
print('y_train.shape',y_train.shape)
print('y_test.shape',y_test.shape)

# model training
print("-----------------model training-----------")
model=LogisticRegression()
model.fit(x_train,y_train)

y_predict=model.predict(x_test)
print(y_predict)

# model testing
print('------------------model testing--------------')
accuracy=accuracy_score(y_test,y_predict)
print(accuracy*100)

precision=precision_score(y_test,y_predict)
print(precision*100)

recall=recall_score(y_test,y_predict)
print(recall*100)

f1=f1_score(y_test,y_predict)
print(f1*100)

# model training 2
print('-------------model training 2----------------')
clf=DecisionTreeClassifier(criterion="gini",max_depth=3, random_state=42)
clf.fit(x_train,y_train)
y_predict_dt=clf.predict(x_test)
print(y_predict_dt)

accuracydt=accuracy_score(y_test,y_predict_dt)
print(accuracydt*100)

precisiondt=precision_score(y_test,y_predict_dt)
print(precisiondt*100)

recalldt=recall_score(y_test,y_predict_dt)
print(recalldt*100)

f1dt=f1_score(y_test,y_predict_dt)
print(f1dt*100)

# model training 3
print('----------model training 3-------------')
classifier=RandomForestClassifier(n_estimators=100, random_state=42)
classifier.fit(x_train,y_train)
y_predict_forest=classifier.predict(x_test)

# model testing 3
print('-----------------model testing 3-----------')
accuracy_forest=accuracy_score(y_test,y_predict_forest)
print(accuracy_forest*100)

precision_forest=precision_score(y_test,y_predict_forest)
print(precision_forest*100)

recall_forest=recall_score(y_test,y_predict_forest)

print(recall_forest*100)

f1_forest=f1_score(y_test,y_predict_forest)
print(f1_forest*100)