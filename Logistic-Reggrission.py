#%% md
# **Logistic Regression for cancer prediction**
#%%
#Basic imports
import pandas as pd
import seaborn as sns

#%%
#load the data
df=pd.read_csv("Data.csv")
df.head()
#%%
#check for null values visually
sns.heatmap(df.isnull())
#%%
#Drop unused columns,id is irrelevant and "Unnamed: 32" is a null column
df.drop(["Unnamed: 32","id"],axis=1,inplace=True)
df.head()
#%%
# convert diagnosis from text to numbers
# M (Malignant) = 1, B (Benign) = 0
df.diagnosis =[1 if value=="M" else 0 for value in df.diagnosis]
df.head()
#%%
#quick look at how many malignant(خبيث) vs benign(حميد) cases we have
df["diagnosis"].value_counts().plot(kind="bar")
#%%
#Divide into target variable and predictors
y=df["diagnosis"]
x=df.drop("diagnosis",axis=1)

#%%
#Normalizing Data before training
#some columns have values in thousands (like area) and some in decimals (like smoothness)
# standardScaler brings everything to the same scale so the model treats them equally

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()

X_scaled = scaler.fit_transform(x)
X_scaled

#%%
#split into train and test sets
#70% for training, 30% for testing
#the model will NEVER see X_test during training

from sklearn.model_selection import train_test_split
X_train,X_test,y_train,y_test=train_test_split(X_scaled,y,test_size=0.3,random_state=42)
#%%
from sklearn.linear_model import LogisticRegression
# create the model
lr = LogisticRegression()
#Train the model
lr.fit(X_train,y_train)

# predict on test data
y_pred=lr.predict(X_test)
y_pred
#%% md
# # **Evaluation of the Model**
#%%
#how accurate is the model overall
from sklearn.metrics import accuracy_score,classification_report
accuracy=accuracy_score(y_test,y_pred)
print(f"The Accuracy is: {accuracy:.2f}")
#%%
print(classification_report(y_test,y_pred))
#%%
# confusion matrix - shows exactly where the model got it right and wrong
# top left: correctly predicted benign
# bottom right: correctly predicted malignant
# top right & bottom left: mistakes
from sklearn.metrics import confusion_matrix
import seaborn as sns

cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d")