#Importing all the libraries required for math and visualization
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
#Importing all the libraries required for training and testing the dataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder , StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import VarianceThreshold
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score , mean_squared_error

#loading the dataset
df=pd.read_csv('expected_ctc.csv')
#we will get the shape of the given file
print(df.shape)
#we will get the information about the file
print("Info of the dataset")
print(df.info())
#printing first 5 rows of dataset
print("first 5 rows of the data are: ")
print(df.head())
# we will check the missing values and print in descending order
print(df.isnull().sum()[df.isnull().sum()>0])
print('='*60)
# Exploratori data analysis (EDA)
#histplot for checking for outlayers
print("creating histplot for checking for outlayers")
sns.histplot(df['Expected_CTC'],bins=70,kde= True)
plt.xlabel("Expected_CTC")
plt.ylabel("Frequency")
plt.title("Expected_CTC distribution")
plt.show()

#box plot for department and expected ctc
print("creating box plot for department's vs expected ctc")
sns.boxplot(x='Department',y='Expected_CTC', data =df)
plt.xticks(rotation=45)
plt.ylabel("Expected_CTC")
plt.xlabel("Department's")
plt.title("Expected_CTC distribution")
plt.tight_layout()
plt.show()

#corelation heatmap of all numeric values 
#it checks the data and shows the relationship btw all of the data
corr=df.corr(numeric_only=True)
sns.heatmap(corr,cmap="coolwarm")
plt.title("corelation btw all numeric values")
plt.tight_layout()
plt.show()
print('='*70)
#cleaning and preparation of data
# removing unwated data 
print("removing unwanted columns like IDX,Applicant_ID")
df=df.drop(["IDX","Applicant_ID"],axis=1)
"""rom the heat map visuals we can see that 
we have high correlation between currect_ctc and expected ctc 
which may lead to data leakage  so we will be removing that column"""
df=df.drop("Current_CTC",axis=1)
print("removed 'Current_CTC' column to prevent data leakage")

# Defining the X,Y values to train our data
x=df.drop("Expected_CTC",axis=1)
y=df["Expected_CTC"]

#Training the model
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
print("training test size{x_train.shape[0]},testing size={x_test.shape[0]}")
print('='*70)

#Treating outliers using capping
numeric_outliers=x_train.select_dtypes(include=np.number).columns.tolist()
for col in numeric_outliers :
    #setting upper limit to .99 of original value
    upper_limit=x_train[col].quantile(.99)
    # Cap the values in the training set
    x_train[col]=np.where(x_train[col]>upper_limit,upper_limit,x_train[col])
    # Cap the values in the testing set
    x_test[col]=np.where(x_test[col]>upper_limit,upper_limit,x_test[col])

print("all the outliers are capped to the 99Th percentile")
print('='*70)

# Creating a pipeline 
#separeting numerical and categorical variables

num_cols=x_train.select_dtypes(include=np.number).columns.tolist()
cat_cols=x_train.select_dtypes(include=['object']).columns.tolist()

 # pipeline for numeric columns
numeric_transformers=Pipeline(steps=[
  ('imputer',SimpleImputer(strategy='median')),
  ('variance',VarianceThreshold()),
  ('onehot',StandardScaler())
 ])
 # pipeline for categorical columns
categorical_transformers=Pipeline(steps=[
  ('imputer',SimpleImputer(strategy='most_frequent')),
  ('onehot',OneHotEncoder(handle_unknown='ignore'))
 ])

# combining these two for main pipeline
preprocessor=ColumnTransformer(
 transformers=[
  ('num',numeric_transformers,num_cols),
  ('col',categorical_transformers,cat_cols)
 ]
)
print("created a data processing pipeline")
print('='*50)
# we will be using two models linear regression and random forest regression 
#model-1 linear regression
linreg_pipeline=Pipeline(steps=[("preprocessor",preprocessor),
                               ("regressor",LinearRegression())])
linreg_pipeline.fit(x_train,y_train)
y_pred_lr=linreg_pipeline.predict(x_test)

#evaluating the model 1 perfomance
mse_lr=mean_squared_error(y_test,y_pred_lr)
r2_lr=r2_score(y_test,y_pred_lr)
print(f"Mean squared error (MSE) score of linear regressor is = {mse_lr:.2f}")
print(f"R square score of linear regression model is = {r2_lr:.4f}")

 # model 2 random forest regressor 
rf_pipeline = Pipeline(steps=[("preprocessor", preprocessor),
                              ("regressor", RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1))])
rf_pipeline.fit(x_train, y_train)
y_pred_rf = rf_pipeline.predict(x_test)
# Evaluating the model 2 perfomance
mse_rf = mean_squared_error(y_test, y_pred_rf)
r2_rf = r2_score(y_test, y_pred_rf)
print(f"Random Forest MSE {mse_rf:.2f}")
print(f"Random Forest R square {r2_rf:.4f}")
