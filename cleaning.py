
import pandas as pd
import glob
files=glob.glob("*.csv")
dfs=[]
for file in files:
    df=pd.read_csv(file)
    df['brand']=file.replace('.csv', '')
    for col in ['model','transmission','fuelType']:
        df[col]=df[col].astype(str)
        df[col] = df[col].str.strip()
        df[col] = df[col].str.title()
        print(df[col])
    dfs.append(df)
master_df=pd.concat(dfs, ignore_index=True)
master_df['brand']=master_df['brand'].replace({'hyundi':'hyundai','merc':'mercedes','vw':'volkswagen'})
master_df['tax']=master_df['tax'].fillna(master_df['tax(£)'])
master_df=master_df.drop(columns=['tax(£)'])
master_df['tax']=master_df['tax'].fillna(master_df['tax'].median())
master_df['mpg']=master_df['mpg'].fillna(master_df['mpg'].median())
master_df=master_df.drop_duplicates()
master_df=master_df[master_df['year']<=2024]  
print(master_df.head())
master_df.info()
print(master_df.shape)
print(master_df.dtypes)
print(master_df.isnull().sum())
print(master_df.nunique())
print(master_df.duplicated().sum())
print(master_df.describe())
print(list(master_df.columns))                                                     
print(master_df['model'].unique())  
print(master_df['fuelType'].unique())                                                  
print(master_df['transmission'].unique())
print(master_df['model'].value_counts())
zero_engine=master_df[master_df['engineSize']==0]
print(zero_engine['fuelType'].value_counts())
master_df = master_df[(master_df['engineSize'] > 0) | (master_df['fuelType'] == 'Electric')]
print(master_df.shape)
print(master_df[master_df['mpg'] < 10][['brand', 'model', 'fuelType', 'mpg', 'engineSize']])
print(master_df[master_df['mpg'] > 200][['brand', 'model', 'fuelType', 'mpg', 'engineSize']])
master_df = master_df[master_df['mpg'] >= 10]
print(master_df.shape)
master_df.to_csv('cars_cleaned.csv', index=False)