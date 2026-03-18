import pandas as pd
from sklearn.preprocessing import StandardScaler

def clean_and_preprocess(df):
    df = df.dropna()
    
    df = pd.get_dummies(df, columns=['type'], drop_first=True)
    
    # Scale numerical features
    scaler = StandardScaler()
    numerical_cols = ['amount', 'oldbalanceOrg', 'newbalanceOrig', 'oldbalanceDest', 'newbalanceDest']
    df[numerical_cols] = scaler.fit_transform(df[numerical_cols])
    
    # Feature engineering
    df['balance_diff'] = df['newbalanceOrig'] - df['oldbalanceOrg']
    df['user_freq'] = df.groupby('nameOrig')['amount'].transform('count')
    
    return df