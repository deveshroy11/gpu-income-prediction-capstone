import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder, StandardScaler
import sys
import os

COLUMNS = [
    'age', 'workclass', 'fnlwgt', 'education', 'education-num', 'marital-status',
    'occupation', 'relationship', 'race', 'sex', 'capital-gain', 'capital-loss',
    'hours-per-week', 'native-country', 'income'
]

class AdultDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).unsqueeze(1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

def load_and_preprocess_data(train_path, test_path, batch_size=64):
    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Train file not found: {train_path}")
    if not os.path.exists(test_path):
        raise FileNotFoundError(f"Test file not found: {test_path}")

    df_train = pd.read_csv(train_path, names=COLUMNS, sep=r'\s*,\s*', engine='python', na_values="?")
    
    try:
        df_test = pd.read_csv(test_path, names=COLUMNS, sep=r'\s*,\s*', engine='python', na_values="?", skiprows=1)
    except Exception as e:
        print(f"Error loading test data: {e}")
        sys.exit(1)

    # Combine for consistent preprocessing
    df_train['dataset'] = 'train'
    df_test['dataset'] = 'test'
    
    # Fix the label in test set (remove trailing period)
    df_test['income'] = df_test['income'].str.rstrip('.')
    
    df_all = pd.concat([df_train, df_test], ignore_index=True)
    
    # Drop rows with missing values
    print(f"Original rows: {len(df_all)}")
    df_all.dropna(inplace=True)
    print(f"Rows after dropping NaNs: {len(df_all)}")
    
    if len(df_all) == 0:
        raise ValueError("No data remaining after dropping NaNs. Check data loading.")
    
    # Encode Target
    df_all['income'] = df_all['income'].apply(lambda x: 1 if x == '>50K' else 0)
    
    # Drop unnecessary columns
    df_all.drop(['fnlwgt', 'education'], axis=1, inplace=True)
    
    # Encode Categorical Features
    categorical_cols = df_all.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        if col == 'dataset':
            continue
        le = LabelEncoder()
        df_all[col] = le.fit_transform(df_all[col])
        
    # Split back into train and test
    train_data = df_all[df_all['dataset'] == 'train'].drop('dataset', axis=1)
    test_data = df_all[df_all['dataset'] == 'test'].drop('dataset', axis=1)
    
    X_train = train_data.drop('income', axis=1).values
    y_train = train_data['income'].values
    
    X_test = test_data.drop('income', axis=1).values
    y_test = test_data['income'].values
    
    # Scale Features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    # Create Datasets and Loaders
    train_dataset = AdultDataset(X_train, y_train)
    test_dataset = AdultDataset(X_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, test_loader, X_train.shape[1]
