import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import pickle
import os

def load_data(filepath):
    """
    Load sonar data from CSV file
    
    Parameters:
    filepath (str): Path to the CSV file
    
    Returns:
    tuple: (X, Y) features and labels
    """
    try:
        # Load dataset (no header)
        sonar_data = pd.read_csv(filepath, header=None)
        print(f"Dataset loaded successfully: {sonar_data.shape[0]} rows, {sonar_data.shape[1]} columns")
        
        return sonar_data
    except FileNotFoundError:
        print(f"Error: File not found at {filepath}")
        print("Please download the dataset from:")
        print("https://drive.google.com/file/d/1pQxtljlNVh0DHYg-Ye7dtpDTlFceHVfa/view")
        print("And place it in the 'data' folder as 'sonar_data.csv'")
        return None

def analyze_data(sonar_data):
    """
    Perform basic data analysis
    
    Parameters:
    sonar_data (DataFrame): Loaded dataset
    """
    print("\n=== Dataset Analysis ===")
    print(f"Shape: {sonar_data.shape}")
    print(f"\nColumn 60 (Target) distribution:")
    print(sonar_data[60].value_counts())
    print("\n" + "="*50)
    
    print("\nTarget value meanings:")
    print("M --> Mine")
    print("R --> Rock")
    
    print("\nGroup means by target:")
    print(sonar_data.groupby(60).mean().head())

def prepare_data(sonar_data):
    """
    Prepare data for training
    
    Parameters:
    sonar_data (DataFrame): Loaded dataset
    
    Returns:
    tuple: (X_train, X_test, Y_train, Y_test)
    """
    # Separating features and labels
    X = sonar_data.drop(columns=60, axis=1)
    Y = sonar_data[60]
    
    print(f"\nFeatures shape: {X.shape}")
    print(f"Labels shape: {Y.shape}")
    
    # Split data into training and testing sets
    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=0.1, stratify=Y, random_state=1
    )
    
    print(f"\nTraining set: {X_train.shape}")
    print(f"Testing set: {X_test.shape}")
    
    return X_train, X_test, Y_train, Y_test

def train_model(X_train, Y_train):
    """
    Train logistic regression model
    
    Parameters:
    X_train: Training features
    Y_train: Training labels
    
    Returns:
    LogisticRegression: Trained model
    """
    print("\n=== Training Model ===")
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, Y_train)
    print("Model training completed!")
    
    return model

def evaluate_model(model, X_train, Y_train, X_test, Y_test):
    """
    Evaluate model performance
    
    Parameters:
    model: Trained model
    X_train, Y_train: Training data
    X_test, Y_test: Testing data
    """
    print("\n=== Model Evaluation ===")
    
    # Training accuracy
    X_train_prediction = model.predict(X_train)
    training_data_accuracy = accuracy_score(X_train_prediction, Y_train)
    print(f'Accuracy on training data: {training_data_accuracy:.4f}')
    
    # Test accuracy
    X_test_prediction = model.predict(X_test)
    test_data_accuracy = accuracy_score(X_test_prediction, Y_test)
    print(f'Accuracy on test data: {test_data_accuracy:.4f}')

def save_model(model, filename='sonar_model.pkl'):
    """
    Save trained model to file
    
    Parameters:
    model: Trained model
    filename (str): Output filename
    """
    with open(filename, 'wb') as file:
        pickle.dump(model, file)
    print(f"\nModel saved as '{filename}'")

def main():
    """Main execution function"""
    print("="*60)
    print("Sonar Rock vs Mine Prediction - Model Training")
    print("="*60)
    
    # Create data directory if it doesn't exist
    if not os.path.exists('data'):
        os.makedirs('data')
        print("Created 'data' directory")
    
    # Load data
    data_path = 'data/sonar_data.csv'
    sonar_data = load_data(data_path)
    
    if sonar_data is None:
        return
    
    # Analyze data
    analyze_data(sonar_data)
    
    # Prepare data
    X_train, X_test, Y_train, Y_test = prepare_data(sonar_data)
    
    # Train model
    model = train_model(X_train, Y_train)
    
    # Evaluate model
    evaluate_model(model, X_train, Y_train, X_test, Y_test)
    
    # Save model
    save_model(model)
    
    print("\n" + "="*60)
    print("Training completed successfully!")
    print("Run 'python sonar_prediction.py' to make predictions")
    print("="*60)

if __name__ == "__main__":
    main()