import numpy as np
import pickle
import sys

def load_model(model_path='sonar_model.pkl'):
    """
    Load trained model from file
    
    Parameters:
    model_path (str): Path to saved model
    
    Returns:
    model: Loaded model
    """
    try:
        with open(model_path, 'rb') as file:
            model = pickle.load(file)
        print(f"Model loaded successfully from '{model_path}'")
        return model
    except FileNotFoundError:
        print(f"Error: Model file '{model_path}' not found.")
        print("Please run 'python train_model.py' first to train and save the model.")
        return None

def predict(model, input_data):
    """
    Make prediction using trained model
    
    Parameters:
    model: Trained model
    input_data: List or array of 60 features
    
    Returns:
    str: Prediction result
    """
    # Convert to numpy array
    input_data_as_numpy_array = np.asarray(input_data)
    
    # Reshape for single prediction
    input_data_reshaped = input_data_as_numpy_array.reshape(1, -1)
    
    # Make prediction
    prediction = model.predict(input_data_reshaped)
    
    return prediction[0]

def main():
    """Main execution function"""
    print("="*60)
    print("Sonar Rock vs Mine Prediction System")
    print("="*60)
    
    # Load model
    model = load_model()
    if model is None:
        sys.exit(1)
    
    # Example input data (Rock sample)
    input_data = (
        0.0307, 0.0523, 0.0653, 0.0521, 0.0611, 0.0577, 0.0665, 0.0664,
        0.1460, 0.2792, 0.3877, 0.4992, 0.4981, 0.4972, 0.5607, 0.7339,
        0.8230, 0.9173, 0.9975, 0.9911, 0.8240, 0.6498, 0.5980, 0.4862,
        0.3150, 0.1543, 0.0989, 0.0284, 0.1008, 0.2636, 0.2694, 0.2930,
        0.2925, 0.3998, 0.3660, 0.3172, 0.4609, 0.4374, 0.1820, 0.3376,
        0.6202, 0.4448, 0.1863, 0.1420, 0.0589, 0.0576, 0.0672, 0.0269,
        0.0245, 0.0190, 0.0063, 0.0321, 0.0189, 0.0137, 0.0277, 0.0152,
        0.0052, 0.0121, 0.0124, 0.0055
    )
    
    print(f"\nInput features: {len(input_data)} values")
    print("First 10 features:", input_data[:10])
    print("Last 10 features:", input_data[-10:])
    
    # Make prediction
    print("\nMaking prediction...")
    prediction = predict(model, input_data)
    
    # Display result
    print("\n" + "="*40)
    print("PREDICTION RESULT")
    print("="*40)
    print(f"Predicted class: '{prediction}'")
    
    if prediction == 'R':
        print("✓ The object is a ROCK")
    elif prediction == 'M':
        print("⚠️ The object is a MINE")
    else:
        print("Unknown prediction")
    
    print("="*40)

def interactive_mode():
    """Interactive mode for custom predictions"""
    print("\n" + "="*60)
    print("Interactive Prediction Mode")
    print("="*60)
    
    model = load_model()
    if model is None:
        return
    
    while True:
        print("\nOptions:")
        print("1. Use sample Rock data")
        print("2. Use sample Mine data")
        print("3. Enter custom data")
        print("4. Exit")
        
        choice = input("\nEnter your choice (1-4): ").strip()
        
        if choice == '1':
            # Rock sample
            input_data = (
                0.0307, 0.0523, 0.0653, 0.0521, 0.0611, 0.0577, 0.0665, 0.0664,
                0.1460, 0.2792, 0.3877, 0.4992, 0.4981, 0.4972, 0.5607, 0.7339,
                0.8230, 0.9173, 0.9975, 0.9911, 0.8240, 0.6498, 0.5980, 0.4862,
                0.3150, 0.1543, 0.0989, 0.0284, 0.1008, 0.2636, 0.2694, 0.2930,
                0.2925, 0.3998, 0.3660, 0.3172, 0.4609, 0.4374, 0.1820, 0.3376,
                0.6202, 0.4448, 0.1863, 0.1420, 0.0589, 0.0576, 0.0672, 0.0269,
                0.0245, 0.0190, 0.0063, 0.0321, 0.0189, 0.0137, 0.0277, 0.0152,
                0.0052, 0.0121, 0.0124, 0.0055
            )
            print("Using Rock sample data...")
            
        elif choice == '2':
            # Mine sample (you can replace with actual mine data)
            input_data = (
                0.0260, 0.0363, 0.0136, 0.0272, 0.0214, 0.0338, 0.0655, 0.1400,
                0.1843, 0.2354, 0.2720, 0.2442, 0.1665, 0.0336, 0.1302, 0.1708,
                0.2177, 0.3175, 0.3714, 0.4552, 0.5700, 0.7397, 0.8962, 0.9988,
                0.9669, 0.8529, 0.7352, 0.6106, 0.5435, 0.4530, 0.3373, 0.2514,
                0.1930, 0.1648, 0.1133, 0.0951, 0.1761, 0.1600, 0.1170, 0.1308,
                0.1295, 0.1101, 0.0963, 0.0761, 0.0636, 0.0542, 0.0441, 0.0356,
                0.0297, 0.0239, 0.0179, 0.0123, 0.0094, 0.0063, 0.0065, 0.0070,
                0.0065, 0.0047, 0.0031, 0.0020
            )
            print("Using Mine sample data...")
            
        elif choice == '3':
            print("\nEnter 60 comma-separated values (e.g., 0.0307,0.0523,...):")
            try:
                user_input = input("Values: ").strip()
                input_data = tuple(map(float, user_input.split(',')))
                if len(input_data) != 60:
                    print(f"Error: Expected 60 values, got {len(input_data)}")
                    continue
            except ValueError:
                print("Error: Please enter valid numbers")
                continue
                
        elif choice == '4':
            print("Exiting interactive mode...")
            break
            
        else:
            print("Invalid choice. Please try again.")
            continue
        
        # Make prediction
        prediction = predict(model, input_data)
        
        print("\n" + "="*40)
        print("PREDICTION RESULT")
        print("="*40)
        print(f"Predicted class: '{prediction}'")
        
        if prediction == 'R':
            print("✓ The object is a ROCK")
        elif prediction == 'M':
            print("⚠️ The object is a MINE")
        else:
            print("Unknown prediction")
        print("="*40)

if __name__ == "__main__":
    # Run main prediction with sample data
    main()