"""
Example usage of the Topic Classification API.
"""

import requests
import json

# API base URL
BASE_URL = "http://localhost:8000"


def check_health():
    """Check API health."""
    print("Checking API health...")
    response = requests.get(f"{BASE_URL}/health")
    print(f"Status: {response.status_code}")
    print(f"Response: {response.json()}")
    print()


def single_prediction():
    """Example of single text prediction."""
    print("Single Prediction Example:")
    print("-" * 40)
    
    text = "The basketball team won the championship game in overtime last night."
    
    response = requests.post(
        f"{BASE_URL}/predict",
        json={"text": text}
    )
    
    if response.status_code == 200:
        result = response.json()
        print(f"Text: {text}")
        print(f"Predicted Class: {result['predicted_class']}")
        print(f"Confidence: {result['confidence']:.4f}")
        print(f"Demo Mode: {result.get('demo_mode', False)}")
        print("\nClass Probabilities:")
        for class_name, prob in result['class_probabilities'].items():
            print(f"  {class_name}: {prob:.4f}")
    else:
        print(f"Error: {response.status_code}")
        print(response.json())
    
    print()


def batch_prediction():
    """Example of batch text prediction."""
    print("Batch Prediction Example:")
    print("-" * 40)
    
    texts = [
        "The president announced new trade agreements with European countries today.",
        "The basketball team won the championship game in overtime last night.",
        "Stock markets reached record highs as tech companies reported strong earnings.",
        "Scientists discovered a new species of dinosaur in Argentina."
    ]
    
    response = requests.post(
        f"{BASE_URL}/predict_batch",
        json={"texts": texts}
    )
    
    if response.status_code == 200:
        result = response.json()
        print(f"Total processed: {result['total_processed']}")
        print()
        
        for i, (text, prediction) in enumerate(zip(texts, result['predictions'])):
            print(f"Text {i+1}: {text[:60]}...")
            print(f"  Predicted: {prediction['predicted_class']} (confidence: {prediction['confidence']:.4f})")
            print()
    else:
        print(f"Error: {response.status_code}")
        print(response.json())
    
    print()


def model_info():
    """Get model information."""
    print("Model Information:")
    print("-" * 40)
    
    response = requests.get(f"{BASE_URL}/model/info")
    
    if response.status_code == 200:
        info = response.json()
        print(f"Model: {info['model_name']}")
        print(f"Variant: {info['model_variant']}")
        print(f"Number of classes: {info['num_classes']}")
        print(f"Classes: {list(info['classes'].values())}")
        print(f"Device: {info['device']}")
        print(f"Model loaded: {info['model_loaded']}")
    else:
        print(f"Error: {response.status_code}")
        print(response.json())
    
    print()


def error_handling_example():
    """Example of error handling."""
    print("Error Handling Example:")
    print("-" * 40)
    
    # Test with empty text
    print("Testing with empty text:")
    response = requests.post(
        f"{BASE_URL}/predict",
        json={"text": ""}
    )
    print(f"Status: {response.status_code}")
    print(f"Response: {response.json()}")
    print()
    
    # Test with text that's too long
    print("Testing with text that's too long:")
    long_text = "a" * 10001
    response = requests.post(
        f"{BASE_URL}/predict",
        json={"text": long_text}
    )
    print(f"Status: {response.status_code}")
    print(f"Response: {response.json()}")
    print()


def main():
    """Run all examples."""
    print("=" * 60)
    print("Topic Classification API - Example Usage")
    print("=" * 60)
    print()
    
    try:
        # Check health first
        check_health()
        
        # Get model info
        model_info()
        
        # Single prediction
        single_prediction()
        
        # Batch prediction
        batch_prediction()
        
        # Error handling
        error_handling_example()
        
        print("=" * 60)
        print("Examples completed successfully!")
        print("=" * 60)
        
    except requests.exceptions.ConnectionError:
        print("Error: Could not connect to the API.")
        print("Make sure the API is running on http://localhost:8000")
        print("Start the API with: uvicorn src.api.main:app --reload")
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()
