import cv2
import os
from inference_sdk import InferenceHTTPClient, InferenceConfiguration

# Initialize the Roboflow Client
client = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key=os.environ.get("ROBOFLOW_API_KEY", "")
).configure(InferenceConfiguration(
    api_key_transport="header"
))

def test_stair_detection():
    print("Initializing camera...")
    cap = cv2.VideoCapture(0)
    
    ret, frame = cap.read()
    cap.release()
    
    if not ret:
        print("Failed to grab a frame from the webcam.")
        return
        
    image_path = "temp_stair_test.jpg"
    cv2.imwrite(image_path, frame)
    print("Captured frame. Sending to Roboflow Cloud API for segmentation...")
    
    try:
        # Run workflow
        result = client.run_workflow(
            workspace_name="mithun-tp",
            workflow_id="general-segmentation-api",
            images={
                "image": image_path
            },
            parameters={
                "classes": "stair"
            },
            use_cache=True
        )
        
        print("\n=== Roboflow Results ===")
        print(result)
        print("========================")
        
        if os.path.exists(image_path):
            os.remove(image_path)
            
    except Exception as e:
        print(f"Error calling Roboflow API: {e}")

if __name__ == "__main__":
    test_stair_detection()
