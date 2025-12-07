import cv2  # Import the OpenCV library for computer vision tasks

# Test camera connection
def test_camera(index=0):
    # Create a VideoCapture object for the camera at the given index (default is 0)
    cap = cv2.VideoCapture(index)
    
    # Check if the camera opened successfully
    if not cap.isOpened():
        print(f"❌ Camera {index} failed to open")  # Print error if camera can't be opened
        return False  # Return False to indicate failure
    
    print(f"✅ Camera {index} is working")  # Print success message
    
    # Try to read 5 frames from the camera to confirm it's working
    for i in range(5):
        ret, frame = cap.read()  # Read a frame from the camera
        if ret and frame is not None:
            print(f"Frame {i}: shape={frame.shape}")  # Print the shape of the frame if successful
        else:
            print(f"❌ Failed to read frame {i}")  # Print error if frame can't be read
    
    cap.release()  # Release the camera resource
    return True  # Return True to indicate success

def simple_stream():
    # Create a VideoCapture object for the default camera (index 0)
    cap = cv2.VideoCapture(0)
    # Set the width of the camera frame to 640 pixels
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    # Set the height of the camera frame to 480 pixels
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    # Start an infinite loop to continuously read frames from the camera
    while True:
        ret, frame = cap.read()  # Read a frame from the camera
        if not ret:
            break  # Exit the loop if frame can't be read
            
        cv2.imshow('Camera Stream', frame)  # Display the frame in a window named 'Camera Stream'
        
        # Wait for 1 millisecond for a key press; if 'q' is pressed, exit the loop
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()  # Release the camera resource
    cv2.destroyAllWindows()  # Close all OpenCV windows

# Main entry point of the script
if __name__ == "__main__":
    test_camera(0)  # Test the camera connection
    simple_stream()  # Start the live camera stream