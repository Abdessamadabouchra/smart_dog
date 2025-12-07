import cv2

# Test camera connection
def test_camera(index=0):
    cap = cv2.VideoCapture(index)
    
    if not cap.isOpened():
        print(f"❌ Camera {index} failed to open")
        return False
    
    print(f"✅ Camera {index} is working")
    
    # Read a few frames to confirm
    for i in range(5):
        ret, frame = cap.read()
        if ret and frame is not None:
            print(f"Frame {i}: shape={frame.shape}")
        else:
            print(f"❌ Failed to read frame {i}")
    
    cap.release()
    return True

# Test different camera indices
if __name__ == "__main__":
    test_camera(0)