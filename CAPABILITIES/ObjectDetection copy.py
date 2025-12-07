import torch                     
import cv2                       
import numpy as np               
import sys                       

# Add local YOLOv5 repo to Python import path so we can import its modules
sys.path.append('C:/Users/meedi/OneDrive/Desktop/SMART ROBOT/yolov5')

# Import YOLOv5 helpers: model loader, NMS, scaling boxes, and letterbox resize
from models.experimental import attempt_load   # Loads YOLOv5 .pt models
from utils.general import non_max_suppression, scale_boxes  # Postprocessing helpers
from utils.augmentations import letterbox                  # Resize with padding for stride compatibility

# Select device: use GPU (cuda) if available, else CPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ------------------- YOLOv5 Setup ------------------- #
def setup_object_detection():
    """
    Load YOLOv5 model from local path and put it into eval mode on the selected device.
    """
    model = attempt_load('C:/Users/meedi/OneDrive/Desktop/SMART ROBOT/yolov5/yolov5s.pt', device=device)  # Load weights
    model.to(device)     # Move model to device (GPU/CPU)
    model.eval()         # Evaluation mode disables dropout/BN updates
    print("✅ YOLOv5 loaded")
    return model         # Return loaded model

# ------------------- Custom MiDaS Setup ------------------- #
def setup_custom_depth_estimation():
    """
    Load MiDaS v2.1 depth model locally and define a manual preprocessing transform.
    Returns (model, transform_fn). If load fails, returns (None, None).
    """
    try:
        # Add local MiDaS repo to Python import path
        sys.path.append('C:/Users/meedi/OneDrive/Desktop/SMART ROBOT/MiDaS-2_1')
        # Import MiDaS network class
        from midas.midas_net import MidasNet
        # Instantiate network with local weights (relative depth estimation)
        model = MidasNet(
            'C:/Users/meedi/OneDrive/Desktop/SMART ROBOT/MiDaS-2_1/midas_v21_384.pt',
            non_negative=True
        ).to(device)
        model.eval()  # Set to eval mode
    except Exception as e:
        # If anything fails (missing files, import error), log and disable depth
        print(f"❌ MiDaS loading failed: {e}")
        return None, None
    
    def custom_transform(frame):
        """
        Convert a BGR frame into a MiDaS-ready tensor:
        - BGR->RGB
        - Resize to 384x384
        - Normalize to [0,1]
        - Standardize by ImageNet mean/std
        - HWC->CHW
        - Add batch dimension
        """
        # Convert BGR (OpenCV default) to RGB
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # Resize to network input size (384x384). This distorts aspect ratio but is simple.
        img = cv2.resize(img, (384, 384))
        # Scale pixel values to [0,1]
        img = img.astype(np.float32) / 255.0
        # Normalize with ImageNet statistics (as MiDaS expects)
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        img = (img - mean) / std
        # Convert HWC -> CHW for PyTorch (channels-first)
        img = img.transpose(2, 0, 1)
        # Convert to tensor, add batch dimension, move to device, ensure float32
        tensor = torch.from_numpy(img).unsqueeze(0).float().to(device)
        return tensor  # Shape: (1, 3, 384, 384)
    
    print("✅ Custom MiDaS loaded")
    return model, custom_transform  # Return depth model and its transform

# ------------------- YOLOv5 Preprocessing ------------------- #
def preprocess_frame(frame, model, img_size=640):
    """
    Prepare a BGR frame for YOLOv5:
    - Letterbox resize to img_size keeping aspect ratio with padding
    - BGR->RGB
    - HWC->CHW
    - Convert to contiguous array
    - Convert to tensor on device, normalize to [0,1], add batch dimension
    """
    # Get model stride (like 32) to ensure padding is compatible
    stride = int(model.stride.max())
    # Letterbox resize returns (image, ratio, pad). We need the resized image.
    img = letterbox(frame, img_size, stride=stride)[0]
    # Convert to RGB and switch to channel-first CHW
    img = img[:, :, ::-1].transpose(2, 0, 1)
    # Make memory contiguous for efficient tensor conversion
    img = np.ascontiguousarray(img)
    # To tensor on device
    img = torch.from_numpy(img).to(device)
    # Normalize to 0..1 float
    img = img.float() / 255.0
    # Add batch dimension if missing -> (1, 3, H, W)
    img = img.unsqueeze(0)
    return img  # Preprocessed input tensor

# ------------------- YOLOv5 Postprocessing ------------------- #
def process_detections(pred, orig_img_shape, processed_img_shape):
    """
    Apply Non-Max Suppression (NMS) and scale predicted boxes
    back from the model input size to the original frame size.
    Returns a list of detections per image (we use batch=1).
    """
    # NMS removes overlapping boxes using confidence and IoU thresholds
    pred = non_max_suppression(pred, conf_thres=0.25, iou_thres=0.45, classes=None, agnostic=False)
    
    detections = []  # Accumulator for each image in the batch
    for i, det in enumerate(pred):  # Iterate predictions per image
        if det is not None and len(det):
            # Convert box coords from the processed tensor size back to original frame size
            det[:, :4] = scale_boxes(processed_img_shape[2:], det[:, :4], orig_img_shape).round()
            # Make coords integer for drawing
            det[:, :4] = det[:, :4].int()
            detections.append(det)  # Append per-image detections
    return detections  # List with one tensor for batch size 1

# ------------------- Draw Detections ------------------- #
def draw_detections(frame, detections, colors=None, names=None):
    """
    Draw boxes and labels on the frame for each detection.
    - colors: optional list of BGR tuples
    - names: class name list; uses default COCO names if not provided
    Returns (annotated_frame, count)
    """
    # Default color palette (repeats by class index)
    if colors is None:
        colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255)]
    
    # If no names passed, fallback to COCO 80 class labels in YOLOv5s
    if names is None:
        names = ['person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 
                 'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 
                 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 
                 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball', 
                 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket', 
                 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 
                 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 
                 'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 
                 'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 
                 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush']
    
    detection_count = 0  # Track number of drawn detections
    
    # Iterate over batch (we have 1 image), then rows in detection tensor
    for det in detections:
        if det is not None and len(det):
            for *xyxy, conf, cls in det:
                # Extract integer coordinates from tensor
                x1, y1, x2, y2 = map(int, xyxy)
                # Resolve class id and label string with confidence
                class_id = int(cls)
                label = f'{names[class_id]} {conf:.2f}'
                # Pick a color deterministically per class
                color = colors[class_id % len(colors)]
                # Draw rectangle around detection
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                # Compute label box size for background
                label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
                # Solid background behind text to improve readability
                cv2.rectangle(frame, (x1, y1 - label_size[1] - 10), (x1 + label_size[0], y1), color, -1)
                # Put white text over colored background
                cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                # Log detection summary to console
                detection_count += 1
                print(f"🔍 Detected: {names[class_id]} with confidence {conf:.2f} at [{x1}, {y1}, {x2}, {y2}]")
    # Return annotated frame and total detection count
    return frame, detection_count

# ------------------- Depth Estimation ------------------- #
def estimate_depth(frame, model, transform):
    """
    Run MiDaS depth on the input BGR frame using the provided transform.
    Returns a colored visualization and the raw depth map (float numpy).
    If model isn't available, returns black images.
    """
    if model is None or transform is None:
        # Depth disabled: return black images of same size
        return np.zeros_like(frame), np.zeros(frame.shape[:2])
    
    try:
        # Preprocess BGR frame into MiDaS input tensor
        input_tensor = transform(frame)
        # Disable gradients during inference
        with torch.no_grad():
            # Run the model -> shape (B, H, W) or (B,1,H,W) depending on network
            prediction = model(input_tensor)
            # Ensure single-channel and resize to original frame size for overlay
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1) if prediction.dim() == 3 else prediction,  # if (B,H,W) -> (B,1,H,W)
                size=frame.shape[:2],        # Target (H, W)
                mode="bicubic",              # Smooth upscale
                align_corners=False
            ).squeeze()  # Remove singleton dims -> (H, W)
        # To CPU numpy array for visualization
        depth_map = prediction.cpu().numpy()
        # Normalize depth to 0..255 for display (relative depth)
        depth_norm = cv2.normalize(depth_map, None, 0, 255, cv2.NORM_MINMAX)
        depth_vis = np.uint8(depth_norm)
        # Apply a colormap to make depth easier to interpret
        depth_color = cv2.applyColorMap(depth_vis, cv2.COLORMAP_MAGMA)
        return depth_color, depth_map  # Colored depth visualization and raw map
    except Exception as e:
        # On any error, log and return black outputs to keep the pipeline alive
        print(f"❌ Depth estimation error: {e}")
        return np.zeros_like(frame), np.zeros(frame.shape[:2])

# ------------------- Combined Stream ------------------- #
def combined_vision_stream():
    """
    Capture frames from camera, run YOLOv5 detection and MiDaS depth,
    draw overlays, and show side-by-side windows in real time.
    """
    cap = cv2.VideoCapture(0)  # Open default camera
    if not cap.isOpened():
        print("❌ Cannot open camera")
        return

    # Hint to camera driver to use 1280x720 (may be ignored by some webcams)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    # Load YOLOv5 and MiDaS models
    object_model = setup_object_detection()
    depth_model, depth_transform = setup_custom_depth_estimation()
    
    # Extract class names from YOLO model (supports DataParallel as well)
    names = object_model.module.names if hasattr(object_model, 'module') else object_model.names
    print(f"✅ YOLOv5 class names loaded: {len(names)} classes")
    print(f"✅ Model stride: {object_model.stride}")

    print("🚀 Starting combined vision stream...")
    print("👉 Make sure you're visible to the camera")
    print("👉 Press 'q' to quit")

    frame_count = 0  # Simple counter for logging
    
    while True:
        # Read a frame from the webcam
        ret, frame = cap.read()
        if not ret:
            print("❌ Failed to grab frame")
            break

        frame_count += 1              # Increment frame index
        original_frame = frame.copy() # Keep an unmodified copy for depth input
        
        print(f"\n📹 Frame {frame_count} - Processing...")

        # ---------- Object Detection ---------- #
        try:
            # Preprocess BGR frame to YOLO input tensor
            img_tensor = preprocess_frame(frame, object_model)
            print(f"✅ Preprocessed tensor shape: {img_tensor.shape}")
            # Run forward pass; YOLO returns list, first element is predictions
            with torch.no_grad():
                pred = object_model(img_tensor)[0]
                print(f"✅ Raw prediction shape: {pred.shape}")
            # Apply NMS and scale boxes back to original frame size
            detections = process_detections(pred, frame.shape, img_tensor.shape)
            # Draw boxes and labels on the original frame
            object_frame, detection_count = draw_detections(frame, detections, names=names)
            # Status message depending on number of detections
            if detection_count == 0:
                print("❌ No objects detected - try moving closer to the camera")
            else:
                print(f"✅ Successfully detected {detection_count} objects")
        except Exception as e:
            # If detection pipeline fails, log and keep original frame
            print(f"❌ Object detection error: {e}")
            import traceback
            traceback.print_exc()
            object_frame = frame.copy()

        # ---------- Depth Estimation ---------- #
        try:
            # Run MiDaS depth on the original (undrawn) frame
            depth_frame, _ = estimate_depth(original_frame, depth_model, depth_transform)
            print("✅ Depth estimation successful")
        except Exception as e:
            # If depth fails, fall back to black frame to keep UI responsive
            print(f"❌ Depth estimation error: {e}")
            depth_frame = np.zeros_like(original_frame)

        # ---------- Combine & Show ---------- #
        # Align heights for side-by-side display (if one side resizes differently)
        h1, w1 = object_frame.shape[:2]
        h2, w2 = depth_frame.shape[:2]
        if h1 != h2:
            depth_frame = cv2.resize(depth_frame, (w2, h1))
        # Concatenate horizontally: left=detections, right=depth
        combined = np.hstack([object_frame, depth_frame])
        # Titles on each half
        cv2.putText(combined, "YOLOv5 Object Detection", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(combined, "MiDaS Depth Estimation", (w1 + 10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        # Show window; press 'q' to quit
        cv2.imshow('YOLOv5 + MiDaS Depth - Press Q to quit', combined)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("👋 Exiting...")
            break

    # Release camera and close windows on exit
    cap.release()
    cv2.destroyAllWindows()

# ------------------- Alternative Simple Version ------------------- #
def simple_working_version():
    """
    Minimal YOLOv5-only example without MiDaS or letterbox intricacies.
    Uses a fixed 640x640 resize and rescales boxes back to original size.
    """
    cap = cv2.VideoCapture(0)  # Open webcam
    if not cap.isOpened():
        print("❌ Cannot open camera")
        return

    # Load YOLOv5 model directly (no helper)
    model = attempt_load('C:/Users/meedi/OneDrive/Desktop/SMART ROBOT/yolov5/yolov5s.pt', device=device)
    model.eval()  # Eval mode
    # Class names from model or DataParallel wrapper
    names = model.module.names if hasattr(model, 'module') else model.names
    
    print("🚀 Starting simple object detection...")
    print("👉 This should detect people in the camera feed")

    while True:
        ret, frame = cap.read()  # Grab a frame
        if not ret:
            break

        # Naive preprocessing: resize to 640x640 (distorts aspect ratio but simple)
        img = cv2.resize(frame, (640, 640))
        # BGR -> RGB and HWC -> CHW
        img = img[:, :, ::-1].transpose(2, 0, 1)
        # Ensure contiguous memory
        img = np.ascontiguousarray(img)
        # To tensor on device, normalize to [0,1], add batch
        img = torch.from_numpy(img).to(device)
        img = img.float() / 255.0
        img = img.unsqueeze(0)

        # Forward pass without gradients
        with torch.no_grad():
            pred = model(img)[0]
        
        # NMS on predictions
        pred = non_max_suppression(pred, 0.25, 0.45)
        
        # Draw each detection
        for det in pred:
            if det is not None and len(det):
                for *xyxy, conf, cls in det:
                    # Extract coords at 640x640 scale
                    x1, y1, x2, y2 = map(int, xyxy)
                    # Rescale coords back to the original frame size
                    x1 = int(x1 * frame.shape[1] / 640)
                    y1 = int(y1 * frame.shape[0] / 640)
                    x2 = int(x2 * frame.shape[1] / 640)
                    y2 = int(y2 * frame.shape[0] / 640)
                    # Build label string
                    label = f'{names[int(cls)]} {conf:.2f}'
                    # Draw rectangle and label text
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, label, (x1, y1-10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                    # Log detection to console
                    print(f"🔍 Detected: {names[int(cls)]} {conf:.2f}")

        # Show live annotated frame
        cv2.imshow('Simple Object Detection - Press Q to quit', frame)
        # Exit condition
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Cleanup resources
    cap.release()
    cv2.destroyAllWindows()

# ------------------- Entry Point ------------------- #
if __name__ == "__main__":
    """
    CLI menu: choose between combined YOLOv5+MiDaS view or simple YOLOv5-only view.
    """
    print("Choose mode:")
    print("1. Combined YOLOv5 + MiDaS")
    print("2. Simple Object Detection Only (Recommended for testing)")
    # Read user choice from stdin
    choice = input("Enter choice (1 or 2): ").strip()
    # Launch requested mode
    if choice == "1":
        combined_vision_stream()
    else:
        simple_working_version()