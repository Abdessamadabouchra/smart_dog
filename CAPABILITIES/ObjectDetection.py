import torch
import cv2
import numpy as np
import sys
import os

# Add paths to your local YOLOv5 and MiDaS
sys.path.append('C:/Users/meedi/OneDrive/Desktop/SMART ROBOT/yolov5')
sys.path.append('C:/Users/meedi/OneDrive/Desktop/SMART ROBOT/MiDaS-2_1')

from models.experimental import attempt_load
from midas.midas_net import MidasNet
from midas.transforms import Resize, NormalizeImage, PrepareForNet

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ------------------- YOLOv5 Setup ------------------- #
def setup_object_detection():
    model = attempt_load('C:/Users/meedi/OneDrive/Desktop/SMART ROBOT/yolov5/yolov5s.pt')
    model.to(device)
    model.eval()
    print("✅ YOLOv5 loaded")
    return model

# ------------------- MiDaS Setup ------------------- #
def setup_depth_estimation():
    # Load MiDaS v2.1 model
    model = MidasNet(
        'C:/Users/meedi/OneDrive/Desktop/SMART ROBOT/MiDaS-2_1/midas_v21_384.pt',
        non_negative=True
    ).to(device)
    model.eval()

    # Define preprocessing transforms
    resize = Resize(
        384, 384,
        keep_aspect_ratio=True,
        ensure_multiple_of=32,
        resize_method="minimal"
    )
    normalize = NormalizeImage(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
    prepare = PrepareForNet()

    def midas_transform(image: np.ndarray):
        """Input: HxWx3 RGB image float32 [0,1], Output: 1x3xHxW torch tensor"""
        image = resize({"image": image})["image"]
        image = normalize({"image": image})["image"]
        image = prepare({"image": image})["image"]  # CHW
        tensor = torch.from_numpy(image).unsqueeze(0).float().to(device)
        return tensor

    print("✅ MiDaS v2.1 loaded")
    return model, midas_transform

# ------------------- Depth Estimation ------------------- #
def estimate_depth(frame, model, transform):
    # Convert BGR -> RGB float32 [0,1]
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    input_tensor = transform(img)

    with torch.no_grad():
        prediction = model(input_tensor)
        # Resize prediction to match original frame
        prediction = torch.nn.functional.interpolate(
            prediction,
            size=frame.shape[:2],
            mode="bicubic",
            align_corners=False
        ).squeeze()

        depth_map = prediction.cpu().numpy()
        depth_norm = cv2.normalize(depth_map, None, 0, 255, cv2.NORM_MINMAX)
        depth_vis = np.uint8(depth_norm)
        depth_color = cv2.applyColorMap(depth_vis, cv2.COLORMAP_MAGMA)
        return depth_color, depth_map

# ------------------- Combined Stream ------------------- #
def combined_vision_stream():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Cannot open camera")
        return

    object_model = setup_object_detection()
    depth_model, depth_transform = setup_depth_estimation()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # ---------- Object Detection ---------- #
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = object_model(rgb_frame)
        object_frame = np.squeeze(results.render())
        object_frame = cv2.cvtColor(object_frame, cv2.COLOR_RGB2BGR)

        # ---------- Depth Estimation ---------- #
        depth_frame, _ = estimate_depth(frame, depth_model, depth_transform)

        # ---------- Combine & Show ---------- #
        combined = np.hstack([object_frame, depth_frame])
        cv2.imshow('YOLOv5 + MiDaS Depth', combined)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# ------------------- Main ------------------- #
if __name__ == "__main__":
    combined_vision_stream()
