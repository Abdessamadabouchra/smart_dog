import sys
import time
import cv2
import torch
import numpy as np

# Paths
sys.path.append('C:/Users/meedi/OneDrive/Desktop/SMART ROBOT/yolov5')
sys.path.append('C:/Users/meedi/OneDrive/Desktop/SMART ROBOT/MiDaS-2_1')

from models.experimental import attempt_load
from utils.general import non_max_suppression, scale_boxes
from utils.augmentations import letterbox
from midas.midas_net import MidasNet
from midas.transforms import Resize, NormalizeImage, PrepareForNet

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ---------------- YOLOv5 ---------------- #
def setup_yolo():
    model = attempt_load('C:/Users/meedi/OneDrive/Desktop/SMART ROBOT/yolov5/yolov5s.pt')
    model.to(device).eval()
    if device.type == 'cuda':
        model.half()
    names = model.module.names if hasattr(model, 'module') else model.names
    stride = int(model.stride.max())
    return model, names, stride

def preprocess_yolo(frame, img_size, stride):
    img = letterbox(frame, img_size, stride=stride)[0]
    img = img[:, :, ::-1].transpose(2, 0, 1)
    img = np.ascontiguousarray(img)
    t = torch.from_numpy(img).to(device)
    t = t.half() if device.type == 'cuda' else t.float()
    t /= 255.0
    if t.ndimension() == 3:
        t = t.unsqueeze(0)
    return t

# ---------------- MiDaS v2.1 ---------------- #
def setup_midas():
    model = MidasNet(
        'C:/Users/meedi/OneDrive/Desktop/SMART ROBOT/MiDaS-2_1/midas_v21_384.pt',
        non_negative=True
    ).to(device).eval()
    resize = Resize(384, 384, keep_aspect_ratio=True, ensure_multiple_of=32, resize_method="minimal")
    normalize = NormalizeImage(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    prepare = PrepareForNet()

    def midas_transform(frame_bgr):
        img = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img = resize({"image": img})["image"]
        img = normalize({"image": img})["image"]
        img = prepare({"image": img})["image"]
        tensor = torch.from_numpy(img).unsqueeze(0).to(device).float()
        return tensor
    return model, midas_transform

def estimate_depth(frame, depth_model, depth_transform):
    inp = depth_transform(frame)
    with torch.no_grad():
        pred = depth_model(inp)
        pred = torch.nn.functional.interpolate(
            pred.unsqueeze(1),
            size=frame.shape[:2],
            mode='bicubic',
            align_corners=False
        ).squeeze()
    depth_map = pred.cpu().numpy()
    vis = cv2.normalize(depth_map, None, 0, 255, cv2.NORM_MINMAX)
    vis = np.uint8(vis)
    vis_color = cv2.applyColorMap(vis, cv2.COLORMAP_MAGMA)
    return vis_color, depth_map

def depth_at_box(depth_map, x1, y1, x2, y2):
    cx = int((x1 + x2) / 2)
    cy = int((y1 + y2) / 2)
    h, w = depth_map.shape
    cx = max(0, min(w - 1, cx))
    cy = max(0, min(h - 1, cy))
    return float(depth_map[cy, cx])

# ---------------- Robot Controller (Improved) ---------------- #
class RobotController:
    def __init__(self):
        self.mode = 'follow'          # follow | avoid | detect
        self.last_action = 'IDLE'
        self.offset_smooth = 0.0
        self.alpha = 0.4              # smoothing factor
        self.target_depth_follow = 0.55  # desired relative depth (adjust empirically)
        self.depth_smooth = 0.0

    def update_smooth(self, value, attr):
        old = getattr(self, attr)
        new = old * (1 - self.alpha) + value * self.alpha
        setattr(self, attr, new)
        return new

    def follow_person(self, frame_w, box, depth_value):
        x1, y1, x2, y2 = box
        cx = (x1 + x2) / 2
        offset = (cx - frame_w / 2) / (frame_w / 2)  # -1 .. 1
        offset = self.update_smooth(offset, 'offset_smooth')
        depth_value = self.update_smooth(depth_value, 'depth_smooth')

        # Steering
        if abs(offset) < 0.08:
            steer = 'STRAIGHT'
        elif offset < 0:
            steer = 'SLIGHT_LEFT' if offset > -0.35 else 'TURN_LEFT'
        else:
            steer = 'SLIGHT_RIGHT' if offset < 0.35 else 'TURN_RIGHT'

        # Forward / backward (relative depth control)
        # depth_value higher = usually farther (depends on model; adjust if inverted)
        if depth_value < self.target_depth_follow - 0.07:
            throttle = 'MOVE_FORWARD_FAST'
        elif depth_value < self.target_depth_follow - 0.02:
            throttle = 'MOVE_FORWARD_SLOW'
        elif depth_value > self.target_depth_follow + 0.08:
            throttle = 'STEP_BACK'
        else:
            throttle = 'HOLD_POSITION'

        action = f'{steer} | {throttle}'
        self.last_action = action
        print(f"[FOLLOW] offset={offset:.2f} depth={depth_value:.2f} action={action}")
        return action

    def avoid_obstacle(self, depth_map):
        # Sample three vertical slices: left/center/right
        h, w = depth_map.shape
        slice_w = w // 6
        left_region = depth_map[:, slice_w:2*slice_w]
        center_region = depth_map[:, 2*slice_w:4*slice_w]
        right_region = depth_map[:, 4*slice_w:5*slice_w]

        left_avg = float(np.mean(left_region))
        center_avg = float(np.mean(center_region))
        right_avg = float(np.mean(right_region))

        # Decide turn vs forward
        SAFE = 0.65            # tune
        CRITICAL = 0.35        # tune
        if center_avg < CRITICAL:
            # Immediate obstacle
            if left_avg > right_avg:
                action = 'HARD_LEFT'
            else:
                action = 'HARD_RIGHT'
        elif center_avg < SAFE:
            # Slow and steer towards deeper side
            if left_avg > right_avg + 0.05:
                action = 'TURN_LEFT'
            elif right_avg > left_avg + 0.05:
                action = 'TURN_RIGHT'
            else:
                action = 'FORWARD_SLOW'
        else:
            action = 'FORWARD_FAST'

        self.last_action = action
        print(f"[AVOID] L={left_avg:.2f} C={center_avg:.2f} R={right_avg:.2f} action={action}")
        return action

    def detect_only(self):
        self.last_action = 'IDLE'
        print("[DETECT] Monitoring only.")

# ---------------- Main Loop ---------------- #
def run(mode_choice='follow'):
    yolo_model, names, stride = setup_yolo()
    depth_model, depth_transform = setup_midas()
    controller = RobotController()
    controller.mode = mode_choice

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Camera open failed")
        return

    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1

        # YOLO inference
        try:
            inp = preprocess_yolo(frame, 640, stride)
            with torch.no_grad():
                pred = yolo_model(inp)[0]
            pred = non_max_suppression(pred, 0.35, 0.45)
            det = pred[0]
            person_boxes = []
            if det is not None and len(det):
                det[:, :4] = scale_boxes(inp.shape[2:], det[:, :4], frame.shape).round()
                for *xyxy, conf, cls in det:
                    x1, y1, x2, y2 = [int(v) for v in xyxy]
                    cls_i = int(cls)
                    label = f"{names[cls_i]} {conf:.2f}"
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
                    cv2.putText(frame, label, (x1, y1-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)
                    if names[cls_i] == 'person':
                        person_boxes.append((x1, y1, x2, y2))
        except Exception as e:
            print(f"Detection error: {e}")
            person_boxes = []

        # Depth
        depth_vis, depth_map = estimate_depth(frame, depth_model, depth_transform)

        # Control
        if controller.mode == 'follow' and person_boxes:
            box = max(person_boxes, key=lambda b: (b[2]-b[0])*(b[3]-b[1]))
            dval = depth_at_box(depth_map, *box)
            controller.follow_person(frame.shape[1], box, dval)
            cv2.putText(frame, f"D:{dval:.2f}", (box[0], box[3]+15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,200,255), 1)
        elif controller.mode == 'avoid':
            controller.avoid_obstacle(depth_map)
        else:
            controller.detect_only()

        # Overlay last action
        cv2.putText(frame, f"Action: {controller.last_action}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)

        combined = np.hstack([frame, depth_vis])
        cv2.imshow(f'Robot Vision [{controller.mode}] - Q quits', combined)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# ---------------- Entry ---------------- #
if __name__ == "__main__":
    print("Select mode:")
    print("1 = Follow person")
    print("2 = Avoid obstacles (depth only heuristic)")
    print("3 = Detect only")
    sel = input("Enter choice (1/2/3): ").strip()
    mode_map = {'1': 'follow', '2': 'avoid', '3': 'detect'}
    run(mode_map.get(sel, 'follow'))