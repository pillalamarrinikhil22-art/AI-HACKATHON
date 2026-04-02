import torch
from torchvision import models, transforms
from PIL import Image
import numpy as np
import cv2

model = models.segmentation.deeplabv3_resnet101(pretrained=True)
model.eval()

transform = transforms.Compose([
    transforms.Resize((256, 256)),  # 🔥 smaller = faster
    transforms.ToTensor(),
])


def process_segmentation(label_map):
    h, w = label_map.shape

    segmentation = np.zeros((h, w, 3), dtype=np.uint8)
    cost_map = np.ones((h, w), dtype=np.float32) * 10

    for i in range(h):
        for j in range(w):
            label = label_map[i, j]

            # 🌳 Trees → GREEN
            if label in [8, 17]:
                segmentation[i, j] = [0, 255, 0]
                cost_map[i, j] = 100

            # 🏜 Desert → BROWN
            elif label == 0:
                segmentation[i, j] = [139, 69, 19]
                cost_map[i, j] = 3

            # 🛣 Road → GRAY
            elif label in [2, 7]:
                segmentation[i, j] = [128, 128, 128]
                cost_map[i, j] = 1

            # 🪨 Rocks → LIGHT BROWN
            elif label in [3, 4]:
                segmentation[i, j] = [210, 180, 140]
                cost_map[i, j] = 6

            else:
                segmentation[i, j] = [50, 50, 50]
                cost_map[i, j] = 8

    return segmentation, cost_map


def draw_path(segmentation, cost_map):
    h, w = cost_map.shape
    x = w // 2

    points = []

    for y in range(h - 1, 0, -5):
        window = cost_map[y, max(0, x - 20):min(w, x + 20)]
        min_idx = np.argmin(window)
        x = max(0, x - 20) + min_idx

        points.append((x, y))

    # 🔥 DRAW LINE INSTEAD OF DOTS
    for i in range(1, len(points)):
        cv2.line(segmentation, points[i-1], points[i], (255, 0, 0), 3)

    return segmentation


# 🔥 FOR IMAGE UPLOAD
def predict_image(input_path, filename):
    image = Image.open(input_path).convert("RGB")
    input_tensor = transform(image).unsqueeze(0)

    with torch.no_grad():
        output = model(input_tensor)['out'][0]

    label_map = output.argmax(0).byte().cpu().numpy()

    segmentation, cost_map = process_segmentation(label_map)
    segmentation = draw_path(segmentation, cost_map)

    # Resize back to original
    original = cv2.imread(input_path)
    segmentation = cv2.resize(segmentation, (original.shape[1], original.shape[0]))

    output_path = f"outputs/{filename}"
    cv2.imwrite(output_path, segmentation)

    return filename


# 🔥 FOR LIVE CAMERA (FAST)
def predict_frame(frame):
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(image)

    input_tensor = transform(image).unsqueeze(0)

    with torch.no_grad():
        output = model(input_tensor)['out'][0]

    label_map = output.argmax(0).byte().cpu().numpy()

    segmentation, cost_map = process_segmentation(label_map)
    segmentation = draw_path(segmentation, cost_map)

    segmentation = cv2.resize(segmentation, (frame.shape[1], frame.shape[0]))

    return segmentation

