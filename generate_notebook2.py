import nbformat as nbf

nb = nbf.v4.new_notebook()

cells = []

# Title and GPU Check
cells.append(nbf.v4.new_markdown_cell('# Nhận diện Mũ Bảo Hộ (Hard Hat Detection) với YOLOv8\n\nĐây là bài toán thực nghiệm thứ 2 trong nhóm bài toán Object Detection.\n\n## BƯỚC 1: KIỂM TRA GPU\nHãy đảm bảo bạn đã bật GPU (Runtime > Change runtime type > T4 GPU).'))
cells.append(nbf.v4.new_code_cell('''import torch
print(f"🔥 CUDA available: {torch.cuda.is_available()}")
print(f"💻 GPU Name: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No GPU'}")'''))

# Install YOLOv8
cells.append(nbf.v4.new_markdown_cell('## BƯỚC 2: CÀI ĐẶT THƯ VIỆN YOLOv8'))
cells.append(nbf.v4.new_code_cell('''!pip install ultralytics roboflow -q
import ultralytics
print(f"✅ Ultralytics version: {ultralytics.__version__}")

from ultralytics import YOLO
import os
import cv2
import random
import yaml
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Image, display'''))

# Download Dataset
cells.append(nbf.v4.new_markdown_cell('## BƯỚC 3: TẢI DATASET TỪ ROBOFLOW\nChúng ta sẽ sử dụng dataset Hard Hat Workers từ Roboflow Universe.\n**LƯU Ý:** Thay `YOUR_API_KEY_HERE` bằng API key của bạn.'))
cells.append(nbf.v4.new_code_cell('''from roboflow import Roboflow

API_KEY = "YOUR_API_KEY_HERE"

rf = Roboflow(api_key=API_KEY)
# Sử dụng một dataset phổ biến về nhận diện mũ bảo hộ trên Roboflow
project = rf.workspace("roboflow-universe-projects").project("hard-hat-universe")
dataset = project.version(19).download("yolov8")

print("✅ Dataset downloaded successfully!")
print(f"📁 Dataset location: {dataset.location}")'''))

# Dataset config
cells.append(nbf.v4.new_markdown_cell('## BƯỚC 4: KIỂM TRA CẤU TRÚC DATASET VÀ HIỂN THỊ ẢNH MẪU'))
cells.append(nbf.v4.new_code_cell('''yaml_path = f"{dataset.location}/data.yaml"
with open(yaml_path, 'r') as f:
    data_config = yaml.safe_load(f)

print(f"Number of classes: {data_config['nc']}")
print(f"Class names: {data_config['names']}")'''))

cells.append(nbf.v4.new_code_cell('''def format_label(class_id):
    classes = data_config['names']
    return classes[int(class_id)] if int(class_id) < len(classes) else f"Class {class_id}"

def visualize_sample(dataset_path, split='train', num_samples=4):
    img_dir = f"{dataset_path}/{split}/images"
    label_dir = f"{dataset_path}/{split}/labels"
    
    if not os.path.exists(img_dir):
        print(f"Thu mục {split} không tồn tại.")
        return
        
    images = os.listdir(img_dir)
    samples = random.sample(images, min(num_samples, len(images)))
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    axes = axes.ravel()
    
    for idx, img_name in enumerate(samples):
        img_path = os.path.join(img_dir, img_name)
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        
        label_name = img_name.replace('.jpg', '.txt').replace('.png', '.txt')
        label_path = os.path.join(label_dir, label_name)
        
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                labels = f.readlines()
            for label in labels:
                parts = label.strip().split()
                if len(parts) >= 5:
                    class_id, x_center, y_center, width, height = map(float, parts[:5])
                    x1 = int((x_center - width/2) * w)
                    y1 = int((y_center - height/2) * h)
                    x2 = int((x_center + width/2) * w)
                    y2 = int((y_center + height/2) * h)
                    
                    cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 0), 2)
                    cv2.putText(img, format_label(class_id), (x1, y1-10),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        
        axes[idx].imshow(img)
        axes[idx].axis('off')
        axes[idx].set_title(f'Sample {idx+1}')
    
    plt.tight_layout()
    plt.savefig('hardhat_samples.png', dpi=150)
    plt.show()

visualize_sample(dataset.location, 'train', 4)'''))

# Training
cells.append(nbf.v4.new_markdown_cell('## BƯỚC 5: HUẤN LUYỆN MÔ HÌNH'))
cells.append(nbf.v4.new_code_cell('''model = YOLO('yolov8n.pt')

results = model.train(
    data=f'{dataset.location}/data.yaml',
    epochs=50,
    imgsz=640,
    batch=16,
    name='hardhat_yolov8n',
    plots=True,
    device=0
)
print("🎉 Training completed!")'''))

# Evaluation
cells.append(nbf.v4.new_markdown_cell('## BƯỚC 6: XEM KẾT QUẢ VÀ ĐÁNH GIÁ (TEST SET)'))
cells.append(nbf.v4.new_code_cell('''results_path = 'runs/detect/hardhat_yolov8n'
display(Image(filename=f'{results_path}/results.png', width=1000))
display(Image(filename=f'{results_path}/confusion_matrix.png', width=600))'''))

cells.append(nbf.v4.new_code_cell('''metrics = model.val(data=f'{dataset.location}/data.yaml', split='test', imgsz=640, plots=True)
print(f"\\n📊 mAP50 trên TEST SET: {metrics.box.map50:.4f}")'''))

# Predict
cells.append(nbf.v4.new_markdown_cell('## BƯỚC 7: DỰ ĐOÁN TRÊN ẢNH THỰC TẾ'))
cells.append(nbf.v4.new_code_cell('''test_images = os.listdir(f'{dataset.location}/test/images')
samples = random.sample(test_images, min(4, len(test_images)))

fig, axes = plt.subplots(2, 2, figsize=(15, 12))
axes = axes.ravel()

for idx, img_name in enumerate(samples):
    img_path = f'{dataset.location}/test/images/{img_name}'
    res = model.predict(img_path, conf=0.5)[0]
    annotated_img = cv2.cvtColor(res.plot(), cv2.COLOR_BGR2RGB)
    
    axes[idx].imshow(annotated_img)
    axes[idx].axis('off')

plt.savefig('hardhat_predictions.png', dpi=150)
plt.show()'''))

nb['cells'] = cells

with open('HardHat_Detection_YOLOv8.ipynb', 'w', encoding='utf-8') as f:
    nbf.write(nb, f)
print("Generated HardHat_Detection_YOLOv8.ipynb successfully!")
