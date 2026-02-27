import nbformat as nbf

nb = nbf.v4.new_notebook()

cells = []

# Title and GPU Check
cells.append(nbf.v4.new_markdown_cell('# Nhận diện người đi bộ (Pedestrian Detection) với YOLOv8\n\n## BƯỚC 1: KIỂM TRA GPU\nHuấn luyện YOLOv8 yêu cầu sử dụng GPU. Hãy đảm bảo bạn đã bật GPU trên Google Colab (Runtime > Change runtime type > T4 GPU).'))
cells.append(nbf.v4.new_code_cell('''# Cell 1: Kiểm tra GPU
import torch
print(f"🔥 CUDA available: {torch.cuda.is_available()}")
print(f"💻 GPU Name: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No GPU'}")
print(f"🎮 GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB" if torch.cuda.is_available() else "")'''))

# Install YOLOv8
cells.append(nbf.v4.new_markdown_cell('## BƯỚC 2: CÀI ĐẶT THƯ VIỆN\nCài đặt Ultralytics YOLOv8 và kiểm tra phiên bản.'))
cells.append(nbf.v4.new_code_cell('''# Cell 2: Cài đặt YOLOv8
!pip install ultralytics -q

# Kiểm tra version
import ultralytics
print(f"✅ Ultralytics version: {ultralytics.__version__}")

# Import các thư viện cần thiết
from ultralytics import YOLO
import os
from IPython.display import Image, display
import matplotlib.pyplot as plt
import cv2
import numpy as np
import random
import yaml'''))

# Download Dataset
cells.append(nbf.v4.new_markdown_cell('## BƯỚC 3: TẢI DATASET TỪ ROBOFLOW\nDataset: Crosswalk Pedestrian. **Yêu cầu:** Hãy thay `YOUR_API_KEY_HERE` bằng API key của bạn từ Roboflow.'))
cells.append(nbf.v4.new_code_cell('''# Cell 3: Tải dataset từ Roboflow
!pip install roboflow -q

from roboflow import Roboflow

# THAY BẰNG API KEY CỦA BẠN (Ví dụ: "abc123xyz")
API_KEY = "YOUR_API_KEY_HERE"

rf = Roboflow(api_key=API_KEY)
project = rf.workspace("crosswalkpedestrian").project("crosswalk-pedestrian-7e9r3")
dataset = project.version(1).download("yolov8")

print("✅ Dataset downloaded successfully!")
print(f"📁 Dataset location: {dataset.location}")'''))

# Analyze Dataset
cells.append(nbf.v4.new_markdown_cell('## BƯỚC 4: PHÂN TÍCH DATASET\nKiểm tra số lượng ảnh, cấu trúc thư mục, và phân bố kích thước vật thể.'))
cells.append(nbf.v4.new_code_cell('''# Cell 4: Kiểm tra cấu trúc thư mục
!ls -R {dataset.location} | head -n 20

# Đọc file data.yaml
yaml_path = f"{dataset.location}/data.yaml"
with open(yaml_path, 'r') as f:
    data_config = yaml.safe_load(f)

print("\\n📋 Dataset Configuration:")
print(f"   - Train images: {data_config.get('train', 'N/A')}")
print(f"   - Val images: {data_config.get('val', 'N/A')}")
print(f"   - Test images: {data_config.get('test', 'N/A')}")
print(f"   - Number of classes: {data_config['nc']}")
print(f"   - Class names: {data_config['names']}")'''))

cells.append(nbf.v4.new_code_cell('''# Cell 5: Đếm số lượng ảnh trong mỗi split
dataset_path = dataset.location

splits = ['train', 'valid', 'test']
for split in splits:
    img_path = f"{dataset_path}/{split}/images"
    if os.path.exists(img_path):
        count = len(os.listdir(img_path))
        print(f"📊 {split.capitalize()}: {count} images")
    else:
        print(f"⚠️ {split.capitalize()}: Folder not found")'''))

cells.append(nbf.v4.new_code_cell('''# Cell 6: Hiển thị mẫu có annotation từ Train split
def visualize_sample(dataset_path, split='train', num_samples=4):
    img_dir = f"{dataset_path}/{split}/images"
    label_dir = f"{dataset_path}/{split}/labels"
    
    images = os.listdir(img_dir)
    samples = random.sample(images, min(num_samples, len(images)))
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    axes = axes.ravel()
    
    for idx, img_name in enumerate(samples):
        # Đọc ảnh
        img_path = os.path.join(img_dir, img_name)
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        
        # Đọc label
        label_name = img_name.replace('.jpg', '.txt').replace('.png', '.txt')
        label_path = os.path.join(label_dir, label_name)
        
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                labels = f.readlines()
            
            # Vẽ bounding boxes
            for label in labels:
                parts = label.strip().split()
                if len(parts) >= 5:
                    class_id, x_center, y_center, width, height = map(float, parts[:5])
                    
                    # Convert YOLO format to pixel coordinates
                    x1 = int((x_center - width/2) * w)
                    y1 = int((y_center - height/2) * h)
                    x2 = int((x_center + width/2) * w)
                    y2 = int((y_center + height/2) * h)
                    
                    # Draw rectangle
                    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(img, f'Class {int(class_id)}', (x1, y1-10),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        axes[idx].imshow(img)
        axes[idx].axis('off')
        axes[idx].set_title(f'Sample {idx+1}')
    
    plt.tight_layout()
    plt.savefig('dataset_samples.png', dpi=150, bbox_inches='tight')
    plt.show()

# Gọi hàm
visualize_sample(dataset.location, 'train', 4)'''))

cells.append(nbf.v4.new_code_cell('''# Cell 7: Phân tích phân bố kích thước bounding boxes
def analyze_bbox_sizes(dataset_path, split='train'):
    label_dir = f"{dataset_path}/{split}/labels"
    
    widths, heights, areas = [], [], []
    
    for label_file in os.listdir(label_dir):
        label_path = os.path.join(label_dir, label_file)
        with open(label_path, 'r') as f:
            for line in f.readlines():
                parts = line.strip().split()
                if len(parts) >= 5:
                    _, _, _, w, h = map(float, parts[:5])
                    widths.append(w)
                    heights.append(h)
                    areas.append(w * h)
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    axes[0].hist(widths, bins=50, color='skyblue', edgecolor='black')
    axes[0].set_title('BBox Width')
    axes[1].hist(heights, bins=50, color='lightcoral', edgecolor='black')
    axes[1].set_title('BBox Height')
    axes[2].hist(areas, bins=50, color='lightgreen', edgecolor='black')
    axes[2].set_title('BBox Area')
    plt.savefig('bbox_distribution.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    small = sum(1 for a in areas if a < 0.01)
    medium = sum(1 for a in areas if 0.01 <= a < 0.04)
    large = sum(1 for a in areas if a >= 0.04)
    
    print(f"\\n📏 Size Categories (COCO standard):")
    print(f"   Small (<0.01): {small} ({small/len(areas)*100:.1f}%)")
    print(f"   Medium (0.01-0.04): {medium} ({medium/len(areas)*100:.1f}%)")
    print(f"   Large (>0.04): {large} ({large/len(areas)*100:.1f}%)")

analyze_bbox_sizes(dataset.location, 'train')'''))

# Training
cells.append(nbf.v4.new_markdown_cell('## BƯỚC 5: HUẤN LUYỆN MÔ HÌNH\nTải pre-trained model và bắt đầu training.'))
cells.append(nbf.v4.new_code_cell('''# Cell 8: Tải YOLOv8 nano pre-trained model
model = YOLO('yolov8n.pt')
print("✅ Model loaded successfully!")'''))

cells.append(nbf.v4.new_code_cell('''# Cell 9: HUẤN LUYỆN MÔ HÌNH
# LƯU Ý: Quá trình này có thể kéo dài 30-60 phút tùy vào số lượng epochs
results = model.train(
    data=f'{dataset.location}/data.yaml',
    epochs=50,                             
    imgsz=640,                             
    batch=16,                              
    name='pedestrian_yolov8n_exp1',        
    project='pedestrian_detection',        
    patience=10,                           
    save=True,                             
    plots=True,                            
    device=0
)
print("🎉 Training completed!")'''))

# Evaluation
cells.append(nbf.v4.new_markdown_cell('## BƯỚC 6: PHÂN TÍCH KẾT QUẢ TRAINING\nXem các biểu đồ Loss, Confusion Matrix, và Precision-Recall Curve.'))
cells.append(nbf.v4.new_code_cell('''# Cell 10: Hiển thị biểu đồ Loss (Results Plot)
results_path = 'pedestrian_detection/pedestrian_yolov8n_exp1'
display(Image(filename=f'{results_path}/results.png', width=1000))'''))

cells.append(nbf.v4.new_code_cell('''# Cell 11: Confusion Matrix
display(Image(filename=f'{results_path}/confusion_matrix.png', width=600))'''))

cells.append(nbf.v4.new_code_cell('''# Cell 12: PR Curve và F1 Curve
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
display(Image(filename=f'{results_path}/PR_curve.png'))
display(Image(filename=f'{results_path}/F1_curve.png'))'''))

cells.append(nbf.v4.new_code_cell('''# Cell 13: Xem ảnh training batch (có data augmentation)
display(Image(filename=f'{results_path}/train_batch0.png', width=800))'''))

# Metrics and FPS
cells.append(nbf.v4.new_markdown_cell('## BƯỚC 7: VALIDATION TRÊN TẬP TEST VÀ TÍNH FPS'))
cells.append(nbf.v4.new_code_cell('''# Cell 14: Đánh giá mAP, Precision, Recall trên test set
model = YOLO(f'{results_path}/weights/best.pt')  # Load best model

metrics = model.val(
    data=f'{dataset.location}/data.yaml',
    split='test',
    imgsz=640,
    batch=16,
    plots=True
)
print(f"\\n📊 EVALUATION METRICS ON TEST SET")
print(f"   mAP50       : {metrics.box.map50:.4f}")
print(f"   mAP50-95    : {metrics.box.map:.4f}")
print(f"   Precision   : {metrics.box.mp:.4f}")
print(f"   Recall      : {metrics.box.mr:.4f}")'''))

cells.append(nbf.v4.new_code_cell('''# Cell 15: Đo FPS (Tốc độ xử lý realtime)
import time
test_img = f'{dataset.location}/test/images/{os.listdir(f"{dataset.location}/test/images")[0]}'

# Warmup
for _ in range(10): _ = model.predict(test_img, verbose=False)

# Đo thực tế
times = []
for _ in range(100):
    start = time.time()
    _ = model.predict(test_img, verbose=False)
    times.append(time.time() - start)

avg_time = np.mean(times)
fps = 1 / avg_time
print(f"⚡ INFERENCE SPEED")
print(f"   FPS: {fps:.2f} ({(avg_time*1000):.2f} ms/image)")'''))

# Predict on test
cells.append(nbf.v4.new_markdown_cell('## BƯỚC 8: TEST VỚI ẢNH THỰC TẾ'))
cells.append(nbf.v4.new_code_cell('''# Cell 16: Predict 6 ảnh ngẫu nhiên
test_images = os.listdir(f'{dataset.location}/test/images')
samples = random.sample(test_images, min(6, len(test_images)))

fig, axes = plt.subplots(2, 3, figsize=(18, 12))
axes = axes.ravel()

for idx, img_name in enumerate(samples):
    img_path = f'{dataset.location}/test/images/{img_name}'
    res = model.predict(img_path, conf=0.5, iou=0.7)
    annotated_img = cv2.cvtColor(res[0].plot(), cv2.COLOR_BGR2RGB)
    
    axes[idx].imshow(annotated_img)
    axes[idx].axis('off')
    axes[idx].set_title(f'Test Sample {idx+1}')

plt.savefig('test_predictions.png', dpi=150, bbox_inches='tight')
plt.show()'''))

# Download
cells.append(nbf.v4.new_markdown_cell('## BƯỚC 9: LƯU KẾT QUẢ VỀ MÁY\nTải các biểu đồ và checkpoints (weights) để lưu trữ và viết báo cáo.'))
cells.append(nbf.v4.new_code_cell('''# Cell 17: Nén và download folder results (chỉ chạy trên Colab)
try:
    from google.colab import files
    !zip -r pedestrian_detection.zip pedestrian_detection/
    files.download('pedestrian_detection.zip')
    
    files.download('dataset_samples.png')
    files.download('bbox_distribution.png')
    files.download('test_predictions.png')
    print("✅ Đã khởi chạy quá trình tải file.")
except ImportError:
    print("Đoạn code chỉ hoạt động trên môi trường Google Colab.")'''))

nb['cells'] = cells

with open('Pedestrian_Detection_YOLOv8.ipynb', 'w', encoding='utf-8') as f:
    nbf.write(nb, f)
print("Generated Pedestrian_Detection_YOLOv8.ipynb successfully!")
