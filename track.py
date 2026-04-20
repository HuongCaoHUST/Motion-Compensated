import os
import json
from ultralytics import YOLO

def process_images(input_folder, output_json):
    # 1. Load model YOLO11n
    model = YOLO("yolo11n.pt")
    
    results_data = []
    
    # 2. Lấy danh sách ảnh trong folder
    image_files = [f for f in os.listdir(input_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    image_files.sort() # Đảm bảo thứ tự xử lý

    print(f"Đang xử lý {len(image_files)} ảnh từ thư mục: {input_folder}")

    for img_name in image_files:
        img_path = os.path.join(input_folder, img_name)
        
        # 3. Chạy tracking (sử dụng persist=True để duy trì ID qua các lần gọi nếu cần)
        # Ở đây chúng ta xử lý từng ảnh đơn lẻ trong folder
        results = model.track(source=img_path, persist=True, conf=0.25, iou=0.45)[0]
        
        frame_results = {
            "file_name": img_name,
            "detections": []
        }

        # Kiểm tra xem có boxes và ids không
        if results.boxes is not None and results.boxes.id is not None:
            boxes = results.boxes.xyxy.cpu().numpy()  # Tọa độ [x1, y1, x2, y2]
            ids = results.boxes.id.cpu().numpy().astype(int)
            confs = results.boxes.conf.cpu().numpy()
            classes = results.boxes.cls.cpu().numpy().astype(int)

            # 4. Giới hạn 20 ID mỗi ảnh (lấy 20 đối tượng đầu tiên)
            count = 0
            for i in range(len(ids)):
                if count >= 20:
                    break
                
                det = {
                    "track_id": int(ids[i]),
                    "class_id": int(classes[i]),
                    "class_name": model.names[int(classes[i])],
                    "bbox": [float(x) for x in boxes[i]],
                    "confidence": float(confs[i])
                }
                frame_results["detections"].append(det)
                count += 1

        results_data.append(frame_results)

    # 5. Lưu ra file JSON
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(results_data, f, ensure_ascii=False, indent=4)

    print(f"Hoàn thành! Kết quả đã được lưu tại: {output_json}")

if __name__ == "__main__":
    INPUT_DIR = "frames_sampled"
    OUTPUT_FILE = "detection_results.json"
    
    if not os.path.exists(INPUT_DIR):
        print(f"Lỗi: Thư mục {INPUT_DIR} không tồn tại.")
    else:
        process_images(INPUT_DIR, OUTPUT_FILE)