import cv2
import os

video_path = 'test_video_3.mp4'
output_folder = 'frames_sampled'
skip_interval = 1

if not os.path.exists(output_folder):
    os.makedirs(output_folder)

cap = cv2.VideoCapture(video_path)
frame_id = 0
saved_count = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    if saved_count == 1000: break
    if frame_id % skip_interval == 0:
        cv2.imwrite(f"{output_folder}/frame_{frame_id:06d}.jpg", frame)
        saved_count += 1
    
    frame_id += 1

cap.release()
print(f"Đã xong! Đã lưu {saved_count} ảnh từ tổng số {frame_id} frames.")