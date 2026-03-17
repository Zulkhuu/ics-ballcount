import sys
import cv2
import numpy as np
import time # --- NEW: Needed to calculate our framerate
from PySide6.QtWidgets import (QApplication, QMainWindow, QLabel, QVBoxLayout, 
                               QWidget, QPushButton, QFileDialog, QSlider, QHBoxLayout)
from PySide6.QtCore import QThread, Signal, Qt
from PySide6.QtGui import QImage, QPixmap
from ultralytics import YOLO

# ---------------------------------------------------------
# 1. The Background Worker Thread
# ---------------------------------------------------------
class YoloVideoThread(QThread):
    frame_update_signal = Signal(QImage)
    count_update_signal = Signal(int)
    model_loaded_signal = Signal() 
    # --- NEW: A signal to send the FPS integer to the GUI
    fps_update_signal = Signal(int) 

    def __init__(self):
        super().__init__()
        self.running = True
        self.video_path = None
        self.new_video_pending = False
        
        self.line_y_percent = 0.5 
        self.total_count = 0
        self.track_history = {}

    def set_video(self, path):
        self.video_path = path
        self.new_video_pending = True 
        self.total_count = 0
        self.track_history.clear()
        self.count_update_signal.emit(self.total_count)

    def set_line_position(self, percent):
        self.line_y_percent = percent / 100.0

    def run(self):
        print("Loading AI Model into GPU...")
        model = YOLO('./runs/detect/train/weights/best.engine', task='detect')
        sharpen_kernel = np.array([[-1, -1, -1], [-1,  9, -1], [-1, -1, -1]])
        print("Model loaded. Waiting for video...")
        
        self.model_loaded_signal.emit() 

        while self.running:
            if self.video_path is None:
                self.msleep(100) 
                continue

            cap = cv2.VideoCapture(self.video_path)
            self.new_video_pending = False 
            
            RESIZE_FACTOR = 0.5
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) * RESIZE_FACTOR)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) * RESIZE_FACTOR)

            # --- NEW: Variables for smoothing out the FPS display
            prev_time = time.time()
            smoothed_fps = 0.0

            while self.running and not self.new_video_pending and cap.isOpened():
                success, frame = cap.read()
                if not success:
                    break 

                line_y = int(height * self.line_y_percent)

                frame = cv2.resize(frame, (width, height))
                sharpened = cv2.filter2D(frame, -1, sharpen_kernel)
                processed_frame = cv2.GaussianBlur(sharpened, (3, 3), 0)

                results = model.track(processed_frame, persist=True, tracker="bytetrack.yaml", 
                                      conf=0.15, verbose=False, device=0, imgsz=640)

                if results[0].boxes is not None and results[0].boxes.id is not None:
                    boxes = results[0].boxes.xyxy.int().cpu().tolist()
                    track_ids = results[0].boxes.id.int().cpu().tolist()

                    for box, track_id in zip(boxes, track_ids):
                        x1, y1, x2, y2 = box
                        cy = (y1 + y2) // 2

                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                        if track_id in self.track_history:
                            prev_y = self.track_history[track_id]
                            if prev_y < line_y and cy >= line_y:
                                self.total_count += 1
                                self.count_update_signal.emit(self.total_count)
                        
                        self.track_history[track_id] = cy

                cv2.line(frame, (0, line_y), (width, line_y), (255, 0, 0), 3)

                rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb_image.shape
                bytes_per_line = ch * w
                qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
                self.frame_update_signal.emit(qt_image)

                # --- NEW: FPS Calculation & Smoothing Logic ---
                curr_time = time.time()
                loop_time = curr_time - prev_time
                prev_time = curr_time
                
                # Avoid division by zero on insanely fast frames
                current_fps = 1.0 / loop_time if loop_time > 0 else 0 
                
                # Blend 90% of the old FPS with 10% of the new FPS for a stable reading
                smoothed_fps = (smoothed_fps * 0.9) + (current_fps * 0.1) 
                
                self.fps_update_signal.emit(int(smoothed_fps))
                # ----------------------------------------------

            cap.release()

    def stop(self):
        self.running = False
        self.wait() 

# ---------------------------------------------------------
# 2. The Main GUI Application
# ---------------------------------------------------------
class TrackingApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("YOLO Real-Time Tracker")
        self.resize(1000, 750)

        main_widget = QWidget()
        layout = QVBoxLayout(main_widget)

        # --- NEW: We put the Count and FPS labels side-by-side using an HBox
        stats_layout = QHBoxLayout()
        
        self.count_label = QLabel("Total Count: 0")
        self.count_label.setStyleSheet("font-size: 24px; font-weight: bold; color: blue;")
        
        self.fps_label = QLabel("FPS: 0")
        self.fps_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.fps_label.setStyleSheet("font-size: 24px; font-weight: bold; color: green;")
        
        stats_layout.addWidget(self.count_label)
        stats_layout.addWidget(self.fps_label)
        # --------------------------------------------------------------------

        self.video_label = QLabel("Loading AI Model into GPU... Please wait.")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setStyleSheet("background-color: black; color: yellow; font-size: 18px;")

        self.select_btn = QPushButton("Select Video File")
        self.select_btn.setStyleSheet("font-size: 16px; padding: 10px;")
        self.select_btn.setEnabled(False) 
        self.select_btn.clicked.connect(self.open_file_dialog)

        slider_layout = QHBoxLayout()
        self.slider_label = QLabel("Line Position: 50%")
        self.slider_label.setStyleSheet("font-size: 16px; font-weight: bold;")
        
        self.line_slider = QSlider(Qt.Horizontal)
        self.line_slider.setRange(10, 90) 
        self.line_slider.setValue(50)     
        self.line_slider.valueChanged.connect(self.on_slider_change)
        
        slider_layout.addWidget(self.slider_label)
        slider_layout.addWidget(self.line_slider)

        self.stop_btn = QPushButton("Stop Tracker & Exit")
        self.stop_btn.setStyleSheet("font-size: 16px; padding: 10px;")
        self.stop_btn.clicked.connect(self.close_app)

        layout.addWidget(self.select_btn)
        layout.addLayout(stats_layout) # --- NEW: Added the stats row layout here
        layout.addWidget(self.video_label, stretch=1) 
        layout.addLayout(slider_layout) 
        layout.addWidget(self.stop_btn)
        
        self.setCentralWidget(main_widget)

        self.thread = YoloVideoThread()
        self.thread.frame_update_signal.connect(self.update_image)
        self.thread.count_update_signal.connect(self.update_count)
        self.thread.model_loaded_signal.connect(self.on_model_loaded) 
        
        # --- NEW: Connect the FPS signal from the thread to the GUI
        self.thread.fps_update_signal.connect(self.update_fps) 
        
        self.thread.start()

    def on_model_loaded(self):
        self.video_label.setStyleSheet("background-color: black; color: white; font-size: 18px;")
        self.video_label.setText("Model Ready! Please select a video to start tracking.")
        self.select_btn.setEnabled(True) 

    def open_file_dialog(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select Video for Tracking", "", "Video Files (*.mp4 *.avi *.MOV *.mkv);;All Files (*)"
        )
        if file_path:
            self.thread.set_video(file_path)
            self.thread.set_line_position(self.line_slider.value())

    def on_slider_change(self, value):
        self.slider_label.setText(f"Line Position: {value}%")
        self.thread.set_line_position(value)

    def update_image(self, qt_image):
        scaled_pixmap = QPixmap.fromImage(qt_image).scaled(
            self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.video_label.setPixmap(scaled_pixmap)

    def update_count(self, count):
        self.count_label.setText(f"Total Count: {count}")

    # --- NEW: Update the FPS label on the screen
    def update_fps(self, fps):
        self.fps_label.setText(f"FPS: {fps}")

    def close_app(self):
        self.thread.stop()
        self.close()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = TrackingApp()
    window.show()
    sys.exit(app.exec())