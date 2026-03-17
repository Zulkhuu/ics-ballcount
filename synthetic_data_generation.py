import cv2
import numpy as np
import random
import math
import os

# Configuration
VIDEO_PATH = 'videos/IMG_2068.MOV'
OUTPUT_NAME = 'background.png'

# 1. Open the video file
cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print(f"Error: Could not open video {VIDEO_PATH}")
else:
    # 2. Read the very first frame (Frame 0)
    # Note: When you first open a video, the pointer is already at Frame 0
    ret, frame = cap.read()

    if ret:
        # 3. Save the frame to a file
        cv2.imwrite(OUTPUT_NAME, frame)
        print(f"Successfully saved Frame 0 as '{OUTPUT_NAME}'")
    else:
        print("Error: Could not read the first frame.")

    # 4. Release the video object
    cap.release()

# ==========================================
# 1. CONFIGURATION
# ==========================================
BG_PATH = 'background.png'
BALL_CROPS = {
    0: 'orange_ball.png',  # YOLO Class 0
    1: 'blue_ball.png',    # YOLO Class 1
}
OUTPUT_DIR = 'synthetic_dataset_final'
NUM_IMAGES = 1000           # Change this to 1000+ when you are ready for the final run
MAX_BALLS_PER_IMAGE = 4

MIN_DIAMETER = 280
MAX_DIAMETER = 320
MAX_STRETCH = 80           # Maximum pixels of motion blur

os.makedirs(f'{OUTPUT_DIR}/images', exist_ok=True)
os.makedirs(f'{OUTPUT_DIR}/labels', exist_ok=True)


# ==========================================
# 2. CORE FUNCTIONS
# ==========================================
def make_perfect_circle(img):
    """Acts as a cookie cutter to remove the square cardboard corners from the raw crops."""
    # Ensure image has an alpha channel (BGRA)
    if img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
        
    h, w = img.shape[:2]
    cx, cy = w // 2, h // 2
    
    # Radius is half the width, minus 2 pixels to safely shave off any edge cardboard
    radius = (min(w, h) // 2) - 12 
    
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask, (cx, cy), radius, 255, -1)
    
    # Anything outside the white circle instantly becomes 100% invisible
    img[:, :, 3] = mask
    return img

def apply_real_motion_blur(img, stretch, angle):
    """Smears the actual pixels of the image to physically simulate a camera shutter."""
    if stretch < 2:
        return img
        
    k_size = int(stretch)
    if k_size % 2 == 0: k_size += 1
        
    kernel = np.zeros((k_size, k_size))
    
    # Draw a line through the center of the kernel at our given angle
    cx, cy = k_size // 2, k_size // 2
    dx = int(math.cos(angle) * (k_size // 2))
    dy = int(math.sin(angle) * (k_size // 2))
    cv2.line(kernel, (cx - dx, cy - dy), (cx + dx, cy + dy), 1, thickness=1)
    
    kernel = kernel / np.sum(kernel)
    
    # Pad the original image with transparent pixels so the blur doesn't hit a hard wall
    pad = k_size
    padded_img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=[0, 0, 0, 0])
    
    blurred = cv2.filter2D(padded_img, -1, kernel)
    return blurred

def paste_with_alpha(canvas, overlay, x, y):
    """Safely pastes a transparent PNG onto the canvas, even if it hangs off the edge."""
    h, w = overlay.shape[:2]
    canvas_h, canvas_w = canvas.shape[:2]

    # Calculate what parts of the overlay fall within the canvas
    y1, y2 = max(0, int(y)), min(canvas_h, int(y + h))
    x1, x2 = max(0, int(x)), min(canvas_w, int(x + w))

    if y1 >= y2 or x1 >= x2:
        return canvas 

    y1_o, y2_o = max(0, int(-y)), max(0, int(-y)) + (y2 - y1)
    x1_o, x2_o = max(0, int(-x)), max(0, int(-x)) + (x2 - x1)

    overlay_crop = overlay[y1_o:y2_o, x1_o:x2_o]
    
    alpha = overlay_crop[:, :, 3] / 255.0
    alpha_inv = 1.0 - alpha

    for c in range(3):
        canvas[y1:y2, x1:x2, c] = (alpha * overlay_crop[:, :, c] + alpha_inv * canvas[y1:y2, x1:x2, c])
        
    return canvas


# ==========================================
# 3. INITIALIZATION
# ==========================================
print("Loading and cookie-cutting crops...")
loaded_crops = {}
for class_id, path in BALL_CROPS.items():
    if not os.path.exists(path):
        print(f"CRITICAL ERROR: Could not find {path}. Check your folder!")
        exit()
        
    raw_img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    loaded_crops[class_id] = make_perfect_circle(raw_img)

bg_img = cv2.imread(BG_PATH)
bg_h, bg_w = bg_img.shape[:2]

print(f"Generating {NUM_IMAGES} perfect synthetic images...")


# ==========================================
# 4. GENERATOR LOOP
# ==========================================
for i in range(NUM_IMAGES):
    canvas = bg_img.copy()
    yolo_labels = []
    placed_balls = [] 
    
    num_balls = random.randint(1, MAX_BALLS_PER_IMAGE)
    
    for _ in range(num_balls):
        class_id = random.choice(list(loaded_crops.keys()))
        ball_img = loaded_crops[class_id]
        
        valid_position = False
        attempts = 0
        
        while not valid_position and attempts < 50:
            attempts += 1
            diameter = random.randint(MIN_DIAMETER, MAX_DIAMETER)
            radius = diameter / 2.0
            
            # Pick a center point on the screen (allowing them to go near edges)
            cx = random.randint(int(radius), bg_w - int(radius))
            cy = random.randint(int(radius), bg_h - int(radius))
            
            # Collision Detection
            overlap = False
            for (p_cx, p_cy, p_radius) in placed_balls:
                if math.hypot(cx - p_cx, cy - p_cy) < (radius + p_radius + MAX_STRETCH):
                    overlap = True
                    break
            
            if not overlap:
                valid_position = True
                placed_balls.append((cx, cy, radius))
                
                # 1. Resize base crop
                ball_resized = cv2.resize(ball_img, (diameter, diameter))
                
                # 2. Apply Physics Smear
                stretch_amount = random.triangular(0, MAX_STRETCH, 15)
                angle = random.uniform(0, 2 * math.pi)
                blurred_ball = apply_real_motion_blur(ball_resized, stretch_amount, angle)
                
                # Calculate paste coordinates (offset by the padding added during blur)
                bh, bw = blurred_ball.shape[:2]
                paste_x = int(cx - (bw / 2))
                paste_y = int(cy - (bh / 2))
                
                # 3. Paste onto Canvas
                canvas = paste_with_alpha(canvas, blurred_ball, paste_x, paste_y)
                
                # 4. Dynamic Alpha Bounding Box Math
                alpha_channel = blurred_ball[:, :, 3]
                y_indices, x_indices = np.where(alpha_channel > 10) # 10/255 opacity threshold
                
                if len(x_indices) > 0:
                    # Find exact limits and clamp them to the screen boundaries
                    min_x = max(0, np.min(x_indices) + paste_x)
                    max_x = min(bg_w, np.max(x_indices) + paste_x)
                    min_y = max(0, np.min(y_indices) + paste_y)
                    max_y = min(bg_h, np.max(y_indices) + paste_y)
                    
                    # YOLO Format Conversion (Normalized)
                    box_w = max_x - min_x
                    box_h = max_y - min_y
                    box_cx = min_x + (box_w / 2.0)
                    box_cy = min_y + (box_h / 2.0)
                    
                    yolo_labels.append(f"{class_id} {box_cx/bg_w:.6f} {box_cy/bg_h:.6f} {box_w/bg_w:.6f} {box_h/bg_h:.6f}")

    # Save Image and Label
    filename_base = f"synth_final_{i:05d}"
    cv2.imwrite(f"{OUTPUT_DIR}/images/{filename_base}.jpg", canvas)
    with open(f"{OUTPUT_DIR}/labels/{filename_base}.txt", "w") as f:
        f.write("\n".join(yolo_labels))

print("SUCCESS: Your professional-grade YOLO dataset has been generated!")