from flask import Flask, render_template, request, jsonify
import cv2
import numpy as np
import os
import uuid
import mediapipe as mp
import math

app = Flask(__name__)
UPLOAD_FOLDER = "static/uploads"
RESULT_FOLDER = "static/results"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

# Initialize MediaPipe Pose
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
pose = mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5, model_complexity=2)

# --- Landmark IDs for Spine Analysis ---
LANDMARK_IDS = {
    'LEFT_SHOULDER': 11,
    'RIGHT_SHOULDER': 12,
    'LEFT_HIP': 23,
    'RIGHT_HIP': 24,
}

def detect_spine_curve(image_path, output_path):
    """
    Detects spine curvature using MediaPipe Pose Estimation and vector/curve analysis.
    """
    try:
        image = cv2.imread(image_path)
        if image is None:
            return None, "Error: Image not found."

        h, w, _ = image.shape
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        results = pose.process(image_rgb)
        output_image = image.copy()

        status = "No person detected" # Default status if no person is found
        curvature_index = 0.0

        if results.pose_landmarks:
            landmarks = results.pose_landmarks.landmark

            # Draw the landmarks and connections on the output image
            mp_drawing.draw_landmarks(
                output_image,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2, circle_radius=2),
                connection_drawing_spec=mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2)
            )

            # Keypoints for the spine
            l_shldr = landmarks[LANDMARK_IDS['LEFT_SHOULDER']]
            r_shldr = landmarks[LANDMARK_IDS['RIGHT_SHOULDER']]
            l_hip = landmarks[LANDMARK_IDS['LEFT_HIP']]
            r_hip = landmarks[LANDMARK_IDS['RIGHT_HIP']]

            # Calculate midpoints and convert to pixel coordinates
            mid_shldr_x = int((l_shldr.x + r_shldr.x) / 2 * w)
            mid_shldr_y = int((l_shldr.y + r_shldr.y) / 2 * h)
            
            mid_hip_x = int((l_hip.x + r_hip.x) / 2 * w)
            mid_hip_y = int((l_hip.y + r_hip.y) / 2 * h)

            # Collect points for polynomial fitting (Spine Centerline)
            spine_points = [
                (mid_shldr_x, mid_shldr_y),
                (int((l_hip.x + r_hip.x) / 2 * w), int((l_hip.y + r_hip.y) / 2 * h))
            ]
            
            # Add more points along the torso if desired for finer curvature, e.g.,
            # mid_abdomen_y = int((l_hip.y + l_shldr.y) / 2 * h)
            # mid_abdomen_x = int(landmarks[mp_pose.PoseLandmark.LEFT_ABDOMEN].x * w + landmarks[mp_pose.PoseLandmark.RIGHT_ABDOMEN].x * w)/2 if you had abdomen landmarks
            # spine_points.insert(1, (mid_abdomen_x, mid_abdomen_y))
            # Need at least 3 points for a quadratic fit
            if len(spine_points) < 3:
                # Add a synthetic middle point for polynomial if only 2 keypoints available
                mid_x = int((mid_shldr_x + mid_hip_x) / 2)
                mid_y = int((mid_shldr_y + mid_hip_y) / 2)
                spine_points.insert(1, (mid_x, mid_y))

            pts_y = np.array([p[1] for p in spine_points])
            pts_x = np.array([p[0] for p in spine_points])
            
            # Sort points by Y-coordinate for consistent polynomial fitting
            sort_indices = np.argsort(pts_y)
            pts_y = pts_y[sort_indices]
            pts_x = pts_x[sort_indices]

            # Fit a quadratic polynomial: x = a*y^2 + b*y + c
            z = np.polyfit(pts_y, pts_x, 2) 
            poly_x = np.poly1d(z)
            
            # Calculate the Curvature Index (using the coefficient 'a')
            curvature_index = abs(z[0]) * 100000 
            
            # Draw smooth line (Curvature Visualization)
            min_y = min(pts_y)
            max_y = max(pts_y)
            y_range = np.linspace(min_y, max_y, 100)
            smooth_x = poly_x(y_range)

            # Draw the curve in yellow
            for i in range(1, len(y_range)):
                pt1 = (int(smooth_x[i - 1]), int(y_range[i - 1]))
                pt2 = (int(smooth_x[i]), int(y_range[i]))
                cv2.line(output_image, pt1, pt2, (0, 255, 255), 4) # Yellow color

            # Draw a straight line between shoulder and hip midpoints (green) as a reference
            cv2.line(output_image, (mid_shldr_x, mid_shldr_y), (mid_hip_x, mid_hip_y), (0, 255, 0), 3) # Green color

            # --- Classification ---
            if curvature_index > 5.0: # Threshold needs calibration
                status = f"Possible Scoliosis (Index: {curvature_index:.2f})"
            else:
                status = f"Normal Spine (Index: {curvature_index:.2f})"
        
        else:
            status = "No person detected. Ensure the full body is visible."
            
        cv2.imwrite(output_path, output_image)
        return output_path, status

    except Exception as e:
        print("Error in detection:", e)
        return None, f"Detection error: {str(e)}"

# --- Flask Routes Remain the Same ---

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        file = request.files.get("file")
        if not file:
            return jsonify({"result": "", "status": "No file uploaded"}), 400

        file_id = str(uuid.uuid4())
        file_ext = os.path.splitext(file.filename)[1]
        if file_ext.lower() not in ('.jpg', '.jpeg', '.png'):
            file_ext = '.jpg'
            
        input_path = os.path.join(UPLOAD_FOLDER, file_id + file_ext)
        output_path = os.path.join(RESULT_FOLDER, file_id + "_result.jpg")
        file.save(input_path)

        result_path, status = detect_spine_curve(input_path, output_path)
        
        os.remove(input_path) 
        
        if result_path is None:
            return jsonify({"result": "", "status": status}), 200

        return jsonify({"result": result_path.replace("\\", "/"), "status": status}) 

    except Exception as e:
        print("Backend Error:", e)
        return jsonify({"result": "", "status": "Internal server error"}), 500


if __name__ == "__main__":
    app.run(debug=True)