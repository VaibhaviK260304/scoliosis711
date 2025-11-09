from flask import Flask, render_template, request, jsonify
import cv2
import numpy as np
import os
import uuid

app = Flask(__name__)
UPLOAD_FOLDER = "static/uploads"
RESULT_FOLDER = "static/results"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)


def detect_spine_curve(image_path, output_path):
    try:
        image = cv2.imread(image_path)
        if image is None:
            return None, "Error: Image not found."

        h, w, _ = image.shape
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        # --- Step 1: Preprocess for better contrast ---
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)

        # --- Step 2: Adaptive skin detection ---
        lower_skin = np.array([0, 15, 40], dtype=np.uint8)
        upper_skin = np.array([35, 255, 255], dtype=np.uint8)
        mask = cv2.inRange(hsv, lower_skin, upper_skin)

        # Smooth & refine mask
        mask = cv2.medianBlur(mask, 7)
        mask = cv2.dilate(mask, None, iterations=2)
        mask = cv2.erode(mask, None, iterations=2)

        skin_region = cv2.bitwise_and(gray, gray, mask=mask)

        # --- Step 3: Focus on central region ---
        center_crop = skin_region[:, w // 5 : 4 * w // 5]
        blurred = cv2.GaussianBlur(center_crop, (5, 5), 0)

        # --- Step 4: Edge detection ---
        edges = cv2.Canny(blurred, 25, 100)

        # Adjust edges coordinates
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for c in contours:
            c[:, 0, 0] += w // 5

        # --- Step 5: Select valid spine-like contour ---
        valid_contours = []
        for c in contours:
            x, y, w_c, h_c = cv2.boundingRect(c)
            aspect_ratio = h_c / (w_c + 1e-5)
            if 1.5 < aspect_ratio < 10 and h_c > 0.25 * h:
                valid_contours.append(c)

        # Retry with relaxed thresholds if no contour found
        if not valid_contours:
            mask = cv2.medianBlur(mask, 11)
            edges = cv2.Canny(mask, 10, 80)
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            for c in contours:
                c[:, 0, 0] += w // 5
            for c in contours:
                x, y, w_c, h_c = cv2.boundingRect(c)
                aspect_ratio = h_c / (w_c + 1e-5)
                if 1.5 < aspect_ratio < 10 and h_c > 0.25 * h:
                    valid_contours.append(c)

        if not valid_contours:
            return None, "Normal"

        # --- Step 6: Get longest contour ---
        longest_contour = max(valid_contours, key=lambda cnt: cv2.arcLength(cnt, False))
        output = image.copy()

        pts = longest_contour.squeeze()
        if len(pts.shape) != 2:
            return None, "Invalid contour points."

        # Sort vertically
        pts = pts[np.argsort(pts[:, 1])]
        x = pts[:, 0]
        y = pts[:, 1]
        z = np.polyfit(y, x, 2)
        poly_x = np.poly1d(z)
        smooth_x = poly_x(y)

        # Draw smooth line
        for i in range(1, len(y)):
            cv2.line(output, (int(smooth_x[i - 1]), int(y[i - 1])),
                     (int(smooth_x[i]), int(y[i])), (0, 255, 0), 3)

        curvature = abs(z[0]) * 10000

        if curvature > 5:
            status = "Possible Scoliosis"
            color = (0, 0, 255)
        else:
            status = "Normal Spine"
            color = (0, 255, 0)

        cv2.putText(output, status, (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        cv2.putText(output, f"Curvature: {curvature:.2f}", (30, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        cv2.imwrite(output_path, output)
        return output_path, status

    except Exception as e:
        print("Error:", e)
        return None, str(e)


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
        input_path = os.path.join(UPLOAD_FOLDER, file_id + ".jpg")
        output_path = os.path.join(RESULT_FOLDER, file_id + "_result.jpg")
        file.save(input_path)

        result_path, status = detect_spine_curve(input_path, output_path)
        if result_path is None:
            return jsonify({"result": "", "status": status}), 200

        return jsonify({"result": result_path, "status": status})

    except Exception as e:
        print("Backend Error:", e)
        return jsonify({"result": "", "status": "Internal server error"}), 500


if __name__ == "__main__":
    app.run(debug=True)
