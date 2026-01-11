from mtcnn import MTCNN
import cv2
from google.colab.patches import cv2_imshow

### You need to run this file in the Google Colab as its taking time in CPU ###
# 1 - Copy and paste file in Google Colab.
# 2 - Upload required Images.
# 3 - Check if you have defined the image path correctly.

# Load image
img = cv2.imread('/content/tiger.jpg')  # make sure path is correct
if img is None:
    print("Error: Image not found")
else:
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Load detector
    detector = MTCNN()
    results = detector.detect_faces(img_rgb)

    if len(results) == 0:
        print("No human faces detected in the image. Possibly a non-human subject.")
        cv2_imshow(img)  # Show original image anyway
    else:
        # Draw face boxes and blur eyes
        for res in results:
            x, y, w, h = res['box']
            cv2.rectangle(img, (x, y), (x+w, y+h), (0, 0, 255), 2)
            for eye_key in ['left_eye', 'right_eye']:
                ex, ey = res['keypoints'][eye_key]
                print(ex,ey)
                size = 20
                # Make sure indices are within image bounds
                y1, y2 = max(0, ey-size), min(img.shape[0], ey+size)
                x1, x2 = max(0, ex-size), min(img.shape[1], ex+size)
                eye_region = img[y1:y2, x1:x2]
                blurred_eye = cv2.GaussianBlur(eye_region, (31, 31), 0)
                img[y1:y2, x1:x2] = blurred_eye

        print(f"{len(results)} human face(s) detected.")
        cv2_imshow(img)
