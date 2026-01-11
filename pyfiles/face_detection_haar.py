import cv2
import os

def load_cascades():
    """Load Haar cascade classifiers."""
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    eye_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_eye.xml'
    )

    if face_cascade.empty() or eye_cascade.empty():
        raise IOError("Failed to load Haar cascade files")

    return face_cascade, eye_cascade


def process_image(image_path, face_cascade, eye_cascade):
    """Detect faces and blur eyes, draw bounding boxes for eyes."""
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    img = cv2.imread(image_path)
    if img is None:
        raise IOError("Image could not be loaded")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    #clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    #face_gray = clahe.apply(gray)

    # Detect faces
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=9,
        minSize=(25, 25)
    )

    if len(faces) == 0:
        print("No human face detected — skipping anonymization.")
        return img

    for (x, y, w, h) in faces:
        # Draw red bounding box around the face
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 255), 2)

        face_gray = gray[y:y+h, x:x+w]
        face_color = img[y:y+h, x:x+w]

        # Detect eyes within the face
        eyes = eye_cascade.detectMultiScale(
        face_gray,
        scaleFactor=1.05,  # smaller steps, more thorough search
        minNeighbors=3,    # lower value = more detections, but more false positives
        minSize=(10, 10),  # smaller eyes can be detected
        maxSize=(80, 80)   # optional: ignore very large regions
)

        for (ex, ey, ew, eh) in eyes:
            # Blur the eye region
            eye_region = face_color[ey:ey+eh, ex:ex+ew]
            blurred_eye = cv2.GaussianBlur(eye_region, (31, 31), 0)
            face_color[ey:ey+eh, ex:ex+ew] = blurred_eye

            # Draw bounding box around eyes
            cv2.rectangle(face_color, (ex, ey), (ex+ew, ey+eh), (255, 0, 0), 2)

        img[y:y+h, x:x+w] = face_color

    return img


def main():
    image_path = r'C:\DS_Material\CSU\CV\Exercise\Portfolio_project\Face_detection\images\many_person_1.jpeg'

    face_cascade, eye_cascade = load_cascades()
    output_image = process_image(image_path, face_cascade, eye_cascade)

    # Display result
    cv2.imshow("Face Detection", output_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # Save output
    output_path = "Blurred_Image.jpg"
    cv2.imwrite(output_path, output_image)
    print(f"Processed image saved as {output_path}")


if __name__ == "__main__":
    main()