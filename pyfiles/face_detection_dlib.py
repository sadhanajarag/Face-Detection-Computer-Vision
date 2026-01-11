import cv2
import dlib
import numpy as np
import os

# Check if shape predictor file exists
predictor_path = "C:\\DS_Material\\CSU\\CV\\Exercise\\Portfolio_project\\Face_detection\\shape_predictor_68_face_landmarks.dat"
if not os.path.exists(predictor_path):
    print(f"Error: Shape predictor file not found: {predictor_path}")
    print("Please download it from: http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2")
    exit()

# Load detectors
face_detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor(predictor_path)

def create_no_face_image():
    """Create an image with 'No Person Face Found' message"""
    text_img = np.ones((300, 600, 3), dtype=np.uint8) * 40  # Dark gray background
    cv2.putText(text_img, "No Person Face Found", (80, 120), 
               cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
    cv2.putText(text_img, "in Image", (220, 170), 
               cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 2)
    return text_img

def detect_and_blur_eyes(image_path):
    """Main function to detect faces, eyes and blur eyes"""
    # Load image
    original_img = cv2.imread(image_path)
    if original_img is None:
        print(f"Error: Cannot read image: {image_path}")
        return None, None, None, "Cannot read image"
    
    # Make copies for different outputs
    result_img = original_img.copy()
    boxes_img = original_img.copy()
    
    # Convert to RGB for dlib
    rgb_img = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
    
    # Detect faces
    faces = face_detector(rgb_img, 1)
    
    # If no faces detected
    if len(faces) == 0:
        print("No person face found in image")
        no_face_img = create_no_face_image()
        return original_img, no_face_img, no_face_img, "No person face found in image"
    
    print(f"Found {len(faces)} face(s)")
    
    # Process each face
    for face in faces:
        # Draw face bounding box on boxes_img
        x1, y1, x2, y2 = face.left(), face.top(), face.right(), face.bottom()
        cv2.rectangle(boxes_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(boxes_img, "Face", (x1, y1-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Get facial landmarks
        landmarks = predictor(rgb_img, face)
        
        # Process left eye (indices 36-41)
        left_eye_points = []
        for i in range(36, 42):
            x = landmarks.part(i).x
            y = landmarks.part(i).y
            left_eye_points.append([x, y])
        
        left_eye_points = np.array(left_eye_points, dtype=np.int32)
        lx, ly, lw, lh = cv2.boundingRect(left_eye_points)
        
        # Draw left eye box
        cv2.rectangle(boxes_img, (lx, ly), (lx+lw, ly+lh), (255, 0, 0), 2)
        cv2.putText(boxes_img, "Left Eye", (lx, ly-5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
        
        # Blur left eye on result_img
        pad = 10
        lx1 = max(0, lx - pad)
        ly1 = max(0, ly - pad)
        lx2 = min(result_img.shape[1], lx + lw + pad)
        ly2 = min(result_img.shape[0], ly + lh + pad)
        
        if ly2 > ly1 and lx2 > lx1:
            left_eye_region = result_img[ly1:ly2, lx1:lx2]
            blurred_left = cv2.GaussianBlur(left_eye_region, (31, 31), 0)
            result_img[ly1:ly2, lx1:lx2] = blurred_left
        
        # Process right eye (indices 42-47)
        right_eye_points = []
        for i in range(42, 48):
            x = landmarks.part(i).x
            y = landmarks.part(i).y
            right_eye_points.append([x, y])
        
        right_eye_points = np.array(right_eye_points, dtype=np.int32)
        rx, ry, rw, rh = cv2.boundingRect(right_eye_points)
        
        # Draw right eye box
        cv2.rectangle(boxes_img, (rx, ry), (rx+rw, ry+rh), (0, 0, 255), 2)
        cv2.putText(boxes_img, "Right Eye", (rx, ry-5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
        
        # Blur right eye on result_img
        rx1 = max(0, rx - pad)
        ry1 = max(0, ry - pad)
        rx2 = min(result_img.shape[1], rx + rw + pad)
        ry2 = min(result_img.shape[0], ry + rh + pad)
        
        if ry2 > ry1 and rx2 > rx1:
            right_eye_region = result_img[ry1:ry2, rx1:rx2]
            blurred_right = cv2.GaussianBlur(right_eye_region, (31, 31), 0)
            result_img[ry1:ry2, rx1:rx2] = blurred_right
    
    return original_img, boxes_img, result_img, ""

def display_results(original, boxes, result, message=""):
    """Display the three output images"""
    
    # Check if we have "no face" case
    if "No person face found" in message:
        # Display only the message image
        cv2.imshow('Result - No Face Detected', boxes)
        
        # Save outputs
        cv2.imwrite("1_original.jpg", original)
        cv2.imwrite("2_no_face_message.jpg", boxes)
        cv2.imwrite("3_no_face_message.jpg", result)
        
        print("\nOutput images saved:")
        print("1. 1_original.jpg - Original image")
        print("2. 2_no_face_message.jpg - No face detected message")
        print("3. 3_no_face_message.jpg - No face detected message")
        
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return
    
    # Resize images if they're too large for display
    max_height = 500
    def resize_if_needed(img):
        if img.shape[0] > max_height:
            scale = max_height / img.shape[0]
            width = int(img.shape[1] * scale)
            return cv2.resize(img, (width, max_height))
        return img
    
    original_resized = resize_if_needed(original)
    boxes_resized = resize_if_needed(boxes)
    result_resized = resize_if_needed(result)
    
    # Create a combined image for display
    if original_resized.shape[1] > 300:
        # If images are wide, stack them horizontally
        combined = np.hstack([original_resized, boxes_resized, result_resized])
        
        # Add titles
        title_height = 30
        cv2.putText(combined, "1. Original", (10, 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(combined, "2. Bounding Boxes", (original_resized.shape[1] + 10, 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(combined, "3. Blurred Eyes", 
                   (original_resized.shape[1] + boxes_resized.shape[1] + 10, 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    else:
        # If images are tall, stack them vertically
        combined = np.vstack([original_resized, boxes_resized, result_resized])
    
    # Display the combined image
    cv2.imshow('Face Detection Results - 1.Original 2.Boxes 3.Blurred', combined)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    # Save output images
    cv2.imwrite("1_original.jpg", original)
    cv2.imwrite("2_bounding_boxes.jpg", boxes)
    cv2.imwrite("3_blurred_eyes.jpg", result)
    
    print("\nOutput images saved:")
    print("1. 1_original.jpg - Original image")
    print("2. 2_bounding_boxes.jpg - Image with bounding boxes")
    print("3. 3_blurred_eyes.jpg - Image with blurred eyes")

# Alternative simpler version
def simple_face_detection(image_path):
    """Simpler version that handles all cases"""
    # Load image
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Cannot read image: {image_path}")
        return
    
    # Convert to RGB for dlib
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Detect faces
    faces = face_detector(rgb, 1)
    
    if len(faces) == 0:
        print("No person face found in image")
        
        # Create output for no face case
        output_img = img.copy()
        
        # Add text to the original image
        cv2.putText(output_img, "No Person Face Found", (20, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        # Show and save
        cv2.imshow('Result', output_img)
        cv2.imwrite("result_no_face.jpg", output_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        
        print("\nOutput saved: result_no_face.jpg")
        return
    
    # If faces are found
    print(f"Found {len(faces)} face(s)")
    
    # Create three outputs
    original = img.copy()
    boxes = img.copy()
    blurred = img.copy()
    
    # Process each face
    for face in faces:
        # Draw face box on boxes image
        x1, y1, x2, y2 = face.left(), face.top(), face.right(), face.bottom()
        cv2.rectangle(boxes, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(boxes, "Face", (x1, y1-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Get landmarks
        landmarks = predictor(rgb, face)
        
        # Process eyes
        for eye_range, color, label in [((36, 42), (255, 0, 0), "Left Eye"), 
                                        ((42, 48), (255, 0, 0), "Right Eye")]:
            # Get eye points
            points = []
            for i in range(eye_range[0], eye_range[1]):
                points.append([landmarks.part(i).x, landmarks.part(i).y])
            
            points = np.array(points, dtype=np.int32)
            x, y, w, h = cv2.boundingRect(points)
            
            # Draw eye box
            cv2.rectangle(boxes, (x, y), (x+w, y+h), color, 1)
            cv2.putText(boxes, label, (x, y-5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
            
            # Blur eye region
            pad = 10
            x1_blur = max(0, x - pad)
            y1_blur = max(0, y - pad)
            x2_blur = min(blurred.shape[1], x + w + pad)
            y2_blur = min(blurred.shape[0], y + h + pad)
            
            if y2_blur > y1_blur and x2_blur > x1_blur:
                eye_region = blurred[y1_blur:y2_blur, x1_blur:x2_blur]
                blurred_eye = cv2.GaussianBlur(eye_region, (31, 31), 0)
                blurred[y1_blur:y2_blur, x1_blur:x2_blur] = blurred_eye
    
    # Display results
    cv2.imshow('1. Original Image', original)
    cv2.imshow('2. With Bounding Boxes', boxes)
    cv2.imshow('3. With Blurred Eyes', blurred)
    
    # Save results
    cv2.imwrite("1_original.jpg", original)
    cv2.imwrite("2_bounding_boxes.jpg", boxes)
    cv2.imwrite("3_blurred_eyes.jpg", blurred)
    
    print("\nThree output images saved:")
    print("1. 1_original.jpg - Original image")
    print("2. 2_bounding_boxes.jpg - Image with face and eye boxes")
    print("3. 3_blurred_eyes.jpg - Image with blurred eyes")
    
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# Main execution
try:
    # Use your image path
    image_path = r"C:\DS_Material\CSU\CV\Exercise\Portfolio_project\Face_detection\images\many_person_1.jpeg"
    
    # Check if file exists
    if not os.path.exists(image_path):
        print(f"Error: Image file not found: {image_path}")
        print("Please check the file path and try again.")
        exit()
    
    print(f"Processing image: {image_path}")
    print("-" * 60)
    
    # Use the simpler version (recommended)
    simple_face_detection(image_path)
   
except Exception as e:
    print(f"\nError: {e}")
    import traceback
    traceback.print_exc()
    print("\nPlease check:")
    print("1. Image file exists at the specified path")
    print("2. Shape predictor file is in the correct location")
    print("3. You have proper permissions to read/write files")