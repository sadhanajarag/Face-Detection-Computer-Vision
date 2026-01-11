Installation Guide for All Face Detection Methods
=================================================

Quick Install Command:
pip install opencv-python dlib mtcnn numpy

Step-by-Step:

1. Install OpenCV and NumPy:
pip install opencv-python numpy

2. Install MTCNN:
pip install mtcnn

3. Install Dlib:
- For Windows (might need Visual Studio Build Tools):
  pip install cmake
  pip install lib-19.24.1-cp311-cp311-win_amd64.whl
  pip install dlib --no-cache-dir

- For Linux/Mac:
  pip install dlib

- Alternative (if pip fails):
  conda install -c conda-forge dlib

4. Required Data Files:
- For Dlib: Download shape_predictor_68_face_landmarks.dat
- For Haar: Files included with OpenCV (no download needed)
- For MTCNN: Downloads models automatically
- You can include the required face detection and eye detection xml from - https://github.com/opencv/opencv/tree/master/data/haarcascades 

Troubleshooting:
1. Dlib installation fails:
   - Install Visual Studio Build Tools on Windows
   - Use conda: conda install -c conda-forge dlib
   - Check the Numpy version installed and update if required.
   - Check if correct face detector DAT file included.

2. Image not found:
   - Check file path is correct
   - Use raw strings: r"C:\path\to\image.jpg"

3. No faces detected:
   - Use clear, frontal face images
   - Good lighting conditions
   - Not too far from camera
   - Images are too far
   - Non Human Faces

Test Installation:
python -c "import cv2, dlib, mtcnn; print('All libraries installed successfully!')"