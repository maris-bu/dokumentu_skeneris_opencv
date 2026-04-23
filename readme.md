Project Description: Document Scanner with Interactive Control, Skew Correction, and OCR

1. Project Goal

The goal of this project is to develop a practical Computer Vision (CV) system capable of analyzing documents photographed in free-form. The system automatically detects document boundaries, rectifies perspective, corrects horizontal text skew, and performs Optical Character Recognition (OCR), ensuring high accuracy and user-friendly control.

2. System Pipeline and Algorithms

The system operates as a sequential pipeline, where each step prepares the data for the next algorithm.

Step 1: Interactive Edge Detection

Algorithm: Canny Edge Detection with Gaussian Blur and an interactive user interface.

Functionality: To solve problems related to varied lighting and backgrounds, an interactive "Canny Setup" phase was implemented. The user can adjust the algorithm's sensitivity in real-time using a dedicated trackbar.

User Interface (UI): On-screen instructions are provided in English, helping the user achieve the optimal result (a continuous document contour) before proceeding.

Result: An optimally tuned binary edge image.

Step 2: Contour Detection and Geometric Approximation

Algorithm: Polygonal Approximation (cv2.approxPolyDP).

Functionality: The system identifies closed contours and uses approximation to find the largest shape with exactly 4 vertices.

Result: Determination of the document's corner coordinates in 3D space.

Step 3: Perspective Transform

Algorithm: Perspective Transformation Matrix (cv2.getPerspectiveTransform and cv2.warpPerspective).

Functionality: The document is "stretched" and straightened by mathematically recalculating the skewed quadrilateral into a perfect rectangle. An ISO standard aspect ratio (1:1.414) is enforced.

Result: A rectified, top-down flattened image of the document.

Step 4: Precision Text Deskewing

Algorithm: Hough Line Transform.

Functionality: The algorithm searches for horizontal lines within text paragraphs, calculates their average tilt angle, and rotates the image so that the text lines are perfectly horizontal.

Result: An improved baseline for the OCR engine, preventing "falling" text lines.

Step 5: Image Cleaning and OCR

Algorithm: Adaptive Thresholding and Tesseract OCR.

Functionality: An adaptive filter removes shadows and evens out lighting variations. The cleaned image is passed to the Tesseract engine (configured for the Latvian language lav).

Result: Machine-readable text, automatically saved as a UTF-8 encoded .txt file.

3. Technical Solutions and Optimization

Hybrid Resolution Processing (Dynamic Scaling)

One of the most critical architectural decisions is the parallel use of two different image resolutions:

Low Resolution (800px height): Used for real-time processing, the interactive trackbar phase, and document contour detection. This ensures instantaneous system response to user actions.

High Resolution (Original): Once the document corners are identified, their coordinates are mathematically scaled up to the original image dimensions. Perspective transformation and OCR are performed on high-resolution data.

Benefit: Combines system speed with maximum text recognition accuracy.

4. Technology: Tesseract OCR

The Google-maintained Tesseract OCR engine is used for text recognition.
Link: https://tesseract-ocr.github.io/

5. Project Evaluation and Analysis

During the testing phase, the impact of image quality on computer vision processes was analyzed. A high-resolution image (1816x4032 px) was used, where the document portion occupied approximately 1215x1690 px. (test_bilde_1-1.jpg)

Conclusions on Data Quality:

Impact of Focus and Depth of Field (DOF): When photographing at an angle, the optical properties of the camera lens create an uneven depth of field. The upper part of the page was outside the focus zone. This optical blur directly correlates with the number of OCR errors—the algorithm misinterpreted characters at the top of the page, while the result for the focused bottom part was accurate.

Error Explanation: While the bitmap image may appear readable to the human eye, the OCR engine requires sharp character edges. Blurred pixels alter the results of adaptive thresholding, creating artifacts.

Optimization Potential: Tests showed that by ensuring uniform focus and increasing the document's frame coverage, recognition quality improves to 95-99%.
