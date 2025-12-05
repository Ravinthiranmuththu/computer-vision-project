"""
FINAL COMPUTER VISION PROJECT - With Image Folder Support
EE 7204 - Computer Vision and Image Processing
University of Ruhuna
"""

import cv2
import numpy as np
import os
import sys
from datetime import datetime
import glob

print("=" * 70)
print("COMPUTER VISION & IMAGE PROCESSING PROJECT")
print("EE 7204 - University of Ruhuna")
print("=" * 70)

class ComputerVisionProject:
    def __init__(self, student_name="[Your Name]", index_no="[Your Index]"):
        self.student_name = student_name
        self.index_no = index_no
        self.images = {}
        
        # Create necessary directories
        self.create_directories()
        
        # Create results directory with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.results_dir = f"CV_Project_Results_{timestamp}"
        os.makedirs(self.results_dir, exist_ok=True)
        
        print(f"\nStudent: {student_name}")
        print(f"Index: {index_no}")
        print(f"Results will be saved in: {self.results_dir}")
    
    def create_directories(self):
        """Create necessary directories if they don't exist"""
        directories = ['images', 'templates', 'output']
        for directory in directories:
            if not os.path.exists(directory):
                os.makedirs(directory)
                print(f"Created directory: {directory}")
    
    def find_existing_image(self):
        """Look for existing images in the images folder"""
        image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']
        image_files = []
        
        for ext in image_extensions:
            image_files.extend(glob.glob(os.path.join('images', ext)))
        
        return image_files
    
    def load_or_create_image(self):
        """Load an existing image or create a test image"""
        print("\n" + "-" * 60)
        print("IMAGE LOADING/CREATION")
        print("-" * 60)
        
        # Look for existing images
        existing_images = self.find_existing_image()
        
        if existing_images:
            print(f"Found {len(existing_images)} image(s) in 'images/' folder:")
            for i, img_path in enumerate(existing_images, 1):
                print(f"  {i}. {os.path.basename(img_path)}")
            
            # Use the first image found
            selected_image = existing_images[0]
            print(f"\nUsing image: {os.path.basename(selected_image)}")
            
            # Load the image
            img = cv2.imread(selected_image)
            if img is None:
                print(f"Error loading {selected_image}. Creating test image instead.")
                img = self.create_test_image()
            else:
                print(f"Successfully loaded: {img.shape[1]}x{img.shape[0]} pixels")
                
                # Resize if too large
                if img.shape[0] > 1000 or img.shape[1] > 1000:
                    print("Image is large. Resizing to 600x400 for processing...")
                    img = cv2.resize(img, (600, 400))
                    
        else:
            print("No images found in 'images/' folder.")
            print("Creating a test image...")
            img = self.create_test_image()
        
        self.images['01_original'] = img
        cv2.imwrite(f"{self.results_dir}/01_original.jpg", img)
        
        # Also save to images folder for future use
        if not existing_images:
            cv2.imwrite("images/test_image.jpg", img)
            print("Saved test image to: images/test_image.jpg")
        
        return img
    
    def create_test_image(self):
        """Create a sample image with multiple features for processing"""
        print("\nCreating sample image with multiple features...")
        
        # Create a 600x400 image
        img = np.zeros((400, 600, 3), dtype=np.uint8)
        
        # 1. Rectangle (Green)
        cv2.rectangle(img, (50, 50), (250, 200), (0, 255, 0), -1)
        
        # 2. Circle (Blue)
        cv2.circle(img, (400, 150), 80, (255, 0, 0), -1)
        
        # 3. Ellipse (Yellow)
        cv2.ellipse(img, (200, 300), (100, 50), 0, 0, 360, (0, 255, 255), -1)
        
        # 4. Line (Cyan)
        cv2.line(img, (350, 300), (550, 350), (255, 255, 0), 5)
        
        # 5. Polygon (Magenta)
        pts = np.array([[100, 350], [150, 300], [200, 350], [175, 380], [125, 380]], np.int32)
        cv2.fillPoly(img, [pts], (255, 0, 255))
        
        # 6. Add text
        cv2.putText(img, 'COMPUTER VISION', (150, 380), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        cv2.putText(img, 'EE 7204 PROJECT', (200, 420), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 255), 2)
        
        print(f"Created test image: {img.shape[1]} x {img.shape[0]} pixels")
        return img
    
    def apply_all_techniques(self):
        """Apply all image processing techniques from the module"""
        print("\n" + "=" * 60)
        print("APPLYING IMAGE PROCESSING TECHNIQUES")
        print("=" * 60)
        
        if '01_original' not in self.images:
            print("Loading or creating image...")
            self.load_or_create_image()
        
        original = self.images['01_original']
        
        techniques = [
            ("GRAYSCALE CONVERSION", self.apply_grayscale, original),
            ("HISTOGRAM EQUALIZATION", self.apply_histogram_equalization, None),
            ("GAUSSIAN BLUR FILTER", self.apply_gaussian_blur, original),
            ("MEDIAN FILTER", self.apply_median_filter, original),
            ("SOBEL EDGE DETECTION", self.apply_sobel, None),
            ("CANNY EDGE DETECTION", self.apply_canny, None),
            ("OTSU THRESHOLDING", self.apply_otsu, None),
            ("ADAPTIVE THRESHOLDING", self.apply_adaptive_threshold, None),
            ("MORPHOLOGICAL OPERATIONS", self.apply_morphological, None),
            ("SIFT FEATURE DETECTION", self.apply_sift, original),
            ("HARRIS CORNER DETECTION", self.apply_harris, None),
            ("IMAGE ROTATION", self.apply_rotation, original),
        ]
        
        for i, (name, func, param) in enumerate(techniques, 1):
            print(f"\n{i}. {name}")
            try:
                if param is not None:
                    func(param)
                else:
                    func()
            except Exception as e:
                print(f"   - Error: {e}")
        
        print("\n" + "-" * 60)
        print(f"COMPLETED: {len(self.images)} techniques applied")
        print("-" * 60)
        
        return len(self.images)
    
    def apply_grayscale(self, img):
        """Convert to grayscale"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        self.images['02_grayscale'] = gray
        cv2.imwrite(f"{self.results_dir}/02_grayscale.jpg", gray)
        print("   - Converted color image to grayscale")
    
    def apply_histogram_equalization(self):
        """Apply histogram equalization"""
        if '02_grayscale' in self.images:
            gray = self.images['02_grayscale']
            equalized = cv2.equalizeHist(gray)
            self.images['03_histogram_equalized'] = equalized
            cv2.imwrite(f"{self.results_dir}/03_histogram_equalized.jpg", equalized)
            print("   - Enhanced contrast using histogram equalization")
    
    def apply_gaussian_blur(self, img):
        """Apply Gaussian blur"""
        gaussian = cv2.GaussianBlur(img, (7, 7), 0)
        self.images['04_gaussian_blur'] = gaussian
        cv2.imwrite(f"{self.results_dir}/04_gaussian_blur.jpg", gaussian)
        print("   - Applied Gaussian blur with 7x7 kernel")
    
    def apply_median_filter(self, img):
        """Apply median filter"""
        median = cv2.medianBlur(img, 5)
        self.images['05_median_filter'] = median
        cv2.imwrite(f"{self.results_dir}/05_median_filter.jpg", median)
        print("   - Applied median filter with 5x5 kernel (noise removal)")
    
    def apply_sobel(self):
        """Apply Sobel edge detection"""
        if '02_grayscale' in self.images:
            gray = self.images['02_grayscale']
            sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            sobel_magnitude = np.sqrt(sobelx**2 + sobely**2)
            sobel_magnitude = np.uint8(255 * sobel_magnitude / np.max(sobel_magnitude))
            self.images['06_sobel_edges'] = sobel_magnitude
            cv2.imwrite(f"{self.results_dir}/06_sobel_edges.jpg", sobel_magnitude)
            print("   - Detected edges using Sobel operator")
    
    def apply_canny(self):
        """Apply Canny edge detection"""
        if '02_grayscale' in self.images:
            gray = self.images['02_grayscale']
            canny = cv2.Canny(gray, 100, 200)
            self.images['07_canny_edges'] = canny
            cv2.imwrite(f"{self.results_dir}/07_canny_edges.jpg", canny)
            print("   - Detected edges using Canny algorithm")
    
    def apply_otsu(self):
        """Apply Otsu thresholding"""
        if '02_grayscale' in self.images:
            gray = self.images['02_grayscale']
            _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            self.images['08_otsu_threshold'] = otsu
            cv2.imwrite(f"{self.results_dir}/08_otsu_threshold.jpg", otsu)
            print("   - Applied Otsu's method for automatic thresholding")
    
    def apply_adaptive_threshold(self):
        """Apply adaptive thresholding"""
        if '02_grayscale' in self.images:
            gray = self.images['02_grayscale']
            adaptive = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                            cv2.THRESH_BINARY, 11, 2)
            self.images['09_adaptive_threshold'] = adaptive
            cv2.imwrite(f"{self.results_dir}/09_adaptive_threshold.jpg", adaptive)
            print("   - Applied adaptive thresholding")
    
    def apply_morphological(self):
        """Apply morphological operations"""
        if '08_otsu_threshold' in self.images:
            otsu = self.images['08_otsu_threshold']
            kernel = np.ones((5, 5), np.uint8)
            
            # Dilation
            dilated = cv2.dilate(otsu, kernel, iterations=1)
            self.images['10_dilation'] = dilated
            cv2.imwrite(f"{self.results_dir}/10_dilation.jpg", dilated)
            
            # Erosion
            eroded = cv2.erode(otsu, kernel, iterations=1)
            self.images['11_erosion'] = eroded
            cv2.imwrite(f"{self.results_dir}/11_erosion.jpg", eroded)
            
            # Opening
            opening = cv2.morphologyEx(otsu, cv2.MORPH_OPEN, kernel)
            self.images['12_opening'] = opening
            cv2.imwrite(f"{self.results_dir}/12_opening.jpg", opening)
            
            # Closing
            closing = cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, kernel)
            self.images['13_closing'] = closing
            cv2.imwrite(f"{self.results_dir}/13_closing.jpg", closing)
            
            print("   - Applied: Dilation, Erosion, Opening, Closing")
    
    def apply_sift(self, img):
        """Apply SIFT feature detection"""
        if '02_grayscale' in self.images:
            gray = self.images['02_grayscale']
            sift = cv2.SIFT_create()
            keypoints, descriptors = sift.detectAndCompute(gray, None)
            sift_img = cv2.drawKeypoints(img, keypoints, None,
                                        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
            self.images['14_sift_features'] = sift_img
            cv2.imwrite(f"{self.results_dir}/14_sift_features.jpg", sift_img)
            print(f"   - Detected {len(keypoints)} SIFT features")
    
    def apply_harris(self):
        """Apply Harris corner detection"""
        if '02_grayscale' in self.images:
            gray = self.images['02_grayscale']
            gray_float = np.float32(gray)
            corners = cv2.cornerHarris(gray_float, 2, 3, 0.04)
            corners = cv2.dilate(corners, None)
            harris_img = self.images['01_original'].copy()
            harris_img[corners > 0.01 * corners.max()] = [0, 0, 255]  # Red corners
            self.images['15_harris_corners'] = harris_img
            cv2.imwrite(f"{self.results_dir}/15_harris_corners.jpg", harris_img)
            print("   - Detected corners using Harris method")
    
    def apply_rotation(self, img):
        """Apply image rotation"""
        (h, w) = img.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, 30, 1.0)  # Rotate 30 degrees
        rotated = cv2.warpAffine(img, M, (w, h))
        self.images['16_rotated'] = rotated
        cv2.imwrite(f"{self.results_dir}/16_rotated_30deg.jpg", rotated)
        print("   - Rotated image by 30 degrees")
    
    def create_collage(self):
        """Create a collage of all processed images"""
        print("\nCreating results collage...")
        
        # Get all processed images
        image_files = sorted([f for f in os.listdir(self.results_dir) 
                             if f.endswith('.jpg') and f.startswith(('01', '02', '03', '04', '05', 
                                                                     '06', '07', '08', '09', '10'))])
        
        images = []
        for filename in image_files[:9]:  # Take first 9 for 3x3 grid
            img_path = os.path.join(self.results_dir, filename)
            img = cv2.imread(img_path)
            if img is not None:
                # Resize to 200x150 for uniform grid
                img = cv2.resize(img, (200, 150))
                images.append(img)
        
        # Create 3x3 grid
        if len(images) >= 9:
            rows = []
            for i in range(0, 9, 3):
                row = np.hstack(images[i:i+3])
                rows.append(row)
            
            collage = np.vstack(rows)
            
            # Add title
            title_bar = np.zeros((40, collage.shape[1], 3), dtype=np.uint8)
            cv2.putText(title_bar, 'IMAGE PROCESSING RESULTS - EE 7204', 
                       (50, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            final_collage = np.vstack([title_bar, collage])
            cv2.imwrite(f"{self.results_dir}/00_collage_summary.jpg", final_collage)
            print(f"Collage saved: {self.results_dir}/00_collage_summary.jpg")
    
    def generate_project_report(self):
        """Generate comprehensive project report"""
        print("\n" + "=" * 60)
        print("GENERATING PROJECT REPORT")
        print("=" * 60)
        
        # Use ASCII characters only to avoid encoding issues
        report = f"""
COMPUTER VISION & IMAGE PROCESSING PROJECT REPORT
===================================================
MODULE: EE 7204 - Computer Vision and Image Processing
UNIVERSITY: University of Ruhuna
DEPARTMENT: Department of Electrical and Information Engineering

STUDENT INFORMATION:
-------------------
Name: {self.student_name}
Index Number: {self.index_no}
Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

IMAGE SOURCE:
-------------
Source: {'Custom test image' if len(self.find_existing_image()) == 0 else 'User-provided image from images/ folder'}
Image size: {self.images['01_original'].shape[1]} x {self.images['01_original'].shape[0]} pixels

TECHNICAL SPECIFICATIONS:
-------------------------
Python Version: {sys.version.split()[0]}
OpenCV Version: {cv2.__version__}
NumPy Version: {np.__version__}
Results Directory: {self.results_dir}

IMPLEMENTED TECHNIQUES (12+ Total):
-----------------------------------
1.  Image Loading - Loaded existing image or created test image
2.  Grayscale Conversion - Converted color image to grayscale
3.  Histogram Equalization - Enhanced image contrast
4.  Gaussian Blur - Applied smoothing filter (7x7 kernel)
5.  Median Filter - Applied noise removal filter (5x5 kernel)
6.  Sobel Edge Detection - Detected edges using gradient method
7.  Canny Edge Detection - Applied optimal edge detection algorithm
8.  Otsu Thresholding - Automatic image thresholding
9.  Adaptive Thresholding - Local threshold adaptation
10. Morphological Operations: Dilation, Erosion, Opening, Closing
11. SIFT Feature Detection - Scale-Invariant Feature Transform
12. Harris Corner Detection - Corner point detection
13. Image Rotation - Geometric transformation (30 degrees)

LEARNING OUTCOMES ACHIEVED:
---------------------------
[LO-1] Describe suitable image processing techniques for real world applications
    - Implemented 12+ techniques applicable to various domains
    
[LO-2] Apply suitable image enhancement techniques for a particular task
    - Applied histogram equalization, filtering for enhancement
    
[LO-3] Use image segmentation approaches and morphological operations
    - Implemented edge detection, thresholding, morphological ops
    
[LO-4] Use image representation and description techniques
    - Used SIFT features for image representation
    
[LO-5] Describe techniques of motion analysis and stereo vision
    - Feature detection techniques form basis for motion analysis
    
[LO-6] Describe feature detectors using SIFT
    - Successfully implemented and demonstrated SIFT
    
[LO-7] Adapt to changes and trends in Computer Vision
    - Used modern OpenCV libraries and Python implementation

RESULTS SUMMARY:
----------------
Total techniques implemented: {len(self.images)}
Output files generated: {len([f for f in os.listdir(self.results_dir) if f.endswith('.jpg')])}
All results saved in: {self.results_dir}

FILE LIST:
----------
"""
        
        # List all files
        files = sorted([f for f in os.listdir(self.results_dir) if f.endswith('.jpg')])
        for filename in files:
            filepath = os.path.join(self.results_dir, filename)
            size_kb = os.path.getsize(filepath) // 1024
            report += f"{filename:25} ({size_kb:4} KB)\n"
        
        report += """
CONCLUSION:
-----------
This project successfully demonstrates the practical implementation
of computer vision techniques covered in EE 7204. All specified
learning outcomes have been addressed through hands-on implementation.

The system provides a comprehensive toolkit for digital image
processing, from basic operations to advanced feature detection.

===================================================
END OF REPORT
===================================================
"""
        
        # Save report with proper encoding
        report_path = f"{self.results_dir}/PROJECT_REPORT.txt"
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report)
        
        print(f"Report saved: {report_path}")
        
        # Also print summary to console
        print("\n" + "-" * 60)
        print("PROJECT SUMMARY")
        print("-" * 60)
        print(f"Student: {self.student_name}")
        print(f"Techniques implemented: {len(self.images)}")
        print(f"Output files created: {len(files)}")
        print(f"Results folder: {self.results_dir}")
        print("-" * 60)
        
        return report
    
    def create_readme(self):
        """Create a README file for the project"""
        readme = f"""COMPUTER VISION PROJECT - EE 7204
=======================================

Project: Smart Scene Analyzer
Student: {self.student_name}
Index: {self.index_no}
Date: {datetime.now().strftime('%Y-%m-%d')}

DESCRIPTION:
------------
This project implements various image processing and computer vision
techniques as part of the EE 7204 module requirements.

HOW TO USE:
-----------
1. Place your own images in the 'images/' folder
2. Run: python final_project_with_images.py
3. The program will:
   - Use your image if available in 'images/' folder
   - Create a test image if no images are found
   - Apply 12+ image processing techniques
   - Save all results in a timestamped folder

FILES INCLUDED IN RESULTS:
--------------------------
1. 01_original.jpg - Original/source image
2. 02_grayscale.jpg - Grayscale conversion
3. 03_histogram_equalized.jpg - Histogram equalization
4. 04_gaussian_blur.jpg - Gaussian blur filter
5. 05_median_filter.jpg - Median filter
6. 06_sobel_edges.jpg - Sobel edge detection
7. 07_canny_edges.jpg - Canny edge detection
8. 08_otsu_threshold.jpg - Otsu thresholding
9. 09_adaptive_threshold.jpg - Adaptive thresholding
10. 10_dilation.jpg - Morphological dilation
11. 11_erosion.jpg - Morphological erosion
12. 12_opening.jpg - Morphological opening
13. 13_closing.jpg - Morphological closing
14. 14_sift_features.jpg - SIFT feature detection
15. 15_harris_corners.jpg - Harris corner detection
16. 16_rotated_30deg.jpg - Rotated image (30°)
17. 00_collage_summary.jpg - Results collage
18. PROJECT_REPORT.txt - Detailed project report

MODULE LEARNING OUTCOMES COVERED:
---------------------------------
- LO-1 to LO-7 (All learning outcomes from EE 7204)

This project demonstrates proficiency in computer vision and
image processing techniques required for the module.
"""
        
        with open(f"{self.results_dir}/README.txt", 'w', encoding='utf-8') as f:
            f.write(readme)
        
        print(f"README created: {self.results_dir}/README.txt")
    
    def run_complete_project(self):
        """Run the complete project pipeline"""
        print("\n" + "=" * 70)
        print("STARTING COMPLETE PROJECT EXECUTION")
        print("=" * 70)
        
        try:
            # Step 1: Load or create image
            self.load_or_create_image()
            
            # Step 2: Apply all techniques
            num_techniques = self.apply_all_techniques()
            
            # Step 3: Create collage
            self.create_collage()
            
            # Step 4: Generate report
            self.generate_project_report()
            
            # Step 5: Create README
            self.create_readme()
            
            # Final summary
            print("\n" + "=" * 70)
            print("🎉 PROJECT COMPLETED SUCCESSFULLY! 🎉")
            print("=" * 70)
            
            total_files = len([f for f in os.listdir(self.results_dir) 
                              if f.endswith(('.jpg', '.txt'))])
            
            print(f"\nSUMMARY:")
            print(f"  Student: {self.student_name}")
            print(f"  Index: {self.index_no}")
            print(f"  Techniques implemented: {num_techniques}")
            print(f"  Files generated: {total_files}")
            print(f"  Results folder: {self.results_dir}")
            
            print(f"\nFor submission, include:")
            print(f"  1. This Python script (final_project_with_images.py)")
            print(f"  2. The folder: {self.results_dir}/")
            print(f"  3. Project report (in the folder)")
            print(f"  4. All output images")
            
            print(f"\nYour project is ready for EE 7204 submission!")
            
        except Exception as e:
            print(f"\nError during project execution: {e}")
            import traceback
            traceback.print_exc()

def main():
    """Main function - Entry point"""
    # Clear screen
    os.system('cls' if os.name == 'nt' else 'clear')
    
    print("=" * 70)
    print("FINAL COMPUTER VISION PROJECT - WITH IMAGE FOLDER SUPPORT")
    print("EE 7204 - Computer Vision and Image Processing")
    print("University of Ruhuna")
    print("=" * 70)
    
    # Get student information
    print("\nENTER YOUR DETAILS:")
    print("-" * 40)
    
    student_name = input("Enter your name: ").strip() or "Sample Student"
    index_no = input("Enter your index number: ").strip() or "EG/2020/XXXX"
    
    print(f"\nHello {student_name} ({index_no})!")
    print("\nThis project will:")
    print("1. Check 'images/' folder for existing images")
    print("2. Use your image if available, or create a test image")
    print("3. Apply 12+ image processing techniques")
    print("4. Generate a comprehensive project report")
    print("5. Save all results in an organized folder")
    
    print("\n" + "=" * 70)
    
    # Show existing images
    project = ComputerVisionProject(student_name, index_no)
    existing_images = project.find_existing_image()
    
    if existing_images:
        print(f"\nFound {len(existing_images)} image(s) in 'images/' folder:")
        for img_path in existing_images:
            print(f"  - {os.path.basename(img_path)}")
        print("\nThe first image will be used for processing.")
    else:
        print("\nNo images found in 'images/' folder.")
        print("A test image will be created automatically.")
    
    print("\n" + "=" * 70)
    
    # Confirm
    response = input("\nStart the project? (Y/N): ").strip().upper()
    if response != 'Y':
        print("Project cancelled.")
        return
    
    # Run project
    project.run_complete_project()
    
    print("\n" + "=" * 70)
    print("THANK YOU FOR USING THE COMPUTER VISION PROJECT!")
    print("=" * 70)

if __name__ == "__main__":
    main()