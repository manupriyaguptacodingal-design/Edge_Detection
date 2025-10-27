import cv2
import numpy as np
import matplotlib.pyplot as plt

def display_image(title, image):
    """Utility function to display an image."""
    plt.figure(figsize=(8, 8))
    if len(image.shape) == 2:  # Grayscale image
        plt.imshow(image, cmap='gray')
    else:
        # Color image
        plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.title(title)
    plt.axis('off')
    plt.show()

def interactive_edge_detection(image_path):
    """Interactive activity for edge detection and filtering."""
    image = cv2.imread(image_path)
    if image is None:
        print("Error: Image not found!")
        return

    # Convert to grayscale
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    display_image("Original Grayscale Image", gray_image)

    while True:
        print("\nSelect an option:")
        print("1. Sobel Edge Detection")
        print("2. Canny Edge Detection")
        print("3. Laplacian Edge Detection")
        print("4. Gaussian Smoothing")
        print("5. Median Filtering")
        print("6. Exit")

        choice = input("Enter your choice (1-6): ")

        if choice == '1':
            # Sobel Edge Detection
            sobelx = cv2.Sobel(gray_image, cv2.CV_64F, 1, 0, ksize=3)
            sobely = cv2.Sobel(gray_image, cv2.CV_64F, 0, 1, ksize=3)
            sobel_combined = np.sqrt(sobelx**2 + sobely**2)
            display_image("Sobel Edge Detection", sobel_combined)
            
        elif choice == '2':
            # Canny Edge Detection
            edges = cv2.Canny(gray_image, 100, 200)
            display_image("Canny Edge Detection", edges)
            
        elif choice == '3':
            # Laplacian Edge Detection
            laplacian = cv2.Laplacian(gray_image, cv2.CV_64F)
            display_image("Laplacian Edge Detection", np.absolute(laplacian))
            
        elif choice == '4':
            # Gaussian Smoothing
            gaussian = cv2.GaussianBlur(gray_image, (5, 5), 0)
            display_image("Gaussian Smoothing", gaussian)
            
        elif choice == '5':
            # Median Filtering
            median = cv2.medianBlur(gray_image, 5)
            display_image("Median Filtering", median)
            
        elif choice == '6':
            print("Exiting...")
            break
            
        else:
            print("Invalid choice. Please select a number between 1 and 6.")
# Provide the path to an image for the activity
interactive_edge_detection('example.jpg')