import cv2
import numpy as np

def process_csv_as_image(csv_file):
    """
    Reads data from a CSV file, creates an image representation, and saves it locally.

    Args:
        csv_file (str): Path to the CSV file.
    """

    try:
        # Read the CSV file
        data = np.genfromtxt(csv_file, delimiter=',', dtype=float)

        # Determine the dimensions of the image based on the data
        rows, cols = data.shape
        
        # Normalize the data to the range [0, 255]
        normalized_data = ((data - data.min()) / (data.max() - data.min()) * 255).astype(np.uint8)

        # Create an image from the normalized data
        image = normalized_data.reshape((rows, cols))

        # Save the image
        filename = "output_image.png"
        cv2.imwrite(filename, image)

        print(f"Image saved to {filename}")

    except FileNotFoundError:
        print(f"Error: CSV file '{csv_file}' not found.")
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == '__main__':
    # Replace 'abc.csv' with the actual path to your CSV file
    csv_file_path = 'abc.csv'
    process_csv_as_image(csv_file_path)
