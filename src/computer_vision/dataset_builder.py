import cv2
from pathlib import Path

def split_image_grid(image_path, output_folder, class_name,
                     rows=5, cols=5):

    image = cv2.imread(str(image_path))

    if image is None:
        print("Failed to load image")
        return

    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)

    height, width = image.shape[:2]

    cell_height = height // rows
    cell_width = width // cols
    
    image_count = 0
    padding = 8

    for row in range(rows):
        for col in range(cols):

            y1 = row * cell_height + padding
            y2 = (row + 1) * cell_height - padding

            x1 = col * cell_width + padding
            x2 = (col + 1) * cell_width - padding

            cropped_image = image[y1:y2, x1:x2]
            
            image_count += 1

            filename = f"{class_name}_{image_count:03d}.jpg"

            output_path = output_folder / filename

            cv2.imwrite(str(output_path), cropped_image)

            print(f"Saved: {filename}")
            
    print(f"Total images extracted: {image_count}")
    

if __name__ == "__main__":
    
    classes = [
        "spanner",
        "screwdriver",
        "pliers",
        "background"
    ]
    
    for class_name in classes:
    
        split_image_grid(
            image_path=f"data/raw/{class_name}_grid.png",
            output_folder=f"data/training/{class_name}",
            class_name=class_name
        )