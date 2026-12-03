# MSBA 503 | Object detection and image brightness

This notebook compares pretrained YOLO11n and Faster R-CNN on ten Wikimedia Commons photos. It reports CPU runtime, object labels, counts, and confidence scores per image. It also measures mean grayscale brightness and compares the number of predictions in the darker and brighter halves of the sample.

## Run in Google Colab

1. Download `MSBA_503_Object_Detection_Colab.ipynb` and open it in Google Colab using a CPU runtime.
2. Use the ten linked JPG photos in `image_manifest.csv`. They show pets, bicycles, chairs, traffic, and pedestrians across bright and dark scenes. Download the original files from the linked source pages and save them under the corresponding manifest filenames.
3. Create `MSBA_503_Images.zip` with `image_manifest.csv` and the `images/` directory at the ZIP root. Place all ten JPG files in `images/`. If you already have the prepared ZIP, use it directly.
4. Run the setup cells and select the ZIP when prompted. Run the remaining cells to reproduce the tabulated results. Internet access is needed to install dependencies and download pretrained model weights.

## Comparison method

YOLO11n uses `yolo11n.pt` and a 640-pixel inference size. Faster R-CNN uses TorchVision's ResNet-50-FPN COCO V1 weights and default resizing. Both report predictions at a 0.50 confidence cutoff. After warm-up, the notebook runs each image three times per model and reports the median wall-clock time in milliseconds. Times include preprocessing, inference, and extracting results. Your runtime will depend on the Colab host.

The original run used four PyTorch CPU threads, PyTorch 2.14.1+cpu, TorchVision 0.29.1+cpu, Ultralytics 8.4.226, and pandas 2.2.3. Counts are model predictions. Brightness-group comparisons are descriptive.

## Image sources

See `image_manifest.csv` for the Wikimedia Commons source pages, which list the original creators and licenses.
