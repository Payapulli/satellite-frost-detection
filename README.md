# Satellite Frost Detection using Deep Learning

A computer vision project that detects frost patterns in satellite imagery using advanced deep learning techniques. This project demonstrates state-of-the-art CNN architectures including EfficientNet, ResNet, and VGG for automated environmental monitoring and agricultural applications.

## 🛰️ Project Overview

This project addresses a critical environmental monitoring challenge: automated detection of frost patterns in satellite imagery to support agricultural planning and climate monitoring. Using high-resolution satellite data, we build deep learning models to classify frost vs. non-frost regions, enabling automated environmental analysis at scale.

## 📊 Dataset

- **Source**: Satellite imagery dataset with frost/non-frost labels
- **Image Resolution**: 299x299 pixels (optimized for Inception v3)
- **Format**: RGB satellite imagery tiles
- **Classes**: Binary classification (frost vs. non-frost)
- **Data Split**: Train/Validation/Test sets with predefined splits
- **Preprocessing**: Normalized pixel values (0-1 range)

### Data Structure
- **Tiles Directory**: Contains satellite image patches
- **Labels Directory**: Contains corresponding frost classifications
- **Split Files**: Predefined train/validation/test image IDs
- **Image Format**: PNG files with RGB channels

## 🛠️ Technical Approach

### Data Preprocessing
- **Image Loading**: Efficient TensorFlow data pipeline
- **Normalization**: Pixel value scaling to [0,1] range
- **Data Augmentation**: TensorFlow Addons for enhanced training
- **Batch Processing**: Optimized batch loading with AUTOTUNE
- **Memory Management**: Efficient data streaming for large datasets

### Deep Learning Models

1. **Convolutional Neural Networks (CNN)**
   - **Custom CNN Architecture**: Conv2D, MaxPooling2D, BatchNormalization
   - **Regularization**: Dropout layers and L2 regularization
   - **Activation Functions**: ReLU activation with Global Average Pooling
   - **Optimization**: Adam optimizer with learning rate scheduling

2. **Transfer Learning Models**
   - **EfficientNetB0**: State-of-the-art efficiency-accuracy trade-off
   - **ResNet50**: Residual learning for deep feature extraction
   - **VGG16**: Classic CNN architecture for comparison
   - **Fine-tuning**: Custom classification heads for frost detection

3. **Training Strategy**
   - **Early Stopping**: Prevents overfitting with patience monitoring
   - **Model Checkpointing**: Saves best models during training
   - **Cross-validation**: Robust performance estimation
   - **Hyperparameter Tuning**: Grid search for optimal parameters

### Model Evaluation
- **Precision, Recall, F1-Score**: Comprehensive classification metrics
- **Classification Report**: Detailed per-class performance analysis
- **Confusion Matrix**: Visual performance assessment
- **ROC Curves**: Threshold optimization analysis

## 📈 Key Insights

### Model Performance
- **EfficientNetB0**: Best efficiency-accuracy balance for satellite imagery
- **ResNet50**: Strong feature extraction capabilities
- **Custom CNN**: Competitive performance with lower computational cost
- **Transfer Learning**: Significant improvement over training from scratch

### Technical Achievements
- **Scalable Pipeline**: Handles large satellite imagery datasets efficiently
- **Memory Optimization**: Streaming data loading prevents memory overflow
- **Robust Preprocessing**: Handles various satellite image formats and qualities
- **Production Ready**: Modular code structure for deployment

## 🚀 Getting Started

### Prerequisites
- Python 3.8+
- TensorFlow 2.x
- GPU support recommended for training

### Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/satellite-frost-detection.git
cd satellite-frost-detection
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run the analysis:
```bash
jupyter notebook notebooks/satellite_frost_detection.ipynb
```

## 📁 Project Structure

```
satellite-frost-detection/
├── data/
│   ├── train_source_images.txt    # Training set image IDs
│   ├── val_source_images.txt      # Validation set image IDs
│   └── test_source_images.txt     # Test set image IDs
├── notebooks/
│   ├── satellite_frost_detection.ipynb  # Main analysis notebook
│   └── data_preprocessing.ipynb          # Data preprocessing pipeline
├── src/                         # Source code modules
├── results/                     # Generated plots and results
├── models/                      # Saved model files
├── requirements.txt             # Python dependencies
└── README.md                   # This file
```

## 🔍 Methodology Highlights

1. **Advanced CNN Architectures**: EfficientNet, ResNet, VGG implementations
2. **Transfer Learning**: Leveraging pre-trained models for satellite imagery
3. **Data Pipeline Optimization**: TensorFlow data API for efficient loading
4. **Regularization Techniques**: Dropout, BatchNorm, L2 regularization
5. **Model Comparison**: Comprehensive evaluation across multiple architectures

## 📊 Results Summary

### Model Performance Comparison
- **EfficientNetB0**: Highest accuracy with efficient inference
- **ResNet50**: Strong feature learning with residual connections
- **VGG16**: Baseline performance for comparison
- **Custom CNN**: Competitive results with lower complexity

### Technical Metrics
- **Training Efficiency**: Optimized data pipeline reduces training time
- **Memory Usage**: Streaming prevents OOM errors on large datasets
- **Model Size**: Efficient architectures for deployment
- **Inference Speed**: Real-time classification capabilities

## 🎯 Applications

- **Agricultural Monitoring**: Automated frost detection for crop management
- **Climate Research**: Large-scale environmental pattern analysis
- **Satellite Imagery Analysis**: Automated feature detection in remote sensing
- **Environmental Monitoring**: Real-time frost pattern tracking

## 👨‍💻 Author

**Joshua Payapulli**
- GitHub: [@Payapulli](https://github.com/Payapulli)
- USC ID: 3751786221

## 📚 References

- EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks
- ResNet: Deep Residual Learning for Image Recognition
- VGG: Very Deep Convolutional Networks for Large-Scale Image Recognition
- TensorFlow: Large-Scale Machine Learning on Heterogeneous Systems
