# Learning Probability Density Function using GAN

- **Course:** UCS654 - Predictive Analytics using Statistics  
- **Assignment:** Assignment-4 (Learning PDF)  
- **Author:** Bhavya
- **Roll Number:** 102303560 

## Project Overview
This project implements a Generative Adversarial Network (GAN) to learn the probability density function (PDF) of a transformed NO₂ concentration variable. The GAN learns the distribution directly from 419,509 data samples without requiring knowledge of the analytical form.

---

## Dataset
- **Source**: India Air Quality Dataset (Kaggle)
- **Feature Used**: NO₂ concentration
- **Data Processing**: Missing values removed using `.dropna()`
- **Total Samples**: 419,509 valid NO₂ measurements
- **Data Type**: Converted to `float32` for PyTorch compatibility

---

## Step 1: Data Transformation
Each NO₂ value `x` is transformed into `z` using the formula:

```
z = x + aᵣ × sin(bᵣ × x)
```

**Where:**
- **aᵣ** = 0.5 × (r mod 7) = **1.0** (for r = 102303560)
- **bᵣ** = 0.3 × ((r mod 5) + 1) = **0.3** (for r = 102303560)
- **r** = University roll number (1023030560)

**Normalization**: The transformed data `z` is normalized using:
```python
z_norm = (z - z_mean) / z_std
```
This ensures stable training by keeping values in a standard range.

---

##  Step 2: GAN Architecture

### Generator Network
```
Input (1D noise) → Linear(1, 32) → ReLU
                 → Linear(32, 32) → ReLU
                 → Linear(32, 1) → Output
```
- **Input**: 1D Gaussian noise N(0,1)
- **Hidden Layers**: Two layers with 32 neurons each
- **Activation**: ReLU (Rectified Linear Unit)
- **Output**: Single continuous value representing a sample from learned distribution

### Discriminator Network
```
Input (1D sample) → Linear(1, 32) → LeakyReLU(0.2)
                  → Linear(32, 32) → LeakyReLU(0.2)
                  → Linear(32, 1) → Sigmoid → Output
```
- **Input**: 1D sample (real or generated)
- **Hidden Layers**: Two layers with 32 neurons each
- **Activation**: LeakyReLU with slope 0.2
- **Output Layer**: Sigmoid activation for probability output [0,1]

### Training Configuration

| **Parameter** | **Value** |
|---------------|-----------|
| Epochs | 4,000 |
| Batch Size | 128 |
| Loss Function | Binary Cross Entropy (BCE) |
| Optimizer | Adam |
| Learning Rate | 0.0002 |
| Device | CPU |

### Training Process
1. **Discriminator Training**:
   - Sample 128 real data points randomly
   - Generate 128 fake samples from noise
   - Train discriminator to classify real vs fake
   - Loss = BCE(D(real), 1) + BCE(D(fake), 0)

2. **Generator Training**:
   - Generate 128 new fake samples
   - Train generator to fool discriminator
   - Loss = BCE(D(fake), 1)

3. **Monitoring**: Loss values printed every 500 epochs

---

## Step 3: PDF Approximation

### Sample Generation
After training, 10,000 samples are generated from the trained generator.

### PDF Estimation Methods

**1. Histogram Comparison**
- 80 bins used for both real and generated data
- Density normalization applied (`density=True`)
- Overlapping histograms show close distribution match

**2. Kernel Density Estimation (KDE)**
- **Kernel**: Gaussian
- **Bandwidth**: 0.3
- **Sample Points**: 1,000 points across data range
- Produces smooth continuous PDF curve

---

##  Results

### Histogram Comparison
The overlapping histograms demonstrate that the GAN successfully learned the target distribution:

<img width="680" height="451" alt="Histogram Comparison" src="./Results/output.png" />

**Key Observations:**
- Real data (z): Shown with transparency (alpha=0.4)
- GAN samples: Shown with transparency (alpha=0.6)
- Distribution shapes closely match

### KDE Curve
The smooth KDE curve confirms accurate learning of the PDF:

<img width="707" height="470" alt="KDE PDF Estimation" src="./Results/output1.png" />

**Key Features:**
- Captures all major distribution modes
- Shows continuous probability density
- Validates GAN's capability to approximate unknown PDFs

---

##  Performance Analysis

| **Metric** | **Observation** |
|-----------|----------------|
| Training Epochs | 4,000 iterations completed |
| Sample Size | 10,000 generated samples |
| Distribution Matching | High visual similarity in histograms |
| Mode Coverage | All major peaks successfully captured |
| Training Stability | Losses converged without divergence |
| Smoothness | KDE curve is smooth and continuous |

**Training Output:**
```
Epoch 0 | D Loss: 1.4073 | G Loss: 0.5807
Epoch 500 | D Loss: 0.9067 | G Loss: 1.1997
Epoch 1000 | D Loss: 1.5422 | G Loss: 0.4997
Epoch 1500 | D Loss: 1.2831 | G Loss: 0.9316
Epoch 2000 | D Loss: 1.2622 | G Loss: 0.7505
Epoch 2500 | D Loss: 0.6345 | G Loss: 1.6120
Epoch 3000 | D Loss: 1.3957 | G Loss: 0.6694
Epoch 3500 | D Loss: 1.2968 | G Loss: 0.8943
```

---

## Key Observations

1. **Successful Learning**: The GAN successfully learned the complex transformed NO₂ distribution without any prior knowledge of its analytical form

2. **Stable Training**: Both generator and discriminator losses stabilized, indicating successful adversarial equilibrium

3. **Data Normalization**: Normalizing the transformed data (z) before training was crucial for stable GAN convergence

4. **Architecture Simplicity**: Despite simple architecture (2 hidden layers, 32 neurons each), the GAN captured the distribution effectively

5. **Practical Application**: Demonstrates GAN's utility for learning probability distributions when analytical PDFs are unknown

---
### Data Flow
```
CSV File → Pandas DataFrame → Extract NO₂ column
        → Remove NaN values → Apply transformation formula
        → Normalize data → Convert to PyTorch tensor
        → Train GAN → Generate samples → Estimate PDF
```

---

## Conclusion

This project successfully demonstrates that **Generative Adversarial Networks can effectively learn complex probability density functions purely from sample data**, without requiring knowledge of the underlying analytical distribution. 

The transformed NO₂ concentration data served as an excellent test case, showing that:

-  GANs can capture multimodal distributions
-  Simple neural network architectures can be sufficient for 1D distributions
- Normalization is critical for training stability
-  The learned distribution closely matches the empirical data

This approach has broad applications in scenarios where the PDF is unknown or too complex to model analytically, making GANs a powerful tool for distribution learning and generative modeling.
