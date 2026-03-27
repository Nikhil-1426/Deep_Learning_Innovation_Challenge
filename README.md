 # Climate-Sentinel: Spatio-Temporal Hybrid for Extreme Weather Anomaly Prediction

This project implements **Climate-Sentinel**, a compact deep-learning pipeline that fuses **satellite-like radar images** (spatial) with **temperature time-series** (temporal) to detect and forecast **extreme weather anomalies**.  

The core work lives in the notebook `Deep_Learning_Innovation_Challenge_[23BAI1199].ipynb` and is summarized by the high-level architecture in `assets/d__Users_Nikhil_Nikhil_Data_Academics_Winter_Semester_2026_Deep_Learning_Lab_Deep_Learning_Innovation_Challenge_architecture.png`.

---

## 1. Problem & Motivation

Extreme weather events such as heatwaves are rare but high-impact. Traditional models either:
- Look only at **time-series signals** (e.g., temperatures), or
- Focus on **spatial patterns** in satellite imagery.

Climate-Sentinel aims to:
- **Fuse spatio-temporal information** (radar-like sequences + temperature traces).
- Learn a **compact latent representation** of radar sequences via a VAE-style encoder.
- Use that latent sequence, together with temperature history, to **forecast temperature** and **highlight anomalies** (points that deviate sharply from normal dynamics).

Key goals:
- Low-parameter, resource-friendly architecture.
- Robust to class imbalance between normal and rare extreme events.
- Interpretable via reconstruction and forecast error.

---

## 2. Dataset & Synthetic Scenario

The notebook uses a **synthetic dataset** to emulate a multimodal climate setting:

1. **Temporal signal**  
   - Univariate temperature series `temperature_data` over a range of time steps.  
   - Base pattern: smooth sinusoidal seasonal behavior.  
   - **Anomalies** are injected at chosen indices (e.g., `anomaly_indices = [150, 300, 450]`) by adding a large positive spike (e.g., +20°C) to simulate heatwaves.

2. **Spatial signal (radar-like images)**  
   - `spatial_data` is a sequence of small images (e.g., `64x64` RGB-like channels) per time step, representing simplified satellite/radar snapshots.  
   - Around anomaly points, the image patterns are perturbed to mimic storm/heatwave signatures.

3. **Sequences for modeling**  
   - A **sequence length** `seq_length` (e.g., 30) defines how many consecutive frames form a training example.  
   - For each sequence:
     - Input 1: a stack of `seq_length` spatial frames (`img_seq`).  
     - Input 2: the corresponding `seq_length` temperature values (`sensor_seq`).  
     - Target: the next-step or aligned temperature value (`temp_targets`).

The EDA section visualizes:
- The **raw temperature time series** with highlighted anomalous spikes.  
- The **temperature distribution**, showing strong **class imbalance** between normal and extreme values.  
- Example **spatial frames** before/during anomalies to give intuition about the image modality.

---

## 3. Preprocessing Pipeline

The preprocessing block in the architecture diagram corresponds to:

1. **Series windowing**  
   - Convert the long temperature series into overlapping windows of length `seq_length`.
   - Same windowing applied to the radar frames so that each example is `(img_seq, sensor_seq) -> temp_target`.

2. **Scaling / normalization**  
   - Temperature values may be normalized (e.g., min-max or z-score) for stable training.
   - Image tensors are scaled to `[0, 1]` or `[-1, 1]`.

3. **Train/validation split**  
   - The dataset is split into training and validation subsets, keeping temporal structure intact.

These steps prepare the data for the hybrid model so that both modalities are aligned in time.

---

## 4. Model Architecture: Climate-Sentinel

The central model class in the notebook is `ClimateSentinel(Model)`, a hybrid network combining:

### 4.1 Image Encoder (Pretrained CNN Backbone)

- Uses a **pretrained MobileNetV2** encoder on each radar frame to extract **compact feature maps**.  
- The CNN can be partially or fully frozen to reduce training cost, acting as a strong prior for visual pattern extraction.  
- Output: for each time step in the sequence, a feature vector representing the corresponding radar frame.

### 4.2 Variational Autoencoder (VAE) Bottleneck

- The image features are passed through dense layers to produce:
  - Mean vector `mu`
  - Log-variance vector `log_var`
- A latent vector `z` is sampled via the **reparameterization trick**:
  - `z = mu + eps * exp(0.5 * log_var)`
- This VAE-like bottleneck:
  - Forces the model to learn a **smooth, disentangled latent space** of radar patterns.
  - Provides a **natural anomaly score** via reconstruction error and KL divergence.

### 4.3 Sequence Modeling with Stacked RNN

- For each sequence, the latent vectors (one per frame) form a **latent sequence**.  
- A **stacked RNN** (e.g., LSTM/GRU layers) is applied:
  - Captures temporal dynamics of evolving radar patterns.
  - Produces a **temporal embedding** summarizing the sequence.

### 4.4 Sensor Fusion & Regression Head

- The temporal embedding from the radar stream is fused with the **temperature sensor sequence**:
  - Concatenation or fusion via dense layers or attention (depending on exact implementation details in the notebook).  
- A final set of dense layers predict the **temperature target**:
  - Output: a scalar (regression) prediction per sequence.

### 4.5 Decoder & Reconstruction (VAE)

- A decoder network maps the latent representation back to images:
  - Enables **reconstruction of radar frames** from the latent code.  
  - Supports qualitative inspection: original vs reconstructed radar images.
- The reconstruction error complements forecast error as another view of anomalies.

Together, these components correspond to the *Model Architecture* panel in the diagram:  
sensor sequence branch + radar/VAE branch -> fusion -> regression head + decoder.

---

## 5. Training Setup

The **training loop** in the notebook corresponds to:

1. **Compilation**
   - Optimizer: `Adam` (e.g., `learning_rate=0.005`).  
   - Loss: primarily **Mean Squared Error (MSE)** between predicted and true temperature values.  
   - The VAE component can also include:
     - Reconstruction loss on images.
     - KL divergence term between latent distribution and prior.

2. **Fitting**
   - Model is trained on `[img_seq, sensor_seq]` to predict `temp_targets`.  
   - Uses a small `batch_size` (e.g., 16) and a modest number of epochs (e.g., 20–30) due to synthetic scale.  
   - A `validation_split` is used to track overfitting and generalization.

3. **Observations**
   - Training and validation MSE typically **drop quickly** within the first few epochs.  
   - This demonstrates that the architecture is expressive enough to capture the synthetic dynamics while remaining computationally efficient.

---

## 6. Evaluation & Visualizations

The notebook includes multiple visual checks that align with the *Simulation & Evaluation* section of the architecture diagram:

1. **Loss curves**
   - Plot of `history.history['loss']` vs `history.history['val_loss']`.  
   - Used to check for convergence and overfitting.

2. **Forecast vs true temperature**
   - Compare predicted temperatures against ground-truth for a held-out window (e.g., last 50 points).  
   - Visualizes how well the model tracks normal patterns and anomalous spikes.

3. **VAE reconstruction quality**
   - Original radar frames vs reconstructed frames from the decoder.  
   - Good reconstructions on normal patterns, with larger errors for anomalous frames, support anomaly detection via reconstruction error.

4. **Qualitative anomaly reasoning**
   - By jointly inspecting:
     - Temperature spikes,
     - Forecast residuals (prediction error),
     - Image reconstruction error,  
   - The model can highlight time steps that are *unlikely* under the learned dynamics.

---

## 7. End-to-End Pipeline (Architecture Diagram)

The `architecture.png` diagram can be read from top to bottom as:

1. **Context / Literature (left sidebar)**  
   - Mentions related ideas: probabilistic forecasting, VAE-based generative modeling, multimodal learning, and reconstruction-based anomaly detection.

2. **Dataset (top center)**  
   - Synthetic climate data:
     - Time-series temperature signal with rare anomalies.  
     - Radar-like satellite image sequences aligned with the time-series.  

3. **Preprocessing (light green block)**  
   - Windowing of both modalities into aligned sequences.  
   - Basic scaling/normalization.  

4. **Model Architecture (main purple block)**  
   - **Temperature branch**: LSTM layers process the temperature sequence.  
   - **Image branch**: MobileNetV2 + VAE encoder process each satellite frame.  
   - **Fusion**: sequence embeddings are combined and passed through dense layers.  
   - **Outputs**:
     - Temperature forecast / anomaly score.  
     - VAE-based reconstruction of input images.

5. **Training Loop (left bottom)**  
   - Import libraries, instantiate model, compile with chosen optimizer and loss, then fit on synthetic data.  
   - Emphasizes efficient training under resource constraints.

6. **Simulation & Evaluation (right bottom)**  
   - Generate predictions and reconstructions.  
   - Plot loss curves, forecast vs ground truth, and original vs reconstructed radar frames.  
   - Discuss how the model behavior aligns with anomaly detection goals.

---

## 8. How to Run the Notebook

1. **Environment**
   - Python 3.x  
   - Recommended packages:
     - `tensorflow` / `tensorflow-gpu`  
     - `numpy`  
     - `matplotlib`  
     - `jupyter` or `jupyterlab`

2. **Steps**
   1. Launch Jupyter in the project directory:
      - `jupyter notebook`  
   2. Open `Deep_Learning_Innovation_Challenge_[23BAI1199].ipynb`.  
   3. Run cells from top to bottom:
      - EDA and synthetic data generation.  
      - Model definition (`ClimateSentinel`).  
      - Compilation and training.  
      - Evaluation and visualization cells.

3. **Notes**
   - The dataset is generated on the fly; no external files are required.  
   - Training time and memory usage are modest, suitable for a typical laptop GPU or even CPU with enough time.

---

## 9. Extensions and Future Work

Potential directions to extend Climate-Sentinel:

1. **Real-world data integration**
   - Replace synthetic signals with real satellite products and sensor networks.  
   - Handle missing data, irregular sampling, and noise.

2. **Stronger anomaly scoring**
   - Combine:
     - Forecast residuals,  
     - Image reconstruction error,  
     - Latent-space density (e.g., distance from typical latent codes).  
   - Calibrate thresholds for operational alerts.

3. **Explainability**
   - Saliency/attention maps on radar frames to localize anomaly-driving regions.  
   - Feature importance analysis on sensor inputs.

4. **Deployment**
   - Export to a lightweight runtime (e.g., TensorFlow SavedModel) for batch or streaming inference.  
   - Integrate into dashboards for climate monitoring.


