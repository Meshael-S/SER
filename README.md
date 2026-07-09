# Speech Emotion Recognition (SER) 

## Description

Speech emotion recognition (SER) enables intelligent systems to infer affective states from vocal signals, supporting more responsive and empathetic communication. 
This project investigates a deep learning-based SER framework by automatically detecting and quantifying emotions in a benchmark-based experimental setting. Two tasks were examined: multiclass emotion recognition (angry, sad, happy, and neutral) and binary classification using a valence-derived satisfaction proxy. Acoustic features, including mel-frequency cepstral coefficients (MFCC), zero-crossing rate (ZCR), and root mean square (RMS) energy, were extracted from speech signals. Then, they were classified using convolutional neural network (CNN), long short-term memory (LSTM), random forest (RF), and k-nearest neighbors (KNN) models. Experiments were conducted on four publicly available emotional speech datasets: RAVDESS, TESS, CREMA-D, and SAVEE. 


Two related experiments are provided as Jupyter notebooks, both following the same pipeline (data loading → feature extraction → modeling → evaluation) but framing the classification problem differently:

- **`multiclass emotion recognition.ipynb`** — Classifies speech into **4 emotion classes**: `angry`, `happy`, `sad`, `neutral`.
- **`binary classification using a valence-derived satisfaction.ipynb`** — Reframes the same emotions into a **binary customer-satisfaction problem**: `satisfied` (happy, neutral) vs. `unsatisfied` (angry, sad, fear, disgust), which is more directly actionable for a communication support use case.

Each notebook trains and compares four models — Random Forest (RF), K-Nearest Neighbors (KNN), a 1D Convolutional Neural Network (CNN), and an LSTM — and reports accuracy, F1-score, precision, recall, and confusion matrices for each.

## Dataset Information

Four publicly available, widely-cited emotional speech datasets (sourced from Kaggle, `.wav` audio format) are combined into a single unified dataset:

| Dataset | Classes (native) | # Audio Files | # Actors |
|---|---|---|---|
| **RAVDESS** | Neutral, Calm, Happy, Sad, Angry, Fearful, Surprised, Disgusted (8) | 1,440 | 24 (12F / 12M) |
| **TESS** | Anger, Disgust, Fear, Happiness, Pleasant Surprise, Sadness, Neutral (7) | 2,800 | 2 (Female only) |
| **CREMA-D** | Neutral, Happiness, Anger, Disgust, Fear, Sadness (6) | 7,443 | 91 |
| **SAVEE** | Neutral, Anger, Disgust, Fear, Happiness, Sadness, Surprise (7) | 480 | 4 (Male only) |

**Label mapping used in the notebooks:**

- *Experiment One (4-class):* each dataset's native emotion labels are mapped down to `angry`, `happy`, `sad`, or `neutral` (e.g. disgust/fear → angry; surprise → happy).
- *Experiment Two (binary):* the same underlying emotions are instead mapped to `satisfied` (happy, neutral, surprise) or `unsatisfied` (angry, sad, fear, disgust).

After mapping, class imbalance is corrected via **resampling** (oversampling/undersampling to the size of the smallest class) so all classes are equally represented before feature extraction.

The datasets themselves are **not included** in this repository — the notebooks expect them to be uploaded as ZIP files to Google Drive and accessed via Google Colab (`drive.mount`). You will need to download RAVDESS, TESS, CREMA-D, and SAVEE separately (e.g., from Kaggle) and place them at the paths referenced in the notebook (or edit the paths to point to your own copies).

## Code Information

Both notebooks follow the same CRISP-DM-style structure:

1. **Problem Understanding** — problem framing and goals.
2. **Data Understanding** — dataset description and attributes.
3. **Data Preparation**
   - Mel spectrogram and MFCC visualization.
   - Data augmentation: noise injection and time-shifting.
   - Feature extraction: Zero Crossing Rate (ZCR), Root Mean Square Energy (RMSE), and MFCCs, extracted from both original and noise-augmented audio.
   - Handling missing values, one-hot encoding of labels, and an 80/20 train-test split.
4. **Modeling** — four classifiers are trained and compared:
   - Random Forest (scikit-learn)
   - K-Nearest Neighbors (scikit-learn)
   - 1D Convolutional Neural Network (Keras/TensorFlow)
   - LSTM network (Keras/TensorFlow)
5. **Evaluation** — accuracy, F1-score, precision, recall, confusion matrices, and training/validation accuracy & loss curves for each model.

| File | Task | Output classes |
|---|---|---|
| `Experiment_one.ipynb` | Multi-class emotion classification | 4 (angry, happy, sad, neutral) |
| `Experiment_two.ipynb` | Binary satisfaction classification | 2 (satisfied, unsatisfied) |

## Usage Instructions

1. Obtain the four datasets (RAVDESS, TESS, CREMA-D, SAVEE) as `.zip` files.
2. Upload the ZIP files to a Google Drive account (default expected paths, editable in the notebook):
   - `/content/drive/MyDrive/RAVDESS.zip`
   - `/content/drive/MyDrive/TESS.zip`
   - `/content/drive/MyDrive/SAVEE.zip`
   - `/content/drive/MyDrive/CREMAD-D.zip`
3. Open the notebook in **Google Colab** (recommended, since it uses `drive.mount` and benefits from free GPU access for the CNN/LSTM models). If running locally or elsewhere, replace the Google Drive mounting/extraction cells with local file paths to the extracted dataset folders.
4. Run all cells top to bottom. The pipeline will:
   - Extract the ZIP files and build a unified labeled dataframe of file paths and emotions.
   - Perform EDA (class balance, null/duplicate checks).
   - Balance classes via resampling.
   - Extract audio features (ZCR, RMSE, MFCC) for original and augmented audio, saving them to `emotion.csv`.
   - Train and evaluate RF, KNN, CNN, and LSTM models.
5. Choose `Experiment_one.ipynb` for the 4-emotion classification task, or `Experiment_two.ipynb` for the binary satisfied/unsatisfied classification task.

## Requirements

- Python 3.8 (Google Colab environment recommended)
- `numpy`, `pandas`
- `scikit-learn`
- `librosa` (audio loading, feature extraction, MFCC/mel-spectrogram/waveform display)
- `matplotlib`, `seaborn` (plotting)
- `tensorflow` / `keras` (CNN and LSTM models)
- `IPython` (audio playback in notebook)
- `tqdm` (progress bars)
- Google Colab's `google.colab.drive` module (only needed if running on Colab with Drive-hosted data)

Install core dependencies with:
```bash
pip install numpy pandas scikit-learn librosa matplotlib seaborn tensorflow tqdm
```

## Methodology

1. **Label mapping** — Native dataset emotion labels are consolidated into a common label set (4-class or binary, depending on the experiment).
2. **Class balancing** — Resampling (with replacement) equalizes class sizes prior to feature extraction to reduce model bias toward majority classes.
3. **Feature extraction** — For each audio clip (2.5s window, 0.6s offset), the notebook extracts:
   - Zero Crossing Rate (ZCR)
   - Root Mean Square Energy (RMSE)
   - MFCCs (Mel-Frequency Cepstral Coefficients)
   
   Features are extracted from both the original clip and a noise-augmented version to increase training data and robustness.
4. **Missing value handling** — Remaining NaNs in the extracted feature set are filled with 0.
5. **Encoding & split** — Labels are one-hot encoded; data is split 80/20 into train/test sets.
6. **Model training**:
   - RF and KNN are trained on the flattened feature vectors directly.
   - CNN and LSTM are trained on the same features reshaped into a 1D sequence format, with early stopping, learning-rate reduction, and model checkpointing callbacks.
7. **Evaluation** — Accuracy, classification reports (precision/recall/F1), and confusion matrices are produced for each model on the held-out test set.

**Reported results:**
- *Experiment One (4-class):* CNN performed best (~93% accuracy; F1 of 0.91–0.94 per class), followed by LSTM (~76%), KNN (~61%), and RF (~53%).
- *Experiment Two (binary):* CNN again performed best (~95% accuracy; F1 of 0.96 for both classes), with RF outperforming LSTM in this simplified binary setting.

## Citations

The datasets used are publicly available and commonly cited in speech emotion recognition research:
- **RAVDESS** — Ryerson Audio-Visual Database of Emotional Speech and Song
- **TESS** — Toronto Emotional Speech Set
- **CREMA-D** — Crowd-sourced Emotional Multimodal Actors Dataset
- **SAVEE** — Surrey Audio-Visual Expressed Emotion database

The RAVDESS  can be accessed at https://zenodo.org/records/1188976
The TESS is available from the University of Toronto’s T-Space repository at 
https://borealisdata.ca/dataset.xhtml?persistentId=doi:10.5683/SP2/E8H2MF 
The CREMA-D is available at 
https://github.com/CheyneyComputerScience/CREMA-D
The SAVEE dataset can be requested for research purposes by registering at 
https://personalpages.surrey.ac.uk/p.jackson/SAVEE/Register.html 


## License & Contribution Guidelines

No explicit license is specified in the original notebooks. 
