import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.preprocessing import StandardScaler

IMAGE_FOLDER = "images/images"
CSV_PATH = "annotations.csv"

LBP_RADIUS = 1
LBP_POINTS = 8 * LBP_RADIUS

GLCM_DISTANCES = [1]
GLCM_ANGLES = [0, np.pi/4, np.pi/2, 3*np.pi/4]

def extract_glcm_features(gray_image):
    glcm = graycomatrix(
        gray_image,
        distances=GLCM_DISTANCES,
        angles=GLCM_ANGLES,
        levels=256,
        symmetric=True,
        normed=True
    )

    contrast = graycoprops(glcm, 'contrast').mean()
    homogeneity = graycoprops(glcm, 'homogeneity').mean()
    energy = graycoprops(glcm, 'energy').mean()
    entropy = -np.sum(glcm * np.log2(glcm + 1e-10))

    return [contrast, homogeneity, energy, entropy]

def extract_lbp_features(gray_image):
    lbp = local_binary_pattern(
        gray_image,
        LBP_POINTS,
        LBP_RADIUS,
        method="uniform"
    )

    n_bins = int(lbp.max() + 1)
    hist, _ = np.histogram(lbp, bins=n_bins, range=(0, n_bins), density=True)

    return hist.tolist()

data = pd.read_csv(CSV_PATH)
data.columns = data.columns.str.strip()

X_train, y_train = [], []
X_test, y_test = [], []

for _, row in data.iterrows():
    image_name = row["Image Name"].strip()  # uklanja razmake
    img_path = os.path.join(IMAGE_FOLDER, image_name)

    if not os.path.exists(img_path):
        print(f"Slika ne postoji: {img_path}")
        continue

    image = cv2.imread(img_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    glcm_features = extract_glcm_features(gray)
    lbp_features = extract_lbp_features(gray)

    features = glcm_features + lbp_features

    label_name = row["Majority Vote Label"].strip()  # uklanja razmake
    label = 1 if label_name == "SSA" else 0

    partition = row["Partition"].strip().lower()  # uklanja razmake i pretvara u lowercase

    if partition == "train":
        X_train.append(features)
        y_train.append(label)
    elif partition == "test":
        X_test.append(features)
        y_test.append(label)


X_train = np.array(X_train)
X_test = np.array(X_test)

y_train = np.array(y_train)
y_test = np.array(y_test)

scaler = StandardScaler()

print("Train samples:", len(X_train))
print("Test samples:", len(X_test))

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

svm = SVC(kernel="rbf", C=1.0, gamma="scale")
svm.fit(X_train, y_train)

y_pred = svm.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.4f}")

cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Benign (HP)", "Malignant (SSA)"]
)
disp.plot(cmap="Blues")
plt.show()
