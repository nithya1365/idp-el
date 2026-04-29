import cv2
import numpy as np
import os
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

# image_folder = "./images"
# images = []

# for file in os.listdir(image_folder):
#     img = cv2.imread(os.path.join(image_folder, file))
#     images.append(img)

#if using 2 diff folder for normal and anomaly
image_folder = "./images"

normal_images = []
anomaly_images = []
labels = []

# normal
for file in sorted(os.listdir("./images/normal")):
    img = cv2.imread(os.path.join("./images/normal", file))
    if img is not None:
        normal_images.append(img)
        labels.append(1)

# anomaly
for file in sorted(os.listdir("./images/anomaly")):
    img = cv2.imread(os.path.join("./images/anomaly", file))
    if img is not None:
        anomaly_images.append(img)
        labels.append(-1)

images = normal_images + anomaly_images

#-------------------------------------
#greyscale
# gray_images = []

# for img in images:
#     gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
#     gray_images.append(gray)

#feature extraction
def extract_features(image_list):
    features = []

    for img in image_list:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        contrast = np.std(gray)

        edges = cv2.Canny(gray, 50, 150)
        edge_strength = np.mean(edges)

        fft = np.fft.fft2(gray)
        fft_shift = np.fft.fftshift(fft)
        magnitude = np.abs(fft_shift)
        fft_peak = np.max(magnitude)

        # new features
        Imax = np.max(gray)
        Imin = np.min(gray)
        visibility = (Imax - Imin) / (Imax + Imin + 1e-6)

        edge_density = np.sum(edges > 0) / edges.size

        features.append([contrast, edge_strength, fft_peak, visibility, edge_density])

    return np.array(features)

#extract fts of all imgs
features = extract_features(images)


#convert to excel and save dataset

df = pd.DataFrame(features, columns=["contrast", "edge_strength", "fft_peak", "visibility", "edge_density"])
print(df)
df.to_csv("dataset.csv", index=False)


#extract features of normla dataset for training
normal_features = extract_features(normal_images)


#scale data
scaler = StandardScaler()
normal_scaled = scaler.fit_transform(normal_features)

#train model

model = IsolationForest(contamination=0.2)
model.fit(normal_scaled)

#model trained!
#test on ALL img

scaled = scaler.transform(features)
predictions = model.predict(scaled)

for i in range(len(predictions)):
    actual = "NORMAL" if labels[i] == 1 else "ANOMALY"
    pred = "NORMAL" if predictions[i] == 1 else "ANOMALY"

    print(f"Image {i+1} → Actual: {actual} | Predicted: {pred}")



#testing only on anomalies

anom_features = extract_features(anomaly_images)
anom_scaled = scaler.transform(anom_features)
predictions_a = model.predict(anom_scaled)

for i, p in enumerate(predictions_a):
    if p == 1:
        print(f"Image {i+1} → NORMAL")
    else:
        print(f"Image {i+1} → ANOMALY")


#accuracy
correct = sum([1 for t, p in zip(labels, predictions) if t == p])
accuracy = correct / len(labels)

print(f"Accuracy: {accuracy:.2f}")

tp = sum(1 for t,p in zip(labels, predictions) if t==1 and p==1)
tn = sum(1 for t,p in zip(labels, predictions) if t==-1 and p==-1)
fp = sum(1 for t,p in zip(labels, predictions) if t==-1 and p==1)
fn = sum(1 for t,p in zip(labels, predictions) if t==1 and p==-1)

print("TP:", tp, "TN:", tn, "FP:", fp, "FN:", fn)

#show mistakes
for i, (t, p) in enumerate(zip(labels, predictions)):
    if t != p:
        print(f"Wrong prediction at Image {i+1}")


