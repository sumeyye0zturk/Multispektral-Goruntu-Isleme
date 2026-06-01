import rasterio
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.cluster import KMeans


# 1. UPLOAD DATA 


image_path = "multispectral.tif"

with rasterio.open(image_path) as src:
    red = src.read(1).astype(np.float32)
    green = src.read(2).astype(np.float32)
    blue = src.read(3).astype(np.float32)
    nir = src.read(4).astype(np.float32)

print("Image uploaded:", red.shape)


# 2. BAND IMAGES


fig, ax = plt.subplots(2, 2, figsize=(12, 10))

ax[0,0].imshow(red, cmap="Reds")
ax[0,0].set_title("Red Band")

ax[0,1].imshow(green, cmap="Greens")
ax[0,1].set_title("Green Band")

ax[1,0].imshow(blue, cmap="Blues")
ax[1,0].set_title("Blue Band")

ax[1,1].imshow(nir, cmap="gray")
ax[1,1].set_title("NIR Band")

for a in ax.flatten():
    a.axis("off")

plt.tight_layout()
plt.show()


# 3. RGB COMPOSITE


rgb = np.dstack((red, green, blue))

rgb_norm = (rgb - rgb.min()) / (rgb.max() - rgb.min())

plt.figure(figsize=(8,8))
plt.imshow(rgb_norm)
plt.title("RGB Composite")
plt.axis("off")
plt.show()


# 4. DATA PREPARATION FOR K-MEANS


rows, cols = red.shape

X = np.stack([red, green, blue, nir], axis=2)
X = X.reshape(-1, 4)

# normalize 
X = (X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0))


# 5. K-MEANS (k=5)


kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
labels = kmeans.fit_predict(X)

classified = labels.reshape(rows, cols)

plt.figure(figsize=(8,8))
plt.imshow(classified, cmap="tab10")
plt.title("K-Means Classification (k=5)")
plt.axis("off")
plt.colorbar()
plt.show()


# 6. CORRELATION MATRIX


sample = X[np.random.choice(X.shape[0], 50000, replace=False)]

df = pd.DataFrame(sample, columns=["Red","Green","Blue","NIR"])

corr = df.corr()

plt.figure(figsize=(8,6))
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Matrix")
plt.show()


# 7. NDVI


ndvi = (nir - red) / (nir + red + 1e-10)

plt.figure(figsize=(8,8))
plt.imshow(ndvi, cmap="RdYlGn")
plt.colorbar()
plt.title("NDVI")
plt.axis("off")
plt.show()


# 8. SAVE


plt.imsave("kmeans_result.png", classified, cmap="tab10")
plt.imsave("ndvi_result.png", ndvi, cmap="RdYlGn")

print("All outputs have been generated!")