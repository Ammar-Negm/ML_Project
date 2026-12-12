
import cv2
import numpy as np

from skimage.feature import local_binary_pattern
from skimage.feature import hog


def extract_hsv_features(images, bins=32):
    features = []

    for image in images:
        hsv_image = cv2.cvtColor(
            (image * 255).astype(np.uint8),
            cv2.COLOR_RGB2HSV
        )

        hist_h = cv2.calcHist([hsv_image], [0], None, [bins], [0, 180])
        hist_s = cv2.calcHist([hsv_image], [1], None, [bins], [0, 256])
        hist_v = cv2.calcHist([hsv_image], [2], None, [bins], [0, 256])

        hist_h = cv2.normalize(hist_h, hist_h).flatten()
        hist_s = cv2.normalize(hist_s, hist_s).flatten()
        hist_v = cv2.normalize(hist_v, hist_v).flatten()

        features.append(np.concatenate([hist_h, hist_s, hist_v]))

    return np.array(features, dtype=np.float32)


def extract_lbp_features(images, P=8, R=1):
    features = []

    for image in images:
        gray_image = cv2.cvtColor(
            (image * 255).astype(np.uint8),
            cv2.COLOR_RGB2GRAY
        )

        lbp_image = local_binary_pattern(
            gray_image, P, R, method="uniform"
        )

        n_bins = P + 2

        hist, _ = np.histogram(
            lbp_image.ravel(),
            bins=np.arange(0, n_bins + 1),
            range=(0, n_bins)
        )

        hist = hist.astype(np.float32)
        hist /= (hist.sum() + 1e-7)

        features.append(hist)

    return np.array(features, dtype=np.float32)


def extract_hog_features(images):
    features = []

    for image in images:
        gray_image = cv2.cvtColor(
            (image * 255).astype(np.uint8),
            cv2.COLOR_RGB2GRAY
        )

        hog_features = hog(
            gray_image,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            feature_vector=True
        )

        features.append(hog_features)

    return np.array(features, dtype=np.float32)


def hsv_joint(images):
    all_features = []

    for image in images:
        image = (image * 255).round().astype(np.uint8)

        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)

        features = cv2.calcHist(
            [hsv],
            [0, 1, 2],
            None,
            [16, 4, 4],
            [0, 180, 0, 256, 0, 256]
        ).flatten()

        features /= (features.sum() + 1e-7)
        features = np.sqrt(features)

        all_features.append(features)

    return np.array(all_features, dtype=np.float32)


def hsv_regions(images, bins=(8, 4, 4)):
    all_features = []

    for image in images:
        image = (image * 255).round().astype(np.uint8)

        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)

        H, W = hsv.shape[:2]

        center = hsv[
            H // 4: 3 * H // 4,
            W // 4: 3 * W // 4
        ]

        features = []

        for region in (hsv, center):
            hist = cv2.calcHist(
                [region],
                [0, 1, 2],
                None,
                list(bins),
                [0, 180, 0, 256, 0, 256]
            ).flatten()

            hist /= (hist.sum() + 1e-7)
            hist = np.sqrt(hist)

            features.append(hist)

        all_features.append(np.concatenate(features))

    return np.array(all_features, dtype=np.float32)


def lbp_grid(images, P=16, R=2, grid=(3, 3)):
    all_features = []

    n_bins = P + 2

    for image in images:
        image = (image * 255).round().astype(np.uint8)

        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

        lbp = local_binary_pattern(
            gray, P, R, method="uniform"
        )

        H, W = lbp.shape
        features = []

        for i in range(grid[0]):
            for j in range(grid[1]):
                cell = lbp[
                    i * H // grid[0]: (i + 1) * H // grid[0],
                    j * W // grid[1]: (j + 1) * W // grid[1]
                ]

                hist, _ = np.histogram(
                    cell,
                    bins=np.arange(n_bins + 1)
                )

                hist = hist / (hist.sum() + 1e-7)
                features.append(np.sqrt(hist))

        all_features.append(np.concatenate(features))

    return np.array(all_features, dtype=np.float32)
