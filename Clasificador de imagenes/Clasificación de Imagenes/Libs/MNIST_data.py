# === MNIST_data.py ===
import os
import cv2
import numpy as np

def load_MNIST_dataset(dataset, path):
    root = os.path.join(path, dataset)
    # chỉ lấy thư mục con (bỏ .DS_Store, file lạ)
    labels = [d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))]

    X, y = [], []
    for label in labels:
        class_dir = os.path.join(root, label)
        for file in os.listdir(class_dir):
            img_path = os.path.join(class_dir, file)
            if not os.path.isfile(img_path):
                continue
            image = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
            if image is None:
                continue
            X.append(image)
            y.append(label)
    return np.array(X), np.array(y).astype('uint8')


def create_data_MNIST(path):
    """
    Ví dụ path:
    /Users/tranvantien/.../ProjectAI/Fashion_Mnist_Images
    (bên trong có train/0..9 và test/0..9)
    """
    X, y = load_MNIST_dataset('train', path)
    X_test, y_test = load_MNIST_dataset('test', path)
    return X, y, X_test, y_test

# Scale range từ 0-255 về [-1, 1]
def scale(X, min_val, max_val):
    # Giữ giao diện hàm theo tài liệu gốc; min_val, max_val không dùng trong công thức này
    return (X.astype(np.float32) - 127.5) / 127.5

def flatten(X):
    return X.reshape((X.shape[0], -1))

def shuffle(X, y):
    keys = np.arange(X.shape[0])
    np.random.shuffle(keys)
    return X[keys], y[keys]
