import numpy as np 
import math 

# Lớp cơ sở Accuracy
class Accuracy: 
    def calculate(self, predictions, y): 
        # So sánh dự đoán với giá trị thật
        comparisons = self.compare(predictions, y) 
        # Tính độ chính xác trung bình
        accuracy = np.mean(comparisons) 
        return accuracy 

# Accuracy cho bài toán Hồi quy
class Accuracy_Regression(Accuracy): 
    def __init__(self): 
        self.precision = None 

    def init(self, y, reinit=False): 
        # Nếu chưa có precision hoặc cần reinit
        if self.precision is None or reinit: 
            self.precision = np.std(y) / 250 

    def compare(self, predictions, y): 
        return np.absolute(predictions - y) < self.precision 

# Accuracy cho bài toán Phân loại
class Accuracy_Categorical(Accuracy): 
    def init(self, y): 
        pass   # không cần init 

    def compare(self, predictions, y): 
        output = predictions  
        predictions = np.argmax(output, axis=1) 
        if len(y.shape) == 2: 
            y = np.argmax(y, axis=1) 
        return np.mean(predictions == y) 
