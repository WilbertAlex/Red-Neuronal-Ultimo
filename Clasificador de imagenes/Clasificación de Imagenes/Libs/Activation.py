# ============================================================
# Activation Class
# ============================================================

import numpy as np
from . import Loss as loss  # type: ignore

# ------------------------------------------------------------
# Activation Linear function
# ------------------------------------------------------------

class Activation_Linear:
    """
    Kích hoạt tuyến tính (Linear):
    - forward: output = inputs (không thay đổi)
    - Thường dùng ở lớp đầu ra cho các bài toán hồi quy.
    """

    # Forward Pass
    def forward(self, inputs):
        # Calculate output values from input
        self.output = inputs
    def backward(self, dvalues):
        # Vì y = x => dy/dx = 1, gradient truyền thẳng
        self.dinputs = dvalues.copy()

####################################################################
# Activation function Sigmoid
####################################################################

class Activation_Sigmoid:
    """
    Kích hoạt Sigmoid:
    - forward: σ(z) = 1 / (1 + e^-z)
    - Dùng cho xác suất 2 lớp, nhưng ở đây chỉ cài forward.
    """

    # Forward Pass
    def forward(self, inputs):
        # Calculate output values from input
        self.output = 1 / (1 + np.exp(-inputs))


####################################################################
# Activation function ReLU
####################################################################

class Activation_ReLU:
    """
    Kích hoạt ReLU:
    - forward: max(0, z)
    - backward: đạo hàm = 0 khi z <= 0, = 1 khi z > 0 (nhân với dvalues)
    """

    # Forward Pass
    def forward(self, inputs):
        # Calculate output values from input
        self.inputs = inputs
        self.output = np.maximum(0, inputs)

    # Backward Pass
    def backward(self, dvalues):
        # Sao chép gradient từ phía sau truyền đến
        self.dinputs = dvalues.copy()
        # Đặt về 0 tại các vị trí input <= 0 (ReLU “chặn” gradient)
        self.dinputs[self.inputs <= 0] = 0


####################################################################
# Softmax Activation Class Definition
####################################################################

class Activation_SoftMax():
    """
    Kích hoạt Softmax:
    - forward: chuẩn hoá logit thành phân phối xác suất theo từng mẫu.
    - backward: tính gradient mẫu-wise thông qua ma trận Jacobian của softmax.
    """

    # Forward pass:
    def forward(self, inputs):
        # Get unnormalized probabilities (ổn định số học bằng cách trừ max theo hàng)
        exp_values = np.exp(inputs - np.max(inputs, axis=1, keepdims=True))
        self.exp_values = exp_values

        # Normalize them for each sample
        probabilities = exp_values / np.sum(exp_values, axis=1, keepdims=True)
        self.output = probabilities

    # Backward pass:
    def backward(self, dvalues):
        """
        Tính gradient dinputs theo từng mẫu:
        - dinputs[i] = J_softmax(y_i) @ dvalues[i]
        - J_softmax(y) = diag(y) - y y^T
        """
        # Create uninitialized array
        self.dinputs = np.empty_like(dvalues)

        # Enumerate outputs and gradients
        for index, (single_output, single_dvalues) in enumerate(zip(self.output, dvalues)):
            # Flatten output array
            single_output = single_output.reshape(-1, 1)

            # Calculate the Jacobian Matrix of the output
            jacobian_matrix = np.diagflat(single_output) - np.dot(single_output, single_output.T)

            # Calculate sample-wise gradient
            # and add it to the array of sample gradients
            self.dinputs[index] = np.dot(jacobian_matrix, single_dvalues)


class Activation_Softmax_Loss_CategoricalCrossEntropy(): 
    def predictions(self, outputs): 
        return outputs 

    def calculate(self, output, y, *, include_regularization=False): 
        sample_losses = self.forward(output, y) 
        data_loss = np.mean(sample_losses) 
        if not include_regularization: 
            return data_loss 
        return data_loss, self.regularization_loss()  

    def remember_trainable_layers(self, trainable_layers): 
        self.trainable_layers = trainable_layers 

    def __init__(self): 
        self.activation = Activation_SoftMax() 
        self.loss = loss.Loss_CategoricalCrossentropy() 

    def forward(self, inputs, y_true): 
        self.activation.forward(inputs) 
        self.output = self.activation.output 
        return self.loss.calculate(self.output, y_true) 

    def backward(self, dvalues, y_true): 
        samples = len(dvalues) 
        if len(y_true.shape) == 2: 
            y_true = np.argmax(y_true, axis=1) 
        self.dinputs = dvalues.copy() 
        self.dinputs[range(samples), y_true] -= 1 
        self.dinputs = self.dinputs / samples 

    def regularization_loss(self): 
        regularization_loss = 0 
        for layer in self.trainable_layers: 
            if (layer.weights_regularizer_l1 > 0): 
                regularization_loss += layer.weights_regularizer_l1 * np.sum(np.abs(layer.weights)) 
            if (layer.weights_regularizer_l2 > 0): 
                regularization_loss += layer.weights_regularizer_l2 * np.sum(layer.weights**2) 
            if (layer.biases_regularizer_l1 > 0): 
                regularization_loss += layer.biases_regularizer_l1 * np.sum(np.abs(layer.biases)) 
            if (layer.biases_regularizer_l2 > 0): 
                regularization_loss += layer.biases_regularizer_l2 * np.sum(layer.biases**2) 
        return regularization_loss 

