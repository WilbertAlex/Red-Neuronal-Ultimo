# ============================================================
# Stochastic Gradient Descent with fixed learning rate
# ============================================================

import numpy as np

class Optimizer_SGD:
    """
    Bộ tối ưu SGD (learning rate cố định):
    - learning_rate: tốc độ học (mặc định 0.9 trong file này).
    - update_params(layer): cập nhật layer.weights và layer.biases bằng gradient
      đã được tính trong backward (layer.dweights, layer.dbiases).
    """

    # Init the optimizer
    # By default, the learning rate is set to 1.0
    def __init__(self, learning_rate=0.9):
        self.learning_rate = learning_rate

    # Update parameters
    def update_params(self, layer):
        # w_new = w_old - lr * dW
        layer.weights += -self.learning_rate * layer.dweights
        # b_new = b_old - lr * dB
        layer.biases  += -self.learning_rate * layer.dbiases


# ============================================================
# Stochastic Gradient Descent with learning rate decay
# ============================================================

class Optimizer_SGD_Decay:
    """
    Bộ tối ưu SGD có learning rate decay (giảm dần theo số bước):
    - learning_rate: tốc độ học ban đầu
    - decay: hệ số giảm tốc độ học (0 = không giảm)
    - step: số lần cập nhật đã thực hiện
    """

    # Init the optimizer
    # By default, the learning rate is set to 1.0
    def __init__(self, learning_rate=1., decay=0.):
        # Learning rate gốc
        self.learning_rate = learning_rate
        # Learning rate hiện tại (có decay)
        self.current_learning_rate = learning_rate
        # Hệ số decay
        self.decay = decay
        # Số bước cập nhật
        self.step = 0

    # --------------------------------------------------------
    # Pre-update (tính lại learning rate theo decay)
    # --------------------------------------------------------
    def pre_update_params(self):
        """
        Cập nhật learning rate hiện tại theo công thức decay:
        lr_t = lr_0 * 1 / (1 + decay * step)
        """
        if self.decay:
            self.current_learning_rate = self.learning_rate * \
                (1.0 / (1.0 + self.decay * self.step))

    # --------------------------------------------------------
    # Update parameters (SGD update)
    # --------------------------------------------------------
    def update_params(self, layer):
        """
        Cập nhật tham số (trọng số, bias) của một layer:
        W_new = W_old - lr_t * dW
        b_new = b_old - lr_t * dB
        """
        layer.weights += -self.current_learning_rate * layer.dweights
        layer.biases  += -self.current_learning_rate * layer.dbiases

    # --------------------------------------------------------
    # Post-update (tăng step)
    # --------------------------------------------------------
    def post_update_params(self):
        """
        Sau khi update xong, tăng biến đếm step thêm 1
        để lần sau lr_t tiếp tục giảm.
        """
        self.step += 1


# ============================================================
# Optimizer_SGD_Decay_Momentum
# ============================================================
class Optimizer_SGD_Decay_Momentum:
    '''
    - Khởi tạo optimizer với các tham số
    - learning_rate: tốc độ học ban đầu (mặc định: 1.0)
    - decay: hệ số phân rã để giảm learning_rate theo thời gian (mặc định: 0 - không giảm)
    - momentum: hệ số momentum để tăng tốc độ hội tụ (mặc định: 0 - không dùng momentum)
    '''
    def __init__(self, learning_rate=1., decay=0., momentum=0.):
        self.learning_rate = learning_rate
        self.current_learning_rate = learning_rate  # learning_rate hiện tại (có thể đã decay)
        self.decay = decay  # hệ số phân rã learning_rate
        self.step = 0  # bộ đếm số lần update
        self.momentum = momentum  # hệ số momentum

    # Phương thức được gọi trước khi update parameters
    # Cập nhật learning_rate hiện tại dựa trên decay và số bước đã thực hiện
    def pre_update_params(self):
        if self.decay:
            # Công thức decay: learning_rate = initial_learning_rate * (1 / (1 + decay * step))
            self.current_learning_rate = self.learning_rate * (1 / (1 + self.decay * self.step))

    # Phương thức update parameters của layer
    def update_params(self, layer):
        if self.momentum:  # Nếu sử dụng momentum
            # Kiểm tra nếu layer chưa có attributes cho momentum
            if not hasattr(layer, 'weights_momentums'):
                # Khởi tạo momentum arrays với zeros, cùng shape với weights và biases
                layer.weights_momentums = np.zeros_like(layer.weights)
                layer.biases_momentums = np.zeros_like(layer.biases)
            
            # Tính toán updates cho weights với momentum
            # Công thức: updates = momentum * previous_momentum - learning_rate * gradients
            weights_updates = self.momentum * layer.weights_momentums - self.current_learning_rate * layer.dweights
            layer.weights_momentums = weights_updates  # Lưu momentum cho lần update tiếp theo
            
            # Tính toán updates cho biases với momentum
            biases_updates = self.momentum * layer.biases_momentums - self.current_learning_rate * layer.dbiases
            layer.biases_momentums = biases_updates  # Lưu momentum cho lần update tiếp theo
        else:  # Nếu không sử dụng momentum
            # Updates đơn giản: -learning_rate * gradients
            weights_updates = -self.current_learning_rate * layer.dweights
            biases_updates = -self.current_learning_rate * layer.dbiases
        
        # Áp dụng updates vào weights và biases của layer
        layer.weights += weights_updates
        layer.biases += biases_updates

    # Phương thức được gọi sau khi update parameters
    # Tăng bộ đếm số bước đã thực hiện
    def post_update_params(self):
        self.step += 1



# ============================================================
# Optimizer_RMSProp
# ============================================================
class Optimizer_RMSProp:
    # Khởi tạo optimizer với các tham số
    # learning_rate: tốc độ học ban đầu (mặc định: 0.1)
    # decay: hệ số phân rã learning_rate
    # epsilon: giá trị nhỏ để tránh chia cho 0
    # rho: hệ số decay cho cache
    def __init__(self, learning_rate=0.1, decay=0., epsilon=1e-7, rho=0.5):
        self.learning_rate = learning_rate
        self.current_learning_rate = learning_rate
        self.decay = decay
        self.step = 0
        self.epsilon = epsilon
        self.rho = rho

    # Cập nhật learning_rate trước khi update parameters (nếu có decay)
    def pre_update_params(self):
        if self.decay:
            self.current_learning_rate = self.learning_rate * (1 / (1 + self.decay * self.step))

    # Update parameters của layer
    def update_params(self, layer):
        # Kiểm tra nếu layer chưa có cache, khởi tạo cache với zeros
        if not hasattr(layer, 'weights_cache'):
            layer.weights_cache = np.zeros_like(layer.weights)
            layer.biases_cache = np.zeros_like(layer.biases)

        # Cập nhật cache với gradient squared (sử dụng rho như hệ số decay)
        layer.weights_cache = self.rho * layer.weights_cache + (1 - self.rho) * layer.dweights**2
        layer.biases_cache = self.rho * layer.biases_cache + (1 - self.rho) * layer.dbiases**2

        # Cập nhật weights và biases với adaptive learning rate
        layer.weights += -self.current_learning_rate * layer.dweights / (np.sqrt(layer.weights_cache) + self.epsilon)
        layer.biases += -self.current_learning_rate * layer.dbiases / (np.sqrt(layer.biases_cache) + self.epsilon)

    # Tăng bước sau khi update parameters
    def post_update_params(self):
        self.step += 1

# ============================================================
# Optimizer_Adam
# ============================================================
class Optimizer_Adam:
    # Khởi tạo optimizer Adam
    # learning_rate: tốc độ học ban đầu
    # decay: hệ số phân rã learning_rate
    # epsilon: giá trị nhỏ để tránh chia cho 0
    # beta1: hệ số decay cho momentum
    # beta2: hệ số decay cho cache
    def __init__(self, learning_rate=0.001, decay=0., epsilon=1e-7, beta1=0.9, beta2=0.999):
        self.learning_rate = learning_rate
        self.current_learning_rate = learning_rate
        self.decay = decay
        self.step = 0
        self.epsilon = epsilon
        self.beta1 = beta1
        self.beta2 = beta2

    # Cập nhật learning_rate trước khi update parameters
    def pre_update_params(self):
        if self.decay:
            self.current_learning_rate = self.learning_rate * (1 / (1 + self.decay * self.step))

    # Update parameters với Adam optimizer
    def update_params(self, layer):
        # Kiểm tra và khởi tạo momentum và cache nếu chưa có
        if not hasattr(layer, 'weights_cache'):
            layer.weights_momentum = np.zeros_like(layer.weights)
            layer.weights_cache = np.zeros_like(layer.weights)
            layer.biases_momentum = np.zeros_like(layer.biases)
            layer.biases_cache = np.zeros_like(layer.biases)

        # Cập nhật momentum với gradient hiện tại
        layer.weights_momentum = self.beta1 * layer.weights_momentum + (1 - self.beta1) * layer.dweights
        layer.biases_momentum = self.beta1 * layer.biases_momentum + (1 - self.beta1) * layer.dbiases

        # Hiệu chỉnh momentum (bias correction)
        weights_momentum_corrected = layer.weights_momentum / (1 - self.beta1**(self.step + 1))
        biases_momentum_corrected = layer.biases_momentum / (1 - self.beta1**(self.step + 1))

        # Cập nhật cache với gradient squared
        layer.weights_cache = self.beta2 * layer.weights_cache + (1 - self.beta2) * layer.dweights**2
        layer.biases_cache = self.beta2 * layer.biases_cache + (1 - self.beta2) * layer.dbiases**2

        # Hiệu chỉnh cache (bias correction)
        weights_cache_corrected = layer.weights_cache / (1 - self.beta2**(self.step + 1))
        biases_cache_corrected = layer.biases_cache / (1 - self.beta2**(self.step + 1))

        # Cập nhật weights và biases
        layer.weights += -self.current_learning_rate * weights_momentum_corrected / (np.sqrt(weights_cache_corrected) + self.epsilon)
        layer.biases += -self.current_learning_rate * biases_momentum_corrected / (np.sqrt(biases_cache_corrected) + self.epsilon)

    # Tăng bước sau khi update parameters
    def post_update_params(self):
        self.step += 1