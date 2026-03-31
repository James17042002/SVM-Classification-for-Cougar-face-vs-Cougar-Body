import cvxopt
import image_processing as img_utils
import numpy as np
import matplotlib.pyplot as plt

def train_test_split_scratch(X, y, test_size=0.2):
    # 1. Separate indices by class
    face_indices = np.where(y == 1)[0]
    body_indices = np.where(y == -1)[0]
    
    # 2. Shuffle indices for each class
    np.random.shuffle(face_indices)
    np.random.shuffle(body_indices)
    
    # 3. Calculate split points
    face_split = int(len(face_indices) * (1 - test_size))
    body_split = int(len(body_indices) * (1 - test_size))
    
    # 4. Slice indices into Train and Test
    train_idx = np.concatenate([face_indices[:face_split], body_indices[:body_split]])
    test_idx = np.concatenate([face_indices[face_split:], body_indices[body_split:]])
    
    # 5. Final Shuffle of combined indices so classes are mixed
    np.random.shuffle(train_idx)
    np.random.shuffle(test_idx)
    
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]

def load_data():
    face_matrix = img_utils.process_folder_to_matrix("data/caltech_cougar/cougar_face")
    body_matrix = img_utils.process_folder_to_matrix("data/caltech_cougar/cougar_body")

    X_raw = np.vstack((face_matrix, body_matrix))
    y = np.array([1] * len(face_matrix) + [-1] * len(body_matrix))

    # 1. Split FIRST (stratified)
    X_train_raw, X_test_raw, y_train, y_test = train_test_split_scratch(X_raw, y)

    # 2. Standardize Train and get stats
    X_train, mu, sigma = img_utils.standardize_features(X_train_raw)

    # 3. Apply Train stats to Test (Essential for "from scratch" accuracy)
    X_test = (X_test_raw - mu) / (sigma + 1e-8)

    return X_train, X_test, y_train, y_test

class DualSVM:
    def __init__(self, C=5.0, kernel='linear', gamma=None, degree=2):
        self.C = float(C)
        self.kernel = kernel
        self.gamma = gamma
        self.degree = degree
        self.alphas = None
        self.support_vectors = None
        self.support_vector_labels = None
        self.b = 0.0

    def _get_kernel_matrix(self, X1, X2):
        """Vectorized kernel computation."""
        if self.kernel == 'linear':
            return np.dot(X1, X2.T)
        
        elif self.kernel == 'polynomial':
            # Formula: (gamma * <X1, X2> + 1) ** degree
            return (self.gamma * np.dot(X1, X2.T) + 1) ** self.degree

        elif self.kernel == 'RBF':
            # Formula: exp(-gamma * ||X1 - X2||^2)
            # Using the expansion: ||a-b||^2 = ||a||^2 + ||b||^2 - 2<a,b>
            X1_sq = np.sum(X1**2, axis=1).reshape(-1, 1)
            X2_sq = np.sum(X2**2, axis=1).reshape(1, -1)
            sq_dists = X1_sq + X2_sq - 2 * np.dot(X1, X2.T)
            return np.exp(-self.gamma * sq_dists)
        
        return np.dot(X1, X2.T)

    def fit(self, X, y):
        n_samples, n_features = X.shape
        y = y.astype(float).reshape(-1, 1)

        # Set default gamma if not provided
        if self.gamma is None:
            self.gamma = 1 / n_features

        # 1. Vectorized Gram Matrix (P)
        # Replacing the nested loop for massive speed gains
        K = self._get_kernel_matrix(X, X)
        P = cvxopt.matrix(np.outer(y, y) * K)
        
        # 2. CVXOPT setup
        q = cvxopt.matrix(np.ones(n_samples) * -1)
        A = cvxopt.matrix(y.reshape(1, -1), (1, n_samples), 'd')
        b_zero = cvxopt.matrix(0.0)

        # Gx <= h (0 <= alpha <= C)
        G = cvxopt.matrix(np.vstack((np.eye(n_samples) * -1, np.eye(n_samples))))
        h = cvxopt.matrix(np.hstack((np.zeros(n_samples), np.ones(n_samples) * self.C)))

        # 3. Solve
        cvxopt.solvers.options['show_progress'] = False
        solution = cvxopt.solvers.qp(P, q, G, h, A, b_zero)
        alphas = np.ravel(solution['x'])

        # 4. Extract Support Vectors
        # Using 1e-5 to handle floating point noise from the solver
        is_sv = alphas > 1e-5
        self.alphas = alphas[is_sv]
        self.support_vectors = X[is_sv]
        self.support_vector_labels = y[is_sv].flatten()

        # 5. Calculate Bias (b) - Fixed the IndexError here
        # b = mean(y_i - sum(alpha_j * y_j * K(x_j, x_i)))
        # We slice K to get only support vector interactions: K[rows][:, columns]
        sv_K = K[is_sv][:, is_sv]
        term = np.dot(self.alphas * self.support_vector_labels, sv_K)
        self.b = np.mean(self.support_vector_labels - term)

    def predict(self, X):
        """Vectorized prediction: sign( (alphas * y_sv) @ K(sv, X) + b )"""
        # Calculate kernel between support vectors and new input data
        K_predict = self._get_kernel_matrix(X, self.support_vectors)
        
        # Decision function: sum(alpha * y * K) + b
        y_predict = np.dot(K_predict, self.alphas * self.support_vector_labels) + self.b
        return np.sign(y_predict)

def get_metrics(y_true, y_pred):
    accuracy = np.mean(y_true == y_pred)
    tp = np.sum((y_true == 1) & (y_pred == 1))
    tn = np.sum((y_true == -1) & (y_pred == -1))
    fp = np.sum((y_true == -1) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == -1))
    
    conf_matrix = np.array([[tn, fp], [fn, tp]])
    return accuracy, conf_matrix

def __main__():
    print("Dual SVM Kernel Comparisons (from Scratch)")
    Xtrain, Xtest, ytrain, ytest = load_data()

    kernels = ['polynomial', 'RBF']
    
    for k_type in kernels:
        print(f"\n--- Training with {k_type.upper()} kernel ---")
        
        # Train the SVM
        svm = DualSVM(kernel=k_type)
        svm.fit(Xtrain, ytrain)

        # Make predictions
        train_pred = svm.predict(Xtrain)
        test_pred = svm.predict(Xtest)

        # Calculate metrics
        train_acc, _ = get_metrics(ytrain, train_pred)
        test_acc, cm = get_metrics(ytest, test_pred)

        print(f"Accuracy on Training Set: {train_acc:.2%}")
        print(f"Accuracy on Test Set: {test_acc:.2%}")
        print("Confusion Matrix (Test Set):")
        print(f"                Predicted Body  Predicted Face")
        print(f"Actual Body:    {cm[0,0]}             {cm[0,1]}")
        print(f"Actual Face:    {cm[1,0]}             {cm[1,1]}")

if __name__ == "__main__":
    __main__()