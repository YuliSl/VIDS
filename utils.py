import numpy as np

def calculate_ece(y, y_hat, p_hat, num_bins=10):
    """
    Expected Calibration Error (ECE).
    
    Parameters:
    y: Array of true labels (shape: [n_samples]).
    y_hat: Array of predicted labels (shape: [n_samples]).
    p_hat: Array of predicted probabilities for y_hat (shape: [n_samples]).
    num_bins: Number of bins to use for calibration.
    
    Returns:
    ece: Expected Calibration Error (scalar).
    """
    # Create bins
    bin_edges = np.linspace(0, 1, num_bins + 1)
    ece = 0.0
    n = len(y)
    
    for i in range(num_bins):
        # Define bin boundaries
        bin_lower = bin_edges[i]
        bin_upper = bin_edges[i + 1]
        
        # Select samples in the current bin
        in_bin = (p_hat > bin_lower) & (p_hat <= bin_upper)
        bin_size = np.sum(in_bin)
        
        if bin_size > 0:
            # Compute accuracy and confidence for the bin
            bin_accuracy = np.mean(y[in_bin] == y_hat[in_bin])
            bin_confidence = np.mean(p_hat[in_bin])
            
            # Weighted absolute difference
            ece += (bin_size / n) * np.abs(bin_accuracy - bin_confidence)
    
    return ece


def get_sorted(values, reference):
    """
    Sorts an array of `values` based on the sorted order of a `reference` array.
    
    Parameters:
    values (array-like): An array of values to be sorted. Must be the same length as `reference`.
    reference (array-like): An array used to determine the sorting order.
    
    Returns:
    sorted_values (ndarray): The `values` array, sorted according to the order of the `reference` array.
    sorted_reference (ndarray): The `reference` array, sorted in ascending order.
    """
    order = np.argsort(reference.flatten())
    return np.array(values).flatten()[order], reference.flatten()[order]

def expected_calibration_error(probabilities, labels, n_bins=10):
    """
    Computes the Expected Calibration Error (ECE) for binary classification.
    
    Parameters:
        probabilities (np.ndarray): 1D array of predicted probabilities for the positive class.
        labels (np.ndarray): 1D array of true binary labels (0 or 1).
        n_bins (int): Number of bins to use for calibration.
    
    Returns:
        float: The computed ECE.
    """
    
    probabilities, labels = probabilities.flatten(), labels.flatten()
    
    # Define bin boundaries (e.g., for 10 bins, bins are [0, 0.1, ..., 1.0])
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    
    # Digitize returns bin indices in [1, n_bins] for each prediction.
    bin_indices = np.digitize(probabilities, bin_edges, right=True)
    
    ece = 0.0
    n = len(probabilities)
    
    # Loop through each bin and accumulate the weighted absolute difference.
    for i in range(1, n_bins + 1):
        # Get mask for predictions in the current bin.
        mask = (bin_indices == i)
        bin_count = np.sum(mask)
        if bin_count > 0:
            # Average predicted confidence in the bin.
            avg_confidence = np.mean(probabilities[mask])
            # Average accuracy (i.e., fraction of positives) in the bin.
            avg_accuracy = np.mean(labels[mask])
            # Weight the absolute difference by the fraction of samples in the bin.
            ece += (bin_count / n) * np.abs(avg_accuracy - avg_confidence)
    
    return ece


def negative_log_likelihood(y, y_hat, classification=True, binary=True, p=1):
    """
    Calculates the Negative Log-Likelihood (NLL) for classification or regression.
    
    Parameters:
    - y (array-like): 
        - Classification: One-hot encoded true labels (shape: (n_samples, n_classes)).
        - Regression: Continuous values (shape: (n_samples, 1)).
    - y_hat (array-like): 
        - Classification: Predicted probabilities (softmax outputs), shape (n_samples, n_classes).
        - Regression: Predicted values, shape (n_samples, 1).
    - classification (bool): Whether the task is classification (default: True).
    - binary (bool): Whether it is binary classification (default: True).
    - p (int): Number of model parameters for regression (default: 1).

    Returns:
    - nll (float): The average Negative Log-Likelihood.
    """
    if classification and binary:
        # Flatten inputs for binary case
        y, y_hat = y.flatten(), y_hat.flatten()
        y = y.astype(int)

        # Clip probabilities to avoid log(0) issues
        epsilon = 1e-6
        y_hat = np.clip(y_hat, epsilon, 1 - epsilon)
        
        # Compute binary cross-entropy loss
        nll = -np.mean(y * np.log(y_hat) + (1 - y) * np.log(1 - y_hat))

    elif classification:  # Multi-class case
        # Clip probabilities to avoid log(0) 
        epsilon = 1e-6
        y_hat = np.clip(y_hat, epsilon, 1 - epsilon)

        # Compute categorical cross-entropy loss (multiclass NLL)
        nll = -np.mean(np.sum(y * np.log(y_hat), axis=1))  # Summing over class dimension

    else:  # Regression case
        y, y_hat = y.flatten(), y_hat.flatten()
        n = len(y)
        residuals = y - y_hat
        sum_squared_residuals = np.sum(residuals**2)
        sigma_squared = sum_squared_residuals / (n - p)
        
        # Compute Gaussian log-likelihood for regression
        nll = (n / 2) * np.log(2 * np.pi * sigma_squared) + (sum_squared_residuals / (2 * sigma_squared))

    return nll


def binary_accuracy(y, p_hat):
    """
    Calculates the accuracy of binary predictions.
    
    Parameters:
    y (array-like): Ground-truth binary labels (0 or 1). Shape: (n_samples,)
    p_hat (array-like): Predicted probabilities or binary predictions. Shape: (n_samples,)
    
    Returns:
    accuracy (float): The proportion of correct predictions in the range [0, 1].
    """
    y, p_hat = y.flatten(), p_hat.flatten()
    return np.mean((p_hat > 0.5) == y)


def binary_entropy(p_hat):
    """
    Calculates the entripy of binary predictions.
    
    Parameters:
    p_hat (array-like): Predicted probabilities or binary predictions. Shape: (n_samples,)
    
    Returns:
    Entropy (float)
    """
    p_hat = p_hat.flatten()
    epsilon = 1e-6
    p_hat = np.clip(p_hat, epsilon, 1.0-epsilon)
    probabilities = np.stack([1 - p_hat, p_hat], axis=1)
    entropy = -np.sum(probabilities * np.log(probabilities), axis=1)
    return np.mean(entropy)

def avg_prediction(p_hat):
    p_hat = p_hat.flatten()
    return p_hat.mean()


def binary_metrics(y, p_hat, p_true=None, n_bins=10):
    """
    Calculates Negative Log-Likelihood (NLL), Binary Accuracy, and Expected Calibration Error (ECE)
    by calling the respective individual functions.
    
    Parameters:
    y (array-like): Ground-truth labels.
    p_hat (array-like): Predicted probabilities for Binary Accuracy and ECE.
    n_bins (int): Number of bins for calculating ECE (default: 10).
    
    Returns:
    Binary Accuracy (float)
    Expected Calibration Error (float)
    Negative Log-Likelihood (float)
    Binary Accuracy (float)
   
    Entropy(float)
    """

    nll = negative_log_likelihood(y, p_hat)
    binary_acc = binary_accuracy(y, p_hat)
    if p_true is not None:
        ece = expected_calibration_error(p_true, p_hat, n_bins)
    else:
        ece = expected_calibration_error(y, p_hat, n_bins)
    entropy = binary_entropy(p_hat)
    average = avg_prediction(p_hat)

    return binary_acc, ece, nll, entropy, average


def rmse_fn(y_true, y_hat):
    """
    Calculate the Root Mean Squared Error (RMSE) between true values and predicted values.
    
    Parameters:
    - y_true (array-like): True target values.
    - y_hat (array-like): Predicted values.
    
    Returns:
    - float: The RMSE value.
    """
    return np.sqrt(np.mean((y_true.flatten() - y_hat.flatten())**2))


def regression_metrics(y, y_hat):
    """
    Calculates Negative Log-Likelihood (NLL) and Root Mean Square Error (RMSE) by calling the respective functions.
    
    Parameters:
    y (array-like): Ground-truth labels.
    y_hat (array-like): Predicted probabilities for Binary Accuracy and ECE.
    """
    nll = negative_log_likelihood(y, y_hat)
    rmse = rmse_fn(y, y_hat)

    return nll, rmse


def balance_dataset(Xs, Ys, class_weights):
    """
    Balances the dataset to exactly match the given class_weights.
    
    Parameters:
    - Xs: np.array of shape (N, H, W, C) (image data)
    - Ys: np.array of shape (N, 10) (one-hot encoded labels)
    - class_weights: np.array of shape (10,) (desired proportions for each class)
    
    Returns:
    - Xs_balanced: np.array with the correct class distribution
    - Ys_balanced: np.array with the correct class distribution
    """
    num_classes = class_weights.shape[0]
    
    # Convert one-hot labels to class indices
    Ys_indices = np.argmax(Ys, axis=1)
    
    # Compute the total number of samples in the new dataset
    total_samples = len(Ys)  # We keep the same total size, just redistribute

    # Compute the exact number of samples needed per class
    target_counts = np.round((class_weights / class_weights.sum()) * total_samples).astype(int)
    
    # Collect the new dataset
    Xs_balanced, Ys_balanced = [], []

    for class_idx in range(num_classes):
        # Get all samples for this class
        class_mask = Ys_indices == class_idx
        class_Xs = Xs[class_mask]
        class_Ys = Ys[class_mask]
        
        # Check how many samples we have vs. how many we need
        available_count = len(class_Xs)
        required_count = target_counts[class_idx]

        if available_count >= required_count:
            # If we have enough samples, randomly select the required amount
            chosen_indices = np.random.choice(available_count, required_count, replace=False)
            class_Xs = class_Xs[chosen_indices]
            class_Ys = class_Ys[chosen_indices]
        else:
            # If we don’t have enough, sample with replacement (oversampling)
            chosen_indices = np.random.choice(available_count, required_count, replace=True)
            class_Xs = class_Xs[chosen_indices]
            class_Ys = class_Ys[chosen_indices]

        # Append to the final dataset
        Xs_balanced.append(class_Xs)
        Ys_balanced.append(class_Ys)

    # Concatenate all balanced samples
    Xs_balanced = np.concatenate(Xs_balanced, axis=0)
    Ys_balanced = np.concatenate(Ys_balanced, axis=0)

    # Shuffle dataset to mix different classes
    shuffle_indices = np.random.permutation(len(Xs_balanced))
    Xs_balanced = Xs_balanced[shuffle_indices]
    Ys_balanced = Ys_balanced[shuffle_indices]

    return Xs_balanced, Ys_balanced


def multiclass_expected_calibration_error(y, p_hat, num_bins=10):
    """
    Calculate Expected Calibration Error (ECE) for multi-class classification.
    
    Parameters:
    y: One-hot encoded true labels (shape: [n_samples, num_classes]).
    p_hat: Softmax probability predictions (shape: [n_samples, num_classes]).
    num_bins: Number of bins for calibration.

    Returns:
    ece: Expected Calibration Error (scalar).
    """
    # Convert one-hot to class indices
    y_true = np.argmax(y, axis=1) 
    y_pred = np.argmax(p_hat, axis=1)  
    confidences = np.max(p_hat, axis=1)  

    # Create bins
    bin_edges = np.linspace(0, 1, num_bins + 1)
    ece = 0.0
    n = len(y_true)  # Total samples
    
    for i in range(num_bins):
        # Define bin boundaries
        bin_lower = bin_edges[i]
        bin_upper = bin_edges[i + 1]
        
        # Select samples in the current bin
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        bin_size = np.sum(in_bin)

        if bin_size > 0:
            # Compute bin accuracy (fraction of correctly classified samples)
            bin_accuracy = np.mean(y_true[in_bin] == y_pred[in_bin])
            # Compute average confidence in the bin
            bin_confidence = np.mean(confidences[in_bin])
            
            # Weighted absolute difference
            ece += (bin_size / n) * np.abs(bin_accuracy - bin_confidence)
    
    return ece


def multiclass_accuracy(y, p_hat):
    """
    Calculates the accuracy for multi-class classification.
    
    Parameters:
    - y (array-like): One-hot encoded ground-truth labels. Shape: (n_samples, num_classes).
    - p_hat (array-like): Predicted probabilities (softmax outputs). Shape: (n_samples, num_classes).
    
    Returns:
    - accuracy (float): The proportion of correct predictions in the range [0, 1].
    """
    # Convert one-hot labels to class indices
    y_true = np.argmax(y, axis=1)  # True class indices
    y_pred = np.argmax(p_hat, axis=1)  # Predicted class indices

    # Compute accuracy
    return np.mean(y_true == y_pred)


def multiclass_metrics(y, p_hat, n_bins=10):
    """
    Calculates Negative Log-Likelihood (NLL), Binary Accuracy, and Expected Calibration Error (ECE)
    by calling the respective individual functions.
    
    Parameters:
    y (array-like): Ground-truth labels.
    p_hat (array-like): Predicted probabilities for Binary Accuracy and ECE.
    n_bins (int): Number of bins for calculating ECE (default: 10).
    
    Returns:
    Negative Log-Likelihood (float)
    Binary Accuracy (float)
    Expected Calibration Error (float)
    Entropy(float)
    """
    nll = negative_log_likelihood(y, p_hat, classification=True, binary=False)
    ece = multiclass_expected_calibration_error(y, p_hat, n_bins)
    acc = multiclass_accuracy(y, p_hat)

    return acc, ece, nll