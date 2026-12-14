import math

def gaussian_naive_bayes(X_train: list, y_train: list, X_test: list) -> list:
    """
    Returns a predicted class label for every test sample.
    """
    n_samples = len(X_train)
    n_features = len(X_train[0])
    eps = 1e-9

    class_samples =  {}
    for x, y in zip(X_train, y_train):
        if not y in class_samples:
            class_samples[y] =  []
        class_samples[y].append(x)

    priors =  {}
    means = {}
    variances =  {}
    for c, samples in class_samples.items():
        n_c = len(samples)
        priors[c] = n_c / n_samples
        c_means =  []
        c_vars =  []

        for j in range(n_features):
            mean_j = sum(sample[j] for sample in samples) / n_c
            var_j =  (sum((sample[j] -mean_j) for sample in samples) / n_c) + eps
            c_means.append(mean_j)
            c_vars.append(var_j)
        means[c] = c_means
        variances[c] = c_vars
    

    predictions =  []
    twopi =  2.0 * math.pi
    for x in X_test:
        best_class = None
        max_log_posterior = float("-inf")
        for c in class_samples:
            log_posterior = math.log(priors[c])
            for j in range(n_features):
                mean_j = means[c][j]
                var_j = variances[c][j]
                log_likelihood = -0.5 * math.log(twopi * var_j) - (x[j] - mean_j)**2 / (2*var_j)
                log_posterior += log_likelihood
            if log_posterior > max_log_posterior:
                best_class = c
                max_log_posterior = log_posterior
        predictions.append(best_class)
    return predictions