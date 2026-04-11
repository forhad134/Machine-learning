import numpy as np
import matplotlib.pyplot as plt
import itertools

X = np.array([
    [0, 0, 0],
    [0, 0, 1],
    [0, 1, 0],
    [0, 1, 1],
    [1, 0, 0],
    [1, 0, 1],
    [1, 1, 0],
    [1, 1, 1],
])
y = np.array([0, 0, 0, 0, 0, 0, 0, 1])

X_xor = np.array([
    [0, 0, 0],
    [0, 0, 1],
    [0, 1, 0],
    [0, 1, 1],
    [1, 0, 0],
    [1, 0, 1],
    [1, 1, 0],
    [1, 1, 1],
])
y_xor = np.array([0, 1, 1, 0, 1, 0, 0, 1])


def linear_activation(x):
    return x


def perceptron_output(X, weights, bias):
    net_input = np.dot(X, weights) + bias
    return linear_activation(net_input)


def mean_squared_error(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)


def brute_force_train(X, y, weight_range=(-2, 2), step=0.5, learning_rate=0.1, max_epochs=1000, verbose=True):
    best_weights = None
    best_bias = 0
    best_mse = float('inf')

    weight_values = np.arange(weight_range[0], weight_range[1] + step, step)

    for w1, w2, w3, b in itertools.product(weight_values, repeat=4):
        weights = np.array([w1, w2, w3])
        y_pred = perceptron_output(X, weights, b)
        mse = mean_squared_error(y, y_pred)
        if mse < best_mse:
            best_mse = mse
            best_weights = weights.copy()
            best_bias = b

    if verbose:
        print(f"\n[Brute Force] Weight Range: {weight_range}, Step: {step}, LR: {learning_rate}")
        print(f"  Best weights found: {best_weights}, Bias: {best_bias:.2f}")
        print(f"  MSE after grid search: {best_mse:.6f}")

    weights = best_weights.copy()
    bias = best_bias
    mse_history = []
    epochs_run = 0

    for epoch in range(max_epochs):
        y_pred = perceptron_output(X, weights, bias)
        mse = mean_squared_error(y, y_pred)
        mse_history.append(mse)
        error = y - y_pred
        weights += learning_rate * np.dot(X.T, error) / len(y)
        bias += learning_rate * np.mean(error)
        epochs_run = epoch + 1
        if mse < 1e-6:
            break

    if verbose:
        print(f"  MSE after fine-tuning: {mse_history[-1]:.6f}")
        print(f"  Epochs to fine-tune: {epochs_run}")

    return weights, bias, mse_history, epochs_run


def find_weights_using_random_search(X, y, max_epochs=1000, learning_rate=0.1, seed=None):
    if seed is not None:
        np.random.seed(seed)
    weights = np.random.uniform(-1, 1, size=3)
    bias = np.random.uniform(-1, 1)
    mse_history = []

    for epoch in range(max_epochs):
        y_pred = perceptron_output(X, weights, bias)
        mse = mean_squared_error(y, y_pred)
        mse_history.append(mse)
        error = y - y_pred
        weights += learning_rate * np.dot(X.T, error) / len(y)
        bias += learning_rate * np.mean(error)
        if mse < 1e-6:
            break

    return weights, bias, mse_history[-1], len(mse_history)


def run_random_search_10_times(X, y):
    print("\n[Random Weight Search - 10 Runs]")
    print(f"{'Run':>4} | {'Final MSE':>12} | {'Epochs':>8}")
    print("-" * 32)
    results = []
    for i in range(10):
        w, b, mse, epochs = find_weights_using_random_search(X, y, seed=i * 7)
        results.append((mse, epochs))
        print(f"{i+1:>4} | {mse:>12.6f} | {epochs:>8}")

    mses = [r[0] for r in results]
    print(f"\n  Lowest MSE: {min(mses):.6f} (Run {mses.index(min(mses))+1})")
    print(f"  Highest MSE: {max(mses):.6f}")
    return results


def batch_gradient_estimation(X, y, weights, bias):
    y_pred = perceptron_output(X, weights, bias)
    error = y - y_pred
    grad_weights = -np.dot(X.T, error) / len(y)
    grad_bias = -np.mean(error)
    return grad_weights, grad_bias


def batch_gradient_descent(X, y, learning_rate=0.1, max_epochs=10000, verbose=True):
    np.random.seed(42)
    weights = np.random.uniform(-1, 1, size=3)
    bias = np.random.uniform(-1, 1)
    mse_history = []
    epochs_run = 0

    for epoch in range(max_epochs):
        y_pred = perceptron_output(X, weights, bias)
        mse = mean_squared_error(y, y_pred)
        mse_history.append(mse)

        grad_w, grad_b = batch_gradient_estimation(X, y, weights, bias)
        weights -= learning_rate * grad_w
        bias -= learning_rate * grad_b
        epochs_run = epoch + 1

        if mse < 1e-6:
            break

    if verbose:
        print(f"\n[Batch Gradient Descent] LR={learning_rate}")
        print(f"  Final MSE: {mse_history[-1]:.6f}")
        print(f"  Epochs: {epochs_run}")
        print(f"  Final weights: {weights}")
        print(f"  Final bias: {bias:.4f}")

    return weights, bias, mse_history, epochs_run


def xor_experiment():
    print("\n[XOR Experiment]")
    w, b, history, epochs = batch_gradient_descent(X_xor, y_xor, learning_rate=0.1,
                                                    max_epochs=5000, verbose=False)
    print(f"  Final MSE on XOR: {history[-1]:.6f}")
    print(f"  Epochs run: {epochs}")
    print(f"  NOTE: MSE does not converge to near-zero — XOR is not linearly separable.")
    return history


def plot_all_results(bf_history_dict, bgd_history_dict, xor_history, random_results):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("CS 570 Module 7 - Perceptron Training Results", fontsize=14, fontweight='bold')

    ax1 = axes[0, 0]
    for lr, history in bf_history_dict.items():
        ax1.plot(history, label=f"LR={lr}")
    ax1.set_title("Brute Force Fine-Tuning: MSE vs Epoch")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("MSE")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2 = axes[0, 1]
    for lr, history in bgd_history_dict.items():
        ax2.plot(history, label=f"LR={lr}")
    ax2.set_title("Batch Gradient Descent: MSE vs Epoch")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("MSE")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    ax3 = axes[1, 0]
    ax3.plot(xor_history, color='red')
    ax3.set_title("XOR Experiment: MSE vs Epoch (Fails to Converge)")
    ax3.set_xlabel("Epoch")
    ax3.set_ylabel("MSE")
    ax3.grid(True, alpha=0.3)

    ax4 = axes[1, 1]
    mses = [r[0] for r in random_results]
    epochs_list = [r[1] for r in random_results]
    runs = list(range(1, 11))
    color = ['green' if m == min(mses) else 'steelblue' for m in mses]
    bars = ax4.bar(runs, mses, color=color)
    ax4.set_title("Random Weight Search: Final MSE per Run\n(Green = Lowest MSE)")
    ax4.set_xlabel("Run")
    ax4.set_ylabel("Final MSE")
    ax4.set_xticks(runs)
    for bar, ep in zip(bars, epochs_list):
        ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.0002,
                 f"{ep}ep", ha='center', va='bottom', fontsize=7)
    ax4.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig("perceptron_results.png", dpi=150, bbox_inches='tight')
    print("\n[Plot saved: perceptron_results.png]")
    plt.show()


if __name__ == "__main__":
    print("=" * 55)
    print("  CS 570 Module 7 - 3-Input Perceptron Experiments")
    print("=" * 55)

    bf_history_dict = {}
    for lr in [0.01, 0.1, 0.5]:
        _, _, history, _ = brute_force_train(X, y, weight_range=(-2, 2),
                                              step=0.5, learning_rate=lr,
                                              max_epochs=1000, verbose=True)
        bf_history_dict[lr] = history

    random_results = run_random_search_10_times(X, y)

    xor_history = xor_experiment()

    bgd_history_dict = {}
    print("\n[Batch Gradient Descent Experiments]")
    for lr in [0.01, 0.1, 0.5]:
        _, _, history, _ = batch_gradient_descent(X, y, learning_rate=lr,
                                                   max_epochs=10000, verbose=True)
        bgd_history_dict[lr] = history

    plot_all_results(bf_history_dict, bgd_history_dict, xor_history, random_results)

    print("\nDone.")
