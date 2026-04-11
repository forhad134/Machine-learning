import argparse
import sys
import numpy as np
from sklearn.neural_network import MLPClassifier
import warnings
warnings.filterwarnings("ignore")


# Step 1 - Perceptron forward pass

def activation(z):
    # Step function: returns 1 if z > 0, else -1
    return 1 if z > 0 else -1


def perceptron(X1, X2, X3, W1, W2, W3):
    y = X1 * W1 + X2 * W2 + X3 * W3
    return y, activation(y)


# Dataset - X3 is always 1, acts as a bias term

X = np.array([
    [0, 0, 1],
    [1, 1, 1],
    [1, 0, 1],
    [0, 1, 1],
])

# +1 means y > 0, -1 means y <= 0
FUNCTION_LABELS = {
    1: [-1,  1, -1, -1],
    2: [-1,  1,  1,  1],
    3: [-1, -1,  1,  1],
}


# Step 2 - Manually chosen weights

MANUAL_WEIGHTS = {
    1: [1.0,  1.0, -1.5],
    2: [1.0,  1.0, -0.5],
    3: [None, None, None],  # XOR - not solvable with a single perceptron
}

print("=" * 60)
print("STEP 2 - Manual Training Results")
print("=" * 60)

for fn in [1, 2]:
    W = MANUAL_WEIGHTS[fn]
    labels = FUNCTION_LABELS[fn]
    print(f"\nFunction {fn}  W1={W[0]}, W2={W[1]}, W3={W[2]}")
    for xi, lbl in zip(X, labels):
        y_raw, y_act = perceptron(*xi, *W)
        match = (y_act == lbl)
        print(f"  X={xi}  y={y_raw:+.2f}  pred={'> 0' if y_act==1 else '<= 0'}"
              f"  target={'> 0' if lbl==1 else '<= 0'}  {'correct' if match else 'wrong'}")

print("\nFunction 3: XOR pattern - not linearly separable, no single perceptron can solve it.")


# Step 4 - Perceptron learning rule

def train_perceptron(X, labels, lr=0.1, max_epochs=1000):
    W = np.zeros(X.shape[1])
    for epoch in range(1, max_epochs + 1):
        errors = 0
        for xi, yi in zip(X, labels):
            y_hat = 1 if np.dot(xi, W) > 0 else -1
            if y_hat != yi:
                W = W + lr * yi * xi
                errors += 1
        if errors == 0:
            return W, epoch, True
    return W, max_epochs, False


print("\n" + "=" * 60)
print("STEP 5 - Algorithmic Training Results")
print("=" * 60)

algo_weights = {}
for fn in [1, 2, 3]:
    labels = FUNCTION_LABELS[fn]
    W_final, epochs, converged = train_perceptron(X, labels)
    algo_weights[fn] = W_final
    preds = [1 if np.dot(xi, W_final) > 0 else -1 for xi in X]
    num_correct = sum(p == l for p, l in zip(preds, labels))
    print(f"\nFunction {fn}:")
    print(f"  W1={W_final[0]:.4f}, W2={W_final[1]:.4f}, W3={W_final[2]:.4f}")
    print(f"  Converged: {converged}  |  Epochs: {epochs}  |  Accuracy: {num_correct}/4")


# Step 6 - MLPClassifier experiments on Function 3

print("\n" + "=" * 60)
print("STEP 6 - MLPClassifier on Function 3")
print("=" * 60)

# sklearn needs 0/1 labels
y_f3 = [0, 0, 1, 1]

solvers     = ['lbfgs', 'sgd', 'adam']
activations = ['relu', 'identity', 'logistic', 'tanh']

results = {}
for solver in solvers:
    for act in activations:
        best_nodes = None
        for nodes in range(1, 20):
            clf = MLPClassifier(
                solver=solver,
                activation=act,
                hidden_layer_sizes=(nodes,),
                max_iter=10000,
                random_state=42,
                tol=1e-6,
            )
            clf.fit(X, y_f3)
            if np.array_equal(clf.predict(X), y_f3):
                best_nodes = nodes
                break
        results[(solver, act)] = best_nodes
        status = f"hidden_layer_sizes=({best_nodes},)" if best_nodes else "DID NOT CONVERGE"
        print(f"  {solver:6s} / {act:10s}: {status}")

print("\n--- Weights for working combinations ---")
for (solver, act), nodes in results.items():
    if nodes is not None:
        clf = MLPClassifier(
            solver=solver,
            activation=act,
            hidden_layer_sizes=(nodes,),
            max_iter=10000,
            random_state=42,
            tol=1e-6,
        )
        clf.fit(X, y_f3)
        print(f"\n{solver} / {act} / nodes={nodes}")
        print(f"  Input->Hidden weights:\n{clf.coefs_[0]}")
        print(f"  Hidden biases: {clf.intercepts_[0]}")
        print(f"  Hidden->Output weights:\n{clf.coefs_[1]}")
        print(f"  Output bias: {clf.intercepts_[1]}")


# Command-line mode - test a single sample from the terminal


if __name__ == "__main__" and len(sys.argv) > 1:
    parser = argparse.ArgumentParser()
    parser.add_argument("--x1", type=float, required=True)
    parser.add_argument("--x2", type=float, required=True)
    parser.add_argument("--x3", type=float, required=True)
    parser.add_argument("--w1", type=float, required=True)
    parser.add_argument("--w2", type=float, required=True)
    parser.add_argument("--w3", type=float, required=True)
    args = parser.parse_args()
    y_raw, y_act = perceptron(args.x1, args.x2, args.x3, args.w1, args.w2, args.w3)
    print(f"y = {y_raw:.4f}  ({'> 0' if y_act == 1 else '<= 0'})")
