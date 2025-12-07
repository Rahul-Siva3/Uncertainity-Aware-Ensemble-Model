import numpy as np
from sklearn.metrics import accuracy_score
from scipy.stats import entropy
import matplotlib.pyplot as plt
from scipy import stats
import os

# Load saved data from base models (CIFAR-10 specific files)
if not os.path.exists('all_model_probs_cifar10.npy'):
    raise FileNotFoundError("Run CIFAR-10 base models first to generate 'all_model_probs_cifar10.npy' and 'test_labels_cifar10.npy'")

all_model_probs = np.load('all_model_probs_cifar10.npy', allow_pickle=True)  # List of arrays
test_labels = np.load('test_labels_cifar10.npy')

model_names = ['SimpleCNN', 'ResNetLite', 'MobileNetLite']  # Matches your base models
print(f"Loaded predictions: {len(all_model_probs)} models, shape per model: {all_model_probs[0].shape}")
print(f"Test labels shape: {test_labels.shape}")
num_samples, num_classes = all_model_probs[0].shape
print(f"Dataset info: {num_samples} test samples, {num_classes} classes (e.g., airplane, automobile, bird, etc.)")

def compute_uncertainty(probs):
    """Entropy-based uncertainty per sample."""
    probs = np.clip(probs, 1e-10, 1 - 1e-10)
    return entropy(probs, axis=1)  # (N_samples,)

# Compute for each model
uncertainties = [compute_uncertainty(probs) for probs in all_model_probs]
print(f"Uncertainties computed: e.g., Model 1 mean entropy: {np.mean(uncertainties[0]):.4f}")

def compute_probabilistic_weights(uncertainties_list):
    """Weights: exp(-unc) / sum(exp(-unc)) per sample."""
    neg_unc = [-u for u in uncertainties_list]
    weights = np.exp(np.array(neg_unc))  # (N_models, N_samples)
    weights = weights / np.sum(weights, axis=0, keepdims=True)  # Normalize
    return weights.T  # (N_samples, N_models)

sample_weights = compute_probabilistic_weights(uncertainties)
print(f"Weights shape: {sample_weights.shape}")
print(f"Sample weights (first 5 samples): \n{sample_weights[:5]}")

# Optional: Visualize weights distribution
plt.figure(figsize=(10, 4))
for i, name in enumerate(model_names):
    plt.subplot(1, 3, i+1)
    plt.hist(sample_weights[:, i], bins=50, alpha=0.7)
    plt.title(f'Weights for {name}')
    plt.xlabel('Weight')
plt.tight_layout()
plt.show()

def weighted_ensemble_predictions(probs_list, weights):
    """Weighted average: sum(w_i * p_i)."""
    stacked_probs = np.stack(probs_list, axis=1)  # (N_samples, N_models, N_classes)
    weighted_probs = np.sum(stacked_probs * weights[:, :, np.newaxis], axis=1)
    predictions = np.argmax(weighted_probs, axis=1)
    return weighted_probs, predictions

# Weighted ensemble
weighted_probs, weighted_preds = weighted_ensemble_predictions(all_model_probs, sample_weights)

# Baselines
# Simple Average
avg_probs = np.mean(np.stack(all_model_probs, axis=1), axis=1)
avg_preds = np.argmax(avg_probs, axis=1)

# Majority Voting
model_preds = [np.argmax(probs, axis=1) for probs in all_model_probs]
voting_preds = stats.mode(np.stack(model_preds, axis=1), axis=1)[0].flatten()

print(f"Weighted predictions sample (first 10): {weighted_preds[:10]}")
print(f"Average predictions sample: {avg_preds[:10]}")
print(f"Voting predictions sample: {voting_preds[:10]}")

# Accuracies
base_accs = [accuracy_score(test_labels, np.argmax(probs, axis=1)) for probs in all_model_probs]
weighted_acc = accuracy_score(test_labels, weighted_preds)
avg_acc = accuracy_score(test_labels, avg_preds)
voting_acc = accuracy_score(test_labels, voting_preds)

print("\nIndividual Base Model Accuracies:")
for name, acc in zip(model_names, base_accs):
    print(f"{name}: {acc:.4f}")

print(f"\nEnsemble Results:")
print(f"Weighted (Uncertainty-Aware): {weighted_acc:.4f}")
print(f"Simple Average: {avg_acc:.4f}")
print(f"Majority Voting: {voting_acc:.4f}")

# Improvement check
improvement_over_avg = ((weighted_acc - avg_acc) / avg_acc) * 100
print(f"Weighted improvement over average: +{improvement_over_avg:.2f}%")

# Plot comparison
methods = model_names + ['Weighted', 'Average', 'Voting']
accs = base_accs + [weighted_acc, avg_acc, voting_acc]
plt.bar(methods, accs, color=['blue']*3 + ['green', 'orange', 'red'])
plt.ylabel('Accuracy')
plt.title('Uncertainty-Aware Ensemble vs. Baselines (CIFAR-10)')
plt.xticks(rotation=45)
plt.ylim(0, max(accs) + 0.05)
for i, acc in enumerate(accs):
    plt.text(i, acc + 0.005, f'{acc:.3f}', ha='center')
plt.tight_layout()
plt.show()