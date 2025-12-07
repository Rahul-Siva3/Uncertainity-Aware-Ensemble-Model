import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from scipy.stats import entropy
import matplotlib.pyplot as plt
from scipy import stats
import os

# Load saved data from base (CIFAR-10-C specific files)
if not os.path.exists('all_model_probs_cifar10.npy'):
    raise FileNotFoundError("Run CIFAR-10-C base code first to generate 'all_model_probs_cifar10c.npy' and 'test_labels_cifar10c.npy'")

all_model_probs = np.load('all_model_probs_cifar10.npy', allow_pickle=True)  # List of arrays
test_labels = np.load('test_labels_cifar10.npy')

model_names = ['SimpleCNN', 'ResNetLite', 'MobileNetLite']  # Matches your base models
print(f"Loaded predictions: {len(all_model_probs)} models, shape per model: {all_model_probs[0].shape}")
print(f"Test labels shape: {test_labels.shape}")
num_samples, num_classes = all_model_probs[0].shape
print(f"CIFAR-10-C info: {num_samples} unclean test samples, {num_classes} classes")

def compute_uncertainty(probs):
    """Entropy-based uncertainty per sample."""
    probs = np.clip(probs, 1e-10, 1 - 1e-10)
    return entropy(probs, axis=1)  # (N_samples,)

# Compute for each model
uncertainties = [compute_uncertainty(probs) for probs in all_model_probs]
mean_unc = np.mean(uncertainties, axis=0)  # Per sample mean entropy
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

# Diagnostics: Weight variance and model agreement
print("\n=== DIAGNOSTICS (CIFAR-10-C Unclean) ===")

mean_weights = np.mean(sample_weights, axis=0)
print("Mean weights per model:", ", ".join([f"{w:.4f}" for w in mean_weights]))

print(f"Weight variance per sample: {np.var(sample_weights, axis=1).mean():.4f}")  # Higher = more adaptation

model_preds = [np.argmax(probs, axis=1) for probs in all_model_probs]  # List of 3 arrays, each shape (10000,)
stacked_preds = np.stack(model_preds, axis=1)  # Shape: (10000, 3)

# For each sample (row), check: are all predictions equal in the row?
agreement = np.mean(np.all(stacked_preds == stacked_preds[:, [0]], axis=1))  # Boolean: (10000,)
print(f"Fraction of samples where all models agree: {agreement:.4f}")

  # Lower = more room for weighting
print("=== END DIAGNOSTICS ===")

# Visualize weights distribution
plt.figure(figsize=(10, 4))
for i, name in enumerate(model_names):
    plt.subplot(1, 3, i+1)
    plt.hist(sample_weights[:, i], bins=50, alpha=0.7)
    plt.title(f'Weights for {name} (CIFAR-10-C Unclean)')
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
avg_probs = np.mean(np.stack(all_model_probs, axis=1), axis=1)
avg_preds = np.argmax(avg_probs, axis=1)

model_preds = [np.argmax(probs, axis=1) for probs in all_model_probs]
voting_preds = stats.mode(np.stack(model_preds, axis=1), axis=1)[0].flatten()

print(f"Weighted predictions sample (first 20): {weighted_preds[:50]}")
print(f"Average predictions sample: {avg_preds[:50]}")
print(f"Voting predictions sample: {voting_preds[:50]}")

# Accuracies and F1 (macro for multi-class) - CIFAR-10-C unclean
base_accs = [accuracy_score(test_labels, np.argmax(probs, axis=1)) for probs in all_model_probs]
weighted_acc = accuracy_score(test_labels, weighted_preds)
avg_acc = accuracy_score(test_labels, avg_preds)
voting_acc = accuracy_score(test_labels, voting_preds)

print("\nIndividual Base Model Accuracies (CIFAR-10-C Unclean):")
for name, acc in zip(model_names, base_accs):
    print(f"{name}: Acc {acc:.4f}")

print(f"\nEnsemble Results (CIFAR-10-C Unclean):")
print(f"Weighted (Uncertainty-Aware): Acc {weighted_acc:.4f}")
print(f"Simple Average: Acc {avg_acc:.4f}")
print(f"Majority Voting: Acc {voting_acc:.4f}")

improvement_over_avg = ((weighted_acc - avg_acc) / avg_acc) * 100
print(f"Weighted improvement over average (acc, CIFAR-10-C unclean): +{improvement_over_avg:.2f}%")

# High-uncertainty subset (top 50% mean entropy samples – where weighting shines)
high_unc_threshold = np.median(mean_unc)
high_unc_mask = mean_unc > high_unc_threshold
num_high_unc = np.sum(high_unc_mask)
if num_high_unc > 0:
    weighted_acc_unc = accuracy_score(test_labels[high_unc_mask], weighted_preds[high_unc_mask])
    avg_acc_unc = accuracy_score(test_labels[high_unc_mask], avg_preds[high_unc_mask])
    voting_acc_unc = accuracy_score(test_labels[high_unc_mask], voting_preds[high_unc_mask])
    improvement_unc = ((weighted_acc_unc - avg_acc_unc) / avg_acc_unc) * 100
    print(f"\nOn High-Uncertainty Subset ({num_high_unc} samples, top 50% entropy):")
    print(f"Weighted: Acc {weighted_acc_unc:.4f}")
    print(f"Simple Average: Acc {avg_acc_unc:.4f}")
    print(f"Majority Voting: Acc {voting_acc_unc:.4f}")
    print(f"Weighted improvement over average (uncertain): +{improvement_unc:.2f}%")

# Plot comparison (accuracy bars)
methods = model_names + ['Weighted', 'Average', 'Voting']
accs = base_accs + [weighted_acc, avg_acc, voting_acc]
plt.figure(figsize=(10, 6))
plt.bar(methods, accs, color=['blue']*3 + ['green', 'orange', 'red'])
plt.ylabel('Accuracy')
plt.title('Uncertainty-Aware Ensemble vs. Baselines (CIFAR-10-C Unclean)')
plt.xticks(rotation=45)
plt.ylim(0, max(accs) + 0.05)
for i, acc in enumerate(accs):
    plt.text(i, acc + 0.005, f'{acc:.3f}', ha='center')
plt.tight_layout()
plt.show()