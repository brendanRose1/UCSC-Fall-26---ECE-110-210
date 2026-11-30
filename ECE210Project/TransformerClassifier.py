import os
import numpy as np
from datasets import load_dataset, load_from_disk
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import f1_score, roc_auc_score

out_of_scope_value = -1

# Download dataset once and take from local version
DATA_DIR = "clinc150_local"

if os.path.exists(DATA_DIR):
    dataset = load_from_disk(DATA_DIR)
else:
    dataset = load_dataset("DeepPavlov/clinc150")  # returns a DatasetDict with all splits
    dataset.save_to_disk(DATA_DIR)

# Download the sentence transformer once and load it from the local copy
MODEL_DIR = "minilm_local"

if os.path.exists(MODEL_DIR):
    encoder = SentenceTransformer(MODEL_DIR)
else:
    encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    encoder.save(MODEL_DIR)

model = LogisticRegressionCV(
    Cs=[1, 10, 100],     # fewer candidates than the default 10
    cv=3,
    scoring="accuracy",  # silences the scoring FutureWarning
    l1_ratios=(0,),      # silences the l1_ratios FutureWarning
    use_legacy_attributes=False,
    max_iter=1000,
    n_jobs=1,            # more jobs = more copies in RAM
)


def load_split(split):
    # Returns (utterances, labels as np.array with None -> -1)
    labels = np.array([out_of_scope_value if l is None else l for l in split["label"]])
    return split["utterance"], labels


def embed(utterances, **kwargs):
    # Turns each utterance into a vector using the sentence transformer
    return encoder.encode(utterances, batch_size=64, **kwargs)


def safe_div(a, b):
    # Division that returns 0.0 instead of crashing when the denominator is 0
    if b == 0:
        return 0.0
    return float(a / b)


# Prints all statistics for one split. `probability` is model.predict_proba output:
# one row per query, one column per intent.
def evaluate(name, utterances, labels, probability, threshold, n_show=10):
    # How sure the model is about its best guess for each query
    confidence = probability.max(axis=1)

    # True/False for each query
    is_oos = labels == out_of_scope_value    # query really is out-of-scope
    accepted = confidence >= threshold       # model was confident enough to answer

    # the four sets
    tp = (~is_oos & accepted).sum()    # in-scope, accepted
    fn = (~is_oos & ~accepted).sum()   # in-scope, rejected
    fp = (is_oos & accepted).sum()     # out-of-scope, accepted
    tn = (is_oos & ~accepted).sum()    # out-of-scope, rejected

    # Metrics from those four counts
    accuracy = safe_div(tp + tn, tp + tn + fp + fn)
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    specificity = safe_div(tn, tn + fp)

    # The model's best intent for each query...
    best_class_index = probability.argmax(axis=1)       # column number of the highest probability
    top_intent = model.classes_[best_class_index]       # convert column number to intent label
    # ...but replace it with -1 (out-of-scope) when the model wasn't confident enough
    final_pred = np.where(accepted, top_intent, out_of_scope_value)

    # Macro-F1, how well it classifies all intents
    macro_f1 = f1_score(labels, final_pred, average="macro")

    # OOS AUROC, how well the confidence scores in/out of scope queries
    # (low confidence should mean out-of-scope, hence 1 - confidence)
    oos_auroc = roc_auc_score(is_oos, 1 - confidence)

    print(f"\n===== {name} (threshold = {threshold:.4f}) =====")
    print("TP:", tp, "FN:", fn)
    print("FP:", fp, "TN:", tn)
    print(f"accuracy:    {accuracy:.4f}")
    print(f"precision:   {precision:.4f}")
    print(f"recall:      {recall:.4f}")
    print(f"specificity: {specificity:.4f}")
    print(f"macro-F1:    {macro_f1:.4f}")
    print(f"OOS AUROC:   {oos_auroc:.4f}")

    # Look at the most confident false positives
    # (out-of-scope queries that the model wrongly accepted)
    fp_indices = np.where(is_oos & accepted)[0]    # positions of those queries in the split
    fp_confidences = confidence[fp_indices]        # the model's confidence for just those queries
    most_confident_first = np.argsort(-fp_confidences)   # sorting the negatives puts the biggest first
    fp_indices = fp_indices[most_confident_first]  # reorder the positions to match
    fp_indices = fp_indices[:n_show]               # keep only the top n_show

    for i in fp_indices:
        print(f"{confidence[i]:.2f}  {utterances[i]!r}")


train_utterances, training_labels = load_split(dataset["train"])
validation_utterances, validation_labels = load_split(dataset["validation"])
test_utterances, test_labels = load_split(dataset["test"])

# train in-scope (ignores -1 oos values)
in_scope_mask = training_labels != out_of_scope_value
in_scope_training_utterances = [u for u, keep in zip(train_utterances, in_scope_mask) if keep]
in_scope_training_labels = training_labels[in_scope_mask]

training_weighted_utterances = embed(in_scope_training_utterances, show_progress_bar=True)

# trains model on dataset
model.fit(training_weighted_utterances, in_scope_training_labels)

# Validation set: turn text into embeddings, then get probabilities for every intent
validation_weighted_utterances = embed(validation_utterances)
validation_probability = model.predict_proba(validation_weighted_utterances)
validation_confidence = validation_probability.max(axis=1)

# Pick the threshold so that 95% of the in-scope validation queries are accepted
in_scope_validation_confidence = validation_confidence[validation_labels != out_of_scope_value]
threshold = float(np.quantile(in_scope_validation_confidence, 0.05))

evaluate("validation", validation_utterances, validation_labels, validation_probability, threshold)

# Test set (same threshold, picked from validation only)
test_weighted_utterances = embed(test_utterances)
test_probability = model.predict_proba(test_weighted_utterances)

evaluate("test", test_utterances, test_labels, test_probability, threshold)