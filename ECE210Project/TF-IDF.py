import os
import numpy as np
from datasets import load_dataset, load_from_disk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegressionCV

# macro-f1 and AUROC
from sklearn.metrics import f1_score, roc_auc_score

out_of_scope_value = -1

# Download dataset once and take from local version
DATA_DIR = "clinc150_local"

if os.path.exists(DATA_DIR):
    dataset = load_from_disk(DATA_DIR)
else:
    dataset = load_dataset("DeepPavlov/clinc150")  # returns a DatasetDict with all splits
    dataset.save_to_disk(DATA_DIR)

tfidf = TfidfVectorizer(
    ngram_range=(1, 2),
    min_df=2,            # drop n-grams that appear only once
    max_features=30000,
    sublinear_tf=True,
)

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


def embed(utterances):
    return tfidf.transform(utterances)


train_utterances, training_labels = load_split(dataset["train"])
validation_utterances, validation_labels = load_split(dataset["validation"])
test_utterances, test_labels = load_split(dataset["test"])

# train in-scope (ignores -1 oos values)
in_scope_mask = training_labels != out_of_scope_value
in_scope_training_utterances = [u for u, keep in zip(train_utterances, in_scope_mask) if keep]
in_scope_training_labels = training_labels[in_scope_mask]

training_weighted_utterances = tfidf.fit_transform(in_scope_training_utterances)

# trains model on dataset
model.fit(training_weighted_utterances, in_scope_training_labels)

# Prints all statistics for one split. `probability` is model.predict_proba output
def evaluate(name, utterances, labels, probability, threshold, n_show=10):
    confidence = probability.max(axis=1)
    is_oos = labels == out_of_scope_value
    accepted = confidence >= threshold

    # the four sets
    tp = (~is_oos & accepted).sum()    # in-scope, accepted
    fn = (~is_oos & ~accepted).sum()   # in-scope, rejected
    fp = (is_oos & accepted).sum()     # out-of-scope, accepted
    tn = (is_oos & ~accepted).sum()    # out-of-scope, rejected

    def safe_div(a, b):
        return float(a / b) if b else 0.0

    # the model's top intent for each query, then reject low-confidence ones as -1
    top_intent = model.classes_[probability.argmax(axis=1)]
    final_pred = np.where(accepted, top_intent, out_of_scope_value)

    print(f"\n===== {name} (threshold = {threshold:.4f}) =====")
    print("TP:", tp, "FN:", fn)
    print("FP:", fp, "TN:", tn)
    print(f"accuracy:    {safe_div(tp + tn, tp + tn + fp + fn):.4f}")
    print(f"precision:   {safe_div(tp, tp + fp):.4f}")
    print(f"recall:      {safe_div(tp, tp + fn):.4f}")
    print(f"specificity: {safe_div(tn, tn + fp):.4f}")

    # Macro-F1, how well it classifies all intents
    print(f"macro-F1:    {f1_score(labels, final_pred, average='macro'):.4f}")

    # OOS AUROC, how well the confidence scores in/out of scope queries
    print(f"OOS AUROC:   {roc_auc_score(is_oos, 1 - confidence):.4f}")

    # look at the most confident false positives
    fp_idx = np.where(is_oos & accepted)[0]
    fp_idx = fp_idx[np.argsort(-confidence[fp_idx])][:n_show]
    for i in fp_idx:
        print(f"{confidence[i]:.2f}  {utterances[i]!r}")


# Repeat for validation set
validation_weighted_utterances = embed(validation_utterances)

validation_probability = model.predict_proba(validation_weighted_utterances)  # produces array of probabilities for each class
validation_confidence = validation_probability.max(axis=1)

# confidences split by true label, sorted
prob_of_in_scope_validation = np.sort(validation_confidence[validation_labels != out_of_scope_value])
prob_of_out_scope_validation = np.sort(validation_confidence[validation_labels == out_of_scope_value])
threshold = float(np.quantile(prob_of_in_scope_validation, 0.05))

evaluate("validation", validation_utterances, validation_labels, validation_probability, threshold)

# Repeat for test set (same threshold, picked from validation only)
test_weighted_utterances = embed(test_utterances)
test_probability = model.predict_proba(test_weighted_utterances)

evaluate("test", test_utterances, test_labels, test_probability, threshold)