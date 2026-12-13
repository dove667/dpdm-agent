# Evaluation protocol

We reproduce the decision pipeline on a small public subset. The original prompts, record IDs and exact LimiX release used in DPDM were unavailable. The scores here should be compared across methods within this repository.

## Construct one decision per row

**ToolPRMBench.** Use the public train files as history pools and the two complete test files as queries. Exclude training rows with a test conversation after key-sorted JSON serialization. This removes 51 ToolSandbox rows covering 15 distinct conversations, and zero BFCL rows. Assert that source IDs and full prompts are disjoint across splits. Within a split several decisions may share a trajectory.

Show the conversation, compact tool signatures and both possible next actions. Shuffle candidate order with a fixed random stream (42 per suite). Predict the position of the preferred action. Metadata, rationales, error types and milestone annotations are hidden. BFCL here refers to the pairwise tool-use suite, distinct from the paper's BFCL Callability task.

**ToolACE.** Shuffle records with seed 42. Keep the English JSON tool template and the first occurrence of each case-folded, trimmed request. Take the first 128 unique requests as queries and the next 256 as history. Show the tool list and first request. Derive the label from the first assistant response using the dataset's bracketed call syntax. This is a format heuristic. Later turns and tool results are hidden. Splitting by request allows the same API in both sets.

## Compare like with like

1. Encode a row using the Qwen chat template with thinking disabled. Read the normalized final layer at the last non-padding prompt token. The prompt contains the candidates but no history labels. For direct prompting, compare next-token logits for A/B or A/B/C. Use four labeled chat demonstrations for few-shot.
2. For each seed (11, 23, 47), permute the history pool without replacement. Use nested prefixes of 4, 32 and 128 rows. Queries never change. Four-shot prompting uses only seed 11, so the matched comparison uses that seed alone.
3. Fit PCA on L2-normalized history states. Fit word TF-IDF and truncated SVD on history prompts. Concatenate the two projections, each capped at 32 dimensions and history size minus one. No extra native fields are used. Refit for each prefix and transform queries without fitting on them.
4. Compare the historical majority, standardized Euclidean KNN (up to five neighbors), standardized logistic regression, XGBoost and LimiX-2. They receive the same rows, features and targets. LimiX uses the packaged classification configuration with 32 pipelines and retrieval disabled. Unseen labels cannot win. With one observed class every historical predictor returns that class.
5. Count exact matches. Report accuracy in percent and average the three task accuracies with equal weight. Compute the sample standard deviation over seed-level means. The three seeds measure sensitivity to sampled histories, not uncertainty over unseen tasks.

## What differs from the paper?

The full study covers 50 benchmarks. We use one encoder, a single target prompt per record, our own feature and prompt budgets, public ToolPRMBench partitions and a sampled ToolACE split. The four-shot setting fixes prompt cost at a small number of examples. It does not reproduce the paper's largest completed context search. Comparing four demonstrations with 128 historical rows changes both method and feedback budget.

DPDM Appendix F tests label permutation, repeated records and semantic features. This experiment varies the amount of random history. It does not optimize which records to retain under a memory limit.
