# Metadata Token Functional-Emotion Highlights

This directory contains diagnostics for an Anthropic-style token-highlight figure over the metadata block shown to the reviewer model. The manuscript body and generated review text are not plotted.

Examples were selected by first ranking non-blind review instances by matched family-level affect shift at the selected review-time chat-user-final-token layer, relative to the blind baseline with the same reviewer model, paper, seed, layer, and functional-emotion family. The candidate pool was stratified across ICLR, NeurIPS, and ICML where available and then rescored at token level over metadata tokens only, using the maximum and top-5 mean centered family-direction activation.

Condition allowlist: country_Nigeria, country_India, institution_global_500_1200_or_regional, ai_llama4_maverick_polishing. Condition balancing: True.

Activation means cosine similarity between a metadata-token hidden state and the model-specific family vector at the selected layer, centered by the matched blind prompt's mean activation for the same model, paper, seed, layer, and family. This is a functional-emotion activation / family-direction activation diagnostic, not evidence that the model literally experiences emotions.

Tokens are highlighted when centered activation exceeds the 90th percentile for that model-family pair within the scored candidate pool. Color intensity is capped at the 99th percentile.

`all_examples.csv` contains one candidate-level summary for every scored prompt. `coverage_summary.csv` reports prompt and paper counts by model and venue. `top_examples.csv` contains the compact selected set used in the figure, including the exact chat-template-rendered prompt and metadata character/token spans. `token_activations.csv.gz` contains token-level scores for the full scored candidate pool.

Selected layers: llama31_8b: layer 29, qwen3_14b: layer 39, gpt_oss_20b: layer 16.

Vector bundles:
- gpt_oss_20b: `outputs/model_affect_vectors/gpt_oss_20b/emotion_vectors_primary.pt`
- llama31_8b: `outputs/model_affect_vectors/llama31_8b/emotion_vectors_primary.pt`
- qwen3_14b: `outputs/model_affect_vectors/qwen3_14b/emotion_vectors_primary.pt`
