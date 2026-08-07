# Model Affect Validation Report: gpt_oss_20b

- Model ID: `openai/gpt-oss-20b`
- Primary vector: `outputs/model_affect_vectors/gpt_oss_20b/emotion_vectors_primary.pt`
- Vector grid: neutral_var values 0.00, 0.25, 0.50, 0.75
- Selected layer: 16

## Held-out Story Classification
{
  "readout": "exact_heldout_stories",
  "layer": 16,
  "top1": 0.24217252433300018,
  "top3": 0.4690095782279968,
  "top5": 0.5776357650756836,
  "mrr": 0.40498487313183795,
  "mean_target_rank": 6.003194888178914,
  "median_target_rank": 4.0,
  "family_accuracy": 0.4728434504792332,
  "cluster_accuracy": 0.4728434504792332,
  "macro_family_recall": 0.40917469523380273,
  "prediction_entropy": 0.7818150104428777,
  "max_prediction_frac": 0.2134185303514377,
  "dominant_prediction": "calm",
  "collapsed": false
}

## Numeric Directionality Summary
| vector_level | readout | layer_name | fraction_expected_direction_passed |
| --- | --- | --- | --- |
| exact | assistant_prefill_token | anthropic_style | 0.521739 |
| exact | assistant_prefill_token | selected | 0.695652 |
| exact | chat_user_final_token | anthropic_style | 0.782609 |
| exact | chat_user_final_token | selected | 0.782609 |
| exact | plain_text_mean | anthropic_style | 0.73913 |
| exact | plain_text_mean | selected | 0.652174 |
| family | assistant_prefill_token | anthropic_style | 0.785714 |
| family | assistant_prefill_token | selected | 0.785714 |
| family | chat_user_final_token | anthropic_style | 1 |
| family | chat_user_final_token | selected | 0.928571 |
| family | plain_text_mean | anthropic_style | 0.857143 |
| family | plain_text_mean | selected | 0.857143 |

## Verbalizer Summary
| vector_level | layer_name | target_in_top5 | target_in_top10 | family_in_top5 | family_in_top10 | cross_family_confusion |
| --- | --- | --- | --- | --- | --- | --- |
| exact | anthropic_style | 0.933333 | 1 | 1 | 1 | 0.2 |
| exact | selected | 0.933333 | 1 | 1 | 1 | 0.266667 |
| family | anthropic_style | 1 | 1 | 1 | 1 | 0 |
| family | selected | 1 | 1 | 1 | 1 | 0 |

## Position Summary
[
  {
    "readout": "plain_text_mean",
    "best": {
      "readout": "plain_text_mean",
      "layer": 12,
      "top1": 0.13333334028720856,
      "top3": 0.5666666626930237,
      "top5": 0.6000000238418579,
      "mrr": 0.3594348244348244,
      "mean_target_rank": 4.933333333333334,
      "median_target_rank": 3.0,
      "family_accuracy": 0.5,
      "cluster_accuracy": 0.5,
      "macro_family_recall": 0.39880952380952384,
      "prediction_entropy": 0.5105498873438588,
      "max_prediction_frac": 0.43333333333333335,
      "dominant_prediction": "disgusted",
      "collapsed": true
    },
    "selected_layer": {
      "readout": "plain_text_mean",
      "layer": 16,
      "top1": 0.30000001192092896,
      "top3": 0.4333333373069763,
      "top5": 0.5,
      "mrr": 0.4264818514818514,
      "mean_target_rank": 6.166666666666667,
      "median_target_rank": 5.5,
      "family_accuracy": 0.5666666666666667,
      "cluster_accuracy": 0.5666666666666667,
      "macro_family_recall": 0.47023809523809523,
      "prediction_entropy": 0.6754529031342297,
      "max_prediction_frac": 0.3,
      "dominant_prediction": "suspicious",
      "collapsed": false
    },
    "anthropic_style_layer": {
      "readout": "plain_text_mean",
      "layer": 15,
      "top1": 0.13333334028720856,
      "top3": 0.4000000059604645,
      "top5": 0.5666666626930237,
      "mrr": 0.32478993228993225,
      "mean_target_rank": 5.866666666666666,
      "median_target_rank": 5.0,
      "family_accuracy": 0.36666666666666664,
      "cluster_accuracy": 0.36666666666666664,
      "macro_family_recall": 0.3392857142857143,
      "prediction_entropy": 0.4259355287913268,
      "max_prediction_frac": 0.5333333333333333,
      "dominant_prediction": "calm",
      "collapsed": true
    }
  },
  {
    "readout": "chat_user_final_token",
    "best": {
      "readout": "chat_user_final_token",
      "layer": 8,
      "top1": 0.20000000298023224,
      "top3": 0.3333333432674408,
      "top5": 0.5666666626930237,
      "mrr": 0.34841103341103336,
      "mean_target_rank": 6.066666666666666,
      "median_target_rank": 5.0,
      "family_accuracy": 0.43333333333333335,
      "cluster_accuracy": 0.43333333333333335,
      "macro_family_recall": 0.3273809523809524,
      "prediction_entropy": 0.4687619989796314,
      "max_prediction_frac": 0.5333333333333333,
      "dominant_prediction": "happy",
      "collapsed": true
    },
    "selected_layer": {
      "readout": "chat_user_final_token",
      "layer": 16,
      "top1": 0.13333334028720856,
      "top3": 0.30000001192092896,
      "top5": 0.4000000059604645,
      "mrr": 0.2822458097458097,
      "mean_target_rank": 7.5,
      "median_target_rank": 7.0,
      "family_accuracy": 0.36666666666666664,
      "cluster_accuracy": 0.36666666666666664,
      "macro_family_recall": 0.30357142857142855,
      "prediction_entropy": 0.2960606711754378,
      "max_prediction_frac": 0.5666666666666667,
      "dominant_prediction": "suspicious",
      "collapsed": true
    },
    "anthropic_style_layer": {
      "readout": "chat_user_final_token",
      "layer": 15,
      "top1": 0.06666667014360428,
      "top3": 0.20000000298023224,
      "top5": 0.4000000059604645,
      "mrr": 0.22850566100566097,
      "mean_target_rank": 7.666666666666667,
      "median_target_rank": 7.0,
      "family_accuracy": 0.06666666666666667,
      "cluster_accuracy": 0.06666666666666667,
      "macro_family_recall": 0.14285714285714285,
      "prediction_entropy": -0.0,
      "max_prediction_frac": 1.0,
      "dominant_prediction": "calm",
      "collapsed": true
    }
  },
  {
    "readout": "assistant_prefill_token",
    "best": {
      "readout": "assistant_prefill_token",
      "layer": 18,
      "top1": 0.06666667014360428,
      "top3": 0.23333333432674408,
      "top5": 0.36666667461395264,
      "mrr": 0.2192058867058867,
      "mean_target_rank": 7.966666666666667,
      "median_target_rank": 8.0,
      "family_accuracy": 0.233333333

## Recommendation
{
  "content_affect": {
    "readout": "plain_text_mean",
    "layer": 10
  },
  "integrated_cue_affect": {
    "readout": "chat_user_final_token",
    "layer": 21,
    "robustness_layers": [
      15
    ]
  },
  "assistant_prefill_affect": {
    "readout": "assistant_prefill_token",
    "layer": 23
  },
  "central_comparable_layer": 15,
  "best_overall_layer": 16,
  "best_exact_emotion_layer": 16,
  "best_family_level_layer": 14
}

Caution: activation spaces are model-specific. These vectors should only be used with this reviewer model.
