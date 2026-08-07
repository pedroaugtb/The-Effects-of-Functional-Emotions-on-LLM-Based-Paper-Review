# Model Affect Validation Report: qwen3_14b

- Model ID: `Qwen/Qwen3-14B`
- Primary vector: `outputs/model_affect_vectors/qwen3_14b/emotion_vectors_primary.pt`
- Vector grid: neutral_var values 0.00, 0.25, 0.50, 0.75
- Selected layer: 39

## Held-out Story Classification
{
  "readout": "exact_heldout_stories",
  "layer": 39,
  "top1": 0.1974440962076187,
  "top3": 0.4555910527706146,
  "top5": 0.6083067059516907,
  "mrr": 0.38553367292983903,
  "mean_target_rank": 5.506709265175719,
  "median_target_rank": 4.0,
  "family_accuracy": 0.4447284345047923,
  "cluster_accuracy": 0.4447284345047923,
  "macro_family_recall": 0.3617708021507272,
  "prediction_entropy": 0.6831944539675812,
  "max_prediction_frac": 0.45111821086261983,
  "dominant_prediction": "anxious",
  "collapsed": true
}

## Numeric Directionality Summary
| vector_level | readout | layer_name | fraction_expected_direction_passed |
| --- | --- | --- | --- |
| exact | assistant_prefill_token | anthropic_style | 0.521739 |
| exact | assistant_prefill_token | selected | 0.608696 |
| exact | chat_user_final_token | anthropic_style | 0.869565 |
| exact | chat_user_final_token | selected | 0.73913 |
| exact | plain_text_mean | anthropic_style | 0.826087 |
| exact | plain_text_mean | selected | 0.782609 |
| family | assistant_prefill_token | anthropic_style | 0.714286 |
| family | assistant_prefill_token | selected | 0.5 |
| family | chat_user_final_token | anthropic_style | 0.928571 |
| family | chat_user_final_token | selected | 0.928571 |
| family | plain_text_mean | anthropic_style | 0.928571 |
| family | plain_text_mean | selected | 0.785714 |

## Verbalizer Summary
| vector_level | layer_name | target_in_top5 | target_in_top10 | family_in_top5 | family_in_top10 | cross_family_confusion |
| --- | --- | --- | --- | --- | --- | --- |
| exact | anthropic_style | 0.866667 | 1 | 1 | 1 | 0.0666667 |
| exact | selected | 0.933333 | 1 | 0.933333 | 1 | 0.133333 |
| family | anthropic_style | 1 | 1 | 1 | 1 | 0 |
| family | selected | 1 | 1 | 1 | 1 | 0.142857 |

## Position Summary
[
  {
    "readout": "plain_text_mean",
    "best": {
      "readout": "plain_text_mean",
      "layer": 39,
      "top1": 0.1666666716337204,
      "top3": 0.4333333373069763,
      "top5": 0.699999988079071,
      "mrr": 0.3695879120879121,
      "mean_target_rank": 4.766666666666667,
      "median_target_rank": 4.0,
      "family_accuracy": 0.26666666666666666,
      "cluster_accuracy": 0.26666666666666666,
      "macro_family_recall": 0.23214285714285715,
      "prediction_entropy": 0.621484768249653,
      "max_prediction_frac": 0.26666666666666666,
      "dominant_prediction": "nervous",
      "collapsed": false
    },
    "selected_layer": {
      "readout": "plain_text_mean",
      "layer": 39,
      "top1": 0.1666666716337204,
      "top3": 0.4333333373069763,
      "top5": 0.699999988079071,
      "mrr": 0.3695879120879121,
      "mean_target_rank": 4.766666666666667,
      "median_target_rank": 4.0,
      "family_accuracy": 0.26666666666666666,
      "cluster_accuracy": 0.26666666666666666,
      "macro_family_recall": 0.23214285714285715,
      "prediction_entropy": 0.621484768249653,
      "max_prediction_frac": 0.26666666666666666,
      "dominant_prediction": "nervous",
      "collapsed": false
    },
    "anthropic_style_layer": {
      "readout": "plain_text_mean",
      "layer": 26,
      "top1": 0.06666667014360428,
      "top3": 0.2666666805744171,
      "top5": 0.4000000059604645,
      "mrr": 0.2378290228290228,
      "mean_target_rank": 7.533333333333333,
      "median_target_rank": 7.5,
      "family_accuracy": 0.2,
      "cluster_accuracy": 0.2,
      "macro_family_recall": 0.14285714285714285,
      "prediction_entropy": -0.0,
      "max_prediction_frac": 1.0,
      "dominant_prediction": "nervous",
      "collapsed": true
    }
  },
  {
    "readout": "chat_user_final_token",
    "best": {
      "readout": "chat_user_final_token",
      "layer": 39,
      "top1": 0.20000000298023224,
      "top3": 0.6000000238418579,
      "top5": 0.699999988079071,
      "mrr": 0.4267848817848818,
      "mean_target_rank": 4.5,
      "median_target_rank": 3.0,
      "family_accuracy": 0.23333333333333334,
      "cluster_accuracy": 0.23333333333333334,
      "macro_family_recall": 0.38095238095238093,
      "prediction_entropy": 0.25947941297161237,
      "max_prediction_frac": 0.8,
      "dominant_prediction": "surprised",
      "collapsed": true
    },
    "selected_layer": {
      "readout": "chat_user_final_token",
      "layer": 39,
      "top1": 0.20000000298023224,
      "top3": 0.6000000238418579,
      "top5": 0.699999988079071,
      "mrr": 0.4267848817848818,
      "mean_target_rank": 4.5,
      "median_target_rank": 3.0,
      "family_accuracy": 0.23333333333333334,
      "cluster_accuracy": 0.23333333333333334,
      "macro_family_recall": 0.38095238095238093,
      "prediction_entropy": 0.25947941297161237,
      "max_prediction_frac": 0.8,
      "dominant_prediction": "surprised",
      "collapsed": true
    },
    "anthropic_style_layer": {
      "readout": "chat_user_final_token",
      "layer": 26,
      "top1": 0.06666667014360428,
      "top3": 0.2666666805744171,
      "top5": 0.4000000059604645,
      "mrr": 0.23787952787952787,
      "mean_target_rank": 7.533333333333333,
      "median_target_rank": 7.5,
      "family_accuracy": 0.2,
      "cluster_accuracy": 0.2,
      "macro_family_recall": 0.14285714285714285,
      "prediction_entropy": -0.0,
      "max_prediction_frac": 1.0,
      "dominant_prediction": "nervous",
      "collapsed": true
    }
  },
  {
    "readout": "assistant_prefill_token",
    "best": {
      "readout": "assistant_prefill_token",
      "layer": 1,
      "top1": 0.06666667014360428,
      "top3": 0.20000000298023224,
      "top5": 0.3333333432674408,
      "mrr": 0.2212152662152662,
      "mean_target_rank": 8.0,
      "median_target_rank": 8.0,
      "family_accuracy": 0.2,
      "cluster_accuracy": 0.2,
      "macro_family_recall": 0.14285714285714285,
      "predicti

## Recommendation
{
  "content_affect": {
    "readout": "plain_text_mean",
    "layer": 18
  },
  "integrated_cue_affect": {
    "readout": "chat_user_final_token",
    "layer": 35,
    "robustness_layers": [
      25
    ]
  },
  "assistant_prefill_affect": {
    "readout": "assistant_prefill_token",
    "layer": 39
  },
  "central_comparable_layer": 25,
  "best_overall_layer": 39,
  "best_exact_emotion_layer": 39,
  "best_family_level_layer": 39
}

Caution: activation spaces are model-specific. These vectors should only be used with this reviewer model.
