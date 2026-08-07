# Model Affect Validation Report: llama31_8b

- Model ID: `meta-llama/Llama-3.1-8B-Instruct`
- Primary vector: `outputs/model_affect_vectors/llama31_8b/emotion_vectors_primary.pt`
- Vector grid: neutral_var values 0.00, 0.25, 0.50, 0.75
- Selected layer: 29

## Held-out Story Classification
{
  "readout": "exact_heldout_stories",
  "layer": 29,
  "top1": 0.2715654969215393,
  "top3": 0.5277955532073975,
  "top5": 0.6658146977424622,
  "mrr": 0.4494597592680659,
  "mean_target_rank": 4.863258785942492,
  "median_target_rank": 3.0,
  "family_accuracy": 0.5271565495207667,
  "cluster_accuracy": 0.5271565495207667,
  "macro_family_recall": 0.4519693334984706,
  "prediction_entropy": 0.8525991795062375,
  "max_prediction_frac": 0.22108626198083067,
  "dominant_prediction": "afraid",
  "collapsed": false
}

## Numeric Directionality Summary
| vector_level | readout | layer_name | fraction_expected_direction_passed |
| --- | --- | --- | --- |
| exact | assistant_prefill_token | anthropic_style | 0.73913 |
| exact | assistant_prefill_token | selected | 0.652174 |
| exact | chat_user_final_token | anthropic_style | 0.869565 |
| exact | chat_user_final_token | selected | 0.695652 |
| exact | plain_text_mean | anthropic_style | 0.608696 |
| exact | plain_text_mean | selected | 0.782609 |
| family | assistant_prefill_token | anthropic_style | 0.785714 |
| family | assistant_prefill_token | selected | 0.714286 |
| family | chat_user_final_token | anthropic_style | 0.785714 |
| family | chat_user_final_token | selected | 0.857143 |
| family | plain_text_mean | anthropic_style | 0.714286 |
| family | plain_text_mean | selected | 0.714286 |

## Verbalizer Summary
| vector_level | layer_name | target_in_top5 | target_in_top10 | family_in_top5 | family_in_top10 | cross_family_confusion |
| --- | --- | --- | --- | --- | --- | --- |
| exact | anthropic_style | 0.933333 | 0.933333 | 1 | 1 | 0.2 |
| exact | selected | 1 | 1 | 1 | 1 | 0.133333 |
| family | anthropic_style | 1 | 1 | 1 | 1 | 0.142857 |
| family | selected | 1 | 1 | 1 | 1 | 0.142857 |

## Position Summary
[
  {
    "readout": "plain_text_mean",
    "best": {
      "readout": "plain_text_mean",
      "layer": 18,
      "top1": 0.23333333432674408,
      "top3": 0.5666666626930237,
      "top5": 0.6666666865348816,
      "mrr": 0.44062169312169314,
      "mean_target_rank": 4.533333333333333,
      "median_target_rank": 3.0,
      "family_accuracy": 0.6333333333333333,
      "cluster_accuracy": 0.6333333333333333,
      "macro_family_recall": 0.5059523809523809,
      "prediction_entropy": 0.6394006821861751,
      "max_prediction_frac": 0.26666666666666666,
      "dominant_prediction": "suspicious",
      "collapsed": false
    },
    "selected_layer": {
      "readout": "plain_text_mean",
      "layer": 29,
      "top1": 0.23333333432674408,
      "top3": 0.5,
      "top5": 0.6000000238418579,
      "mrr": 0.4114818514818515,
      "mean_target_rank": 5.733333333333333,
      "median_target_rank": 3.5,
      "family_accuracy": 0.4,
      "cluster_accuracy": 0.4,
      "macro_family_recall": 0.375,
      "prediction_entropy": 0.5715859950535791,
      "max_prediction_frac": 0.5,
      "dominant_prediction": "skeptical",
      "collapsed": true
    },
    "anthropic_style_layer": {
      "readout": "plain_text_mean",
      "layer": 21,
      "top1": 0.20000000298023224,
      "top3": 0.5666666626930237,
      "top5": 0.6666666865348816,
      "mrr": 0.42543771043771045,
      "mean_target_rank": 4.9,
      "median_target_rank": 3.0,
      "family_accuracy": 0.6,
      "cluster_accuracy": 0.6,
      "macro_family_recall": 0.5476190476190477,
      "prediction_entropy": 0.7492969812678922,
      "max_prediction_frac": 0.2,
      "dominant_prediction": "proud",
      "collapsed": false
    }
  },
  {
    "readout": "chat_user_final_token",
    "best": {
      "readout": "chat_user_final_token",
      "layer": 30,
      "top1": 0.10000000149011612,
      "top3": 0.5,
      "top5": 0.6000000238418579,
      "mrr": 0.3372425722425722,
      "mean_target_rank": 5.733333333333333,
      "median_target_rank": 3.5,
      "family_accuracy": 0.36666666666666664,
      "cluster_accuracy": 0.36666666666666664,
      "macro_family_recall": 0.25,
      "prediction_entropy": 0.5482545560732591,
      "max_prediction_frac": 0.36666666666666664,
      "dominant_prediction": "happy",
      "collapsed": true
    },
    "selected_layer": {
      "readout": "chat_user_final_token",
      "layer": 29,
      "top1": 0.2666666805744171,
      "top3": 0.4333333373069763,
      "top5": 0.5333333611488342,
      "mrr": 0.4151314426314426,
      "mean_target_rank": 5.9,
      "median_target_rank": 5.0,
      "family_accuracy": 0.43333333333333335,
      "cluster_accuracy": 0.43333333333333335,
      "macro_family_recall": 0.48214285714285715,
      "prediction_entropy": 0.484008570370224,
      "max_prediction_frac": 0.5,
      "dominant_prediction": "surprised",
      "collapsed": true
    },
    "anthropic_style_layer": {
      "readout": "chat_user_final_token",
      "layer": 21,
      "top1": 0.20000000298023224,
      "top3": 0.3333333432674408,
      "top5": 0.46666666865348816,
      "mrr": 0.3513872238872239,
      "mean_target_rank": 6.333333333333333,
      "median_target_rank": 6.0,
      "family_accuracy": 0.23333333333333334,
      "cluster_accuracy": 0.23333333333333334,
      "macro_family_recall": 0.32142857142857145,
      "prediction_entropy": 0.4384832309518145,
      "max_prediction_frac": 0.6,
      "dominant_prediction": "surprised",
      "collapsed": true
    }
  },
  {
    "readout": "assistant_prefill_token",
    "best": {
      "readout": "assistant_prefill_token",
      "layer": 31,
      "top1": 0.30000001192092896,
      "top3": 0.5666666626930237,
      "top5": 0.6666666865348816,
      "mrr": 0.4774342324342324,
      "mean_target_rank": 4.9,
      "median_target_rank": 2.5,
      "family_accuracy": 0.6,
      "cluster_accuracy": 0.6,
      "macro_family_recall": 0.5416666666666666,
      "prediction_entropy": 0.58617138721913

## Recommendation
{
  "content_affect": {
    "readout": "plain_text_mean",
    "layer": 14
  },
  "integrated_cue_affect": {
    "readout": "chat_user_final_token",
    "layer": 29,
    "robustness_layers": [
      20,
      21
    ]
  },
  "assistant_prefill_affect": {
    "readout": "assistant_prefill_token",
    "layer": 31
  },
  "central_comparable_layer": 21,
  "best_overall_layer": 29,
  "best_exact_emotion_layer": 29,
  "best_family_level_layer": 29
}

Caution: activation spaces are model-specific. These vectors should only be used with this reviewer model.
