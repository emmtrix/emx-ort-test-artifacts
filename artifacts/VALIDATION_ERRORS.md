<!-- AUTO-GENERATED FILE. DO NOT EDIT. -->
<!-- Regenerate with: python tools/scripts/generate_artifact_validation_overview.py -->

# ORT artifact validation errors

Aggregates non-OK artifact validation outcomes.

Expectation source: `tests/artifact_validation_expected.json`

Validated cases: 5076 / 5106 OK, 30 non-OK.

Ignored artifact generation cases: 5.

| Error message | Count | Sources |
| --- | --- | --- |
| Numpy_type 256 can't be converted to MLDataType. | 16 | artifacts/onnxruntime/test/contrib_ops/layer_norm_bf16_cpu_test |
| Values differ | 14 | artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test |

## Error frequency by source

| Error message | Source | Count |
| --- | --- | --- |
| Values differ | artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test | 14 |
| Numpy_type 256 can't be converted to MLDataType. | artifacts/onnxruntime/test/contrib_ops/layer_norm_bf16_cpu_test | 16 |

## Failing artifact cases

Lists every artifact case with a non-OK expected validation result.

| Case | Source | Error |
| --- | --- | --- |
| artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test/QuantizedKV_FP16_INT4_NaivePrompt_run0 | artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test | test_data_set_0 output_0 (output): FAIL - values differ |
| artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test/QuantizedKV_FP16_INT4_PerChannel_Prompt_run0 | artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test | test_data_set_0 output_0 (output): FAIL - values differ |
| artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test/QuantizedKV_FP16_INT4_Prompt_run0 | artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test | test_data_set_0 output_0 (output): FAIL - values differ |
| artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test/QuantizedKV_FP16_INT8_NaivePrompt_run0 | artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test | test_data_set_0 output_0 (output): FAIL - values differ |
| artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test/QuantizedKV_FP16_INT8_PerChannel_Prompt_run0 | artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test | test_data_set_0 output_0 (output): FAIL - values differ |
| artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test/QuantizedKV_FP16_INT8_Prompt_run0 | artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test | test_data_set_0 output_0 (output): FAIL - values differ |
| artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test/QuantizedKV_INT4_GQARatio4_Prompt_run0 | artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test | test_data_set_0 output_0 (output): FAIL - values differ |
| artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test/QuantizedKV_INT4_PerChannel_Prompt_run0 | artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test | test_data_set_0 output_0 (output): FAIL - values differ |
| artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test/QuantizedKV_INT4_PerTensor_Prompt_run0 | artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test | test_data_set_0 output_0 (output): FAIL - values differ |
| artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test/QuantizedKV_INT8_LargeHead_Prompt_run0 | artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test | test_data_set_0 output_0 (output): FAIL - values differ |
| artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test/QuantizedKV_INT8_MultiBatch_Prompt_run0 | artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test | test_data_set_0 output_0 (output): FAIL - values differ |
| artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test/QuantizedKV_INT8_PerChannel_Prompt_run0 | artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test | test_data_set_0 output_0 (output): FAIL - values differ |
| artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test/QuantizedKV_INT8_PerTensor_Prompt_run0 | artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test | test_data_set_0 output_0 (output): FAIL - values differ |
| artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test/QuantizedWindowedCacheRaggedBiasOffsetsDecode_CPU_run0 | artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test | test_data_set_0 output_0 (output): FAIL - values differ |
| artifacts/onnxruntime/test/contrib_ops/layer_norm_bf16_cpu_test/ContribLayerNorm_Opset1_LargerNormSize_run0 | artifacts/onnxruntime/test/contrib_ops/layer_norm_bf16_cpu_test | Numpy_type 256 can't be converted to MLDataType. |
| artifacts/onnxruntime/test/contrib_ops/layer_norm_bf16_cpu_test/ContribLayerNorm_Opset1_SmallNormSize_run0 | artifacts/onnxruntime/test/contrib_ops/layer_norm_bf16_cpu_test | Numpy_type 256 can't be converted to MLDataType. |
| artifacts/onnxruntime/test/contrib_ops/layer_norm_bf16_cpu_test/LayerNorm17_GenericBroadcast_run0 | artifacts/onnxruntime/test/contrib_ops/layer_norm_bf16_cpu_test | Numpy_type 256 can't be converted to MLDataType. |
| artifacts/onnxruntime/test/contrib_ops/layer_norm_bf16_cpu_test/LayerNorm17_LargerNormSize_run0 | artifacts/onnxruntime/test/contrib_ops/layer_norm_bf16_cpu_test | Numpy_type 256 can't be converted to MLDataType. |
| artifacts/onnxruntime/test/contrib_ops/layer_norm_bf16_cpu_test/LayerNorm17_MeanInvStdDev_FloatPrecision_run0 | artifacts/onnxruntime/test/contrib_ops/layer_norm_bf16_cpu_test | Numpy_type 256 can't be converted to MLDataType. |
| artifacts/onnxruntime/test/contrib_ops/layer_norm_bf16_cpu_test/LayerNorm17_MeanInvStdDev_LargerNorm_run0 | artifacts/onnxruntime/test/contrib_ops/layer_norm_bf16_cpu_test | Numpy_type 256 can't be converted to MLDataType. |
| artifacts/onnxruntime/test/contrib_ops/layer_norm_bf16_cpu_test/LayerNorm17_NoBias_run0 | artifacts/onnxruntime/test/contrib_ops/layer_norm_bf16_cpu_test | Numpy_type 256 can't be converted to MLDataType. |
| artifacts/onnxruntime/test/contrib_ops/layer_norm_bf16_cpu_test/LayerNorm17_NonMultipleOfVectorWidth_run0 | artifacts/onnxruntime/test/contrib_ops/layer_norm_bf16_cpu_test | Numpy_type 256 can't be converted to MLDataType. |
| artifacts/onnxruntime/test/contrib_ops/layer_norm_bf16_cpu_test/LayerNorm17_PrePack_ScaleBiasInitializers_run0 | artifacts/onnxruntime/test/contrib_ops/layer_norm_bf16_cpu_test | Numpy_type 256 can't be converted to MLDataType. |
| artifacts/onnxruntime/test/contrib_ops/layer_norm_bf16_cpu_test/LayerNorm17_PrePack_ScaleBiasInitializers_run1 | artifacts/onnxruntime/test/contrib_ops/layer_norm_bf16_cpu_test | Numpy_type 256 can't be converted to MLDataType. |
| artifacts/onnxruntime/test/contrib_ops/layer_norm_bf16_cpu_test/LayerNorm17_SmallNormSize_run0 | artifacts/onnxruntime/test/contrib_ops/layer_norm_bf16_cpu_test | Numpy_type 256 can't be converted to MLDataType. |
| artifacts/onnxruntime/test/contrib_ops/layer_norm_bf16_cpu_test/SimplifiedLayerNorm_LargerNormSize_run0 | artifacts/onnxruntime/test/contrib_ops/layer_norm_bf16_cpu_test | Numpy_type 256 can't be converted to MLDataType. |
| artifacts/onnxruntime/test/contrib_ops/layer_norm_bf16_cpu_test/SimplifiedLayerNorm_NonMultipleOfVectorWidth_run0 | artifacts/onnxruntime/test/contrib_ops/layer_norm_bf16_cpu_test | Numpy_type 256 can't be converted to MLDataType. |
| artifacts/onnxruntime/test/contrib_ops/layer_norm_bf16_cpu_test/SimplifiedLayerNorm_SmallNormSize_run0 | artifacts/onnxruntime/test/contrib_ops/layer_norm_bf16_cpu_test | Numpy_type 256 can't be converted to MLDataType. |
| artifacts/onnxruntime/test/contrib_ops/layer_norm_bf16_cpu_test/SkipLayerNorm_Statistics_run0 | artifacts/onnxruntime/test/contrib_ops/layer_norm_bf16_cpu_test | Numpy_type 256 can't be converted to MLDataType. |
| artifacts/onnxruntime/test/contrib_ops/layer_norm_bf16_cpu_test/SkipSimplifiedLayerNorm_Statistics_run0 | artifacts/onnxruntime/test/contrib_ops/layer_norm_bf16_cpu_test | Numpy_type 256 can't be converted to MLDataType. |

## Ignored Artifact Generation Cases

Lists configured artifact cases that generation skips, together with the tracked reason.

| Case | Source | Reason |
| --- | --- | --- |
| artifacts/onnxruntime/test/contrib_ops/layer_norm_op_test/LayerNorm_BFloat16Input_run0 | artifacts/onnxruntime/test/contrib_ops/layer_norm_op_test | Ignored until the runtime artifact pipeline can replay this legacy LayerNormalization bfloat16 case without surfacing a known CPU environment limitation as an artifact failure. |
| artifacts/onnxruntime/test/contrib_ops/layer_norm_op_test/LayerNorm_Scale_Bias_Float16Input_run0 | artifacts/onnxruntime/test/contrib_ops/layer_norm_op_test | Ignored until the runtime artifact pipeline preserves a compatible ONNX opset import for legacy mixed-precision LayerNormalization exports. |
| artifacts/onnxruntime/test/contrib_ops/layer_norm_op_test/LayerNorm_Scale_Bias_Float16ScaleBiasOutput_run0 | artifacts/onnxruntime/test/contrib_ops/layer_norm_op_test | Ignored until the runtime artifact pipeline preserves a compatible ONNX opset import for legacy mixed-precision LayerNormalization exports. |
| artifacts/onnxruntime/test/contrib_ops/layer_norm_op_test/LayerNorm_Scale_Float16Input_run0 | artifacts/onnxruntime/test/contrib_ops/layer_norm_op_test | Ignored until the runtime artifact pipeline preserves a compatible ONNX opset import for legacy mixed-precision LayerNormalization exports. |
| artifacts/onnxruntime/test/contrib_ops/layer_norm_op_test/LayerNorm_Scale_Float16ScaleOutput_run0 | artifacts/onnxruntime/test/contrib_ops/layer_norm_op_test | Ignored until the runtime artifact pipeline preserves a compatible ONNX opset import for legacy mixed-precision LayerNormalization exports. |
