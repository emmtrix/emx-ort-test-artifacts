<!-- AUTO-GENERATED FILE. DO NOT EDIT. -->
<!-- Regenerate with: python tools/scripts/generate_artifact_validation_overview.py -->

# ORT artifact validation errors

Aggregates non-OK artifact validation outcomes.

Expectation source: `tests/artifact_validation_expected.json`

Validated cases: 5360 / 5399 OK, 39 non-OK.

Ignored artifact generation cases: 5.

| Error message | Count | Sources |
| --- | --- | --- |
| Values differ | 39 | artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test, artifacts/onnxruntime/test/contrib_ops/matmul_4bits_test, artifacts/onnxruntime/test/contrib_ops/moe_test |

## Error frequency by source

| Error message | Source | Count |
| --- | --- | --- |
| Values differ | artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test | 33 |
| Values differ | artifacts/onnxruntime/test/contrib_ops/matmul_4bits_test | 4 |
| Values differ | artifacts/onnxruntime/test/contrib_ops/moe_test | 2 |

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
| artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test/WindowedCacheMultiTokenStepMatchesSingleTokenSteps_CPU_run0 | artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test | test_data_set_0 output_0 (output): FAIL - values differ |
| artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test/WindowedCacheMultiTokenStepMatchesSingleTokenSteps_CPU_run1 | artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test | test_data_set_0 output_0 (output): FAIL - values differ |
| artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test/WindowedCacheMultiTokenStepMatchesSingleTokenSteps_CPU_run2 | artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test | test_data_set_0 output_0 (output): FAIL - values differ |
| artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test/WindowedCacheMultiTokenStepMatchesSingleTokenSteps_CPU_run3 | artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test | test_data_set_0 output_0 (output): FAIL - values differ |
| artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test/WindowedCacheMultiTokenStepMatchesSingleTokenSteps_CPU_run4 | artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test | test_data_set_0 output_0 (output): FAIL - values differ |
| artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test/WindowedCacheMultiTokenStepMatchesSingleTokenSteps_CPU_run5 | artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test | test_data_set_0 output_0 (output): FAIL - values differ |
| artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test/WindowedCacheRejectedDraftTokensNeedNoCacheEdit_CPU_run0 | artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test | test_data_set_0 output_0 (output): FAIL - values differ |
| artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test/WindowedCacheRejectedDraftTokensNeedNoCacheEdit_CPU_run1 | artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test | test_data_set_0 output_0 (output): FAIL - values differ |
| artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test/WindowedCacheRejectedDraftTokensNeedNoCacheEdit_CPU_run2 | artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test | test_data_set_0 output_0 (output): FAIL - values differ |
| artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test/WindowedCacheRejectedDraftTokensNeedNoCacheEdit_CPU_run3 | artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test | test_data_set_0 output_0 (output): FAIL - values differ |
| artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test/WindowedCacheRejectedDraftTokensNeedNoCacheEdit_CPU_run4 | artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test | test_data_set_0 output_0 (output): FAIL - values differ |
| artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test/WindowedCacheResidentRangeMatchesSpec_CPU_run0 | artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test | test_data_set_0 output_0 (output): FAIL - values differ |
| artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test/WindowedCacheResidentRangeMatchesSpec_CPU_run1 | artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test | test_data_set_0 output_0 (output): FAIL - values differ |
| artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test/WindowedCacheResidentRangeMatchesSpec_CPU_run2 | artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test | test_data_set_0 output_0 (output): FAIL - values differ |
| artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test/WindowedCacheResidentRangeMatchesSpec_CPU_run3 | artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test | test_data_set_0 output_0 (output): FAIL - values differ |
| artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test/WindowedCacheResidentRangeMatchesSpec_CPU_run4 | artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test | test_data_set_0 output_0 (output): FAIL - values differ |
| artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test/WindowedCacheResidentRangeMatchesSpec_CPU_run5 | artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test | test_data_set_0 output_0 (output): FAIL - values differ |
| artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test/WindowedCacheResidentRangeMatchesSpec_CPU_run6 | artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test | test_data_set_0 output_0 (output): FAIL - values differ |
| artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test/WindowedCacheResidentRangeMatchesSpec_CPU_run7 | artifacts/onnxruntime/test/contrib_ops/group_query_attention_op_test | test_data_set_0 output_0 (output): FAIL - values differ |
| artifacts/onnxruntime/test/contrib_ops/matmul_4bits_test/Float32_4b_Accuracy4_ForceFp32DynamicMetadata_run0 | artifacts/onnxruntime/test/contrib_ops/matmul_4bits_test | test_data_set_0 output_0 (Y): FAIL - values differ |
| artifacts/onnxruntime/test/contrib_ops/matmul_4bits_test/Float32_4b_Accuracy4_ForceFp32DynamicMetadata_run1 | artifacts/onnxruntime/test/contrib_ops/matmul_4bits_test | test_data_set_0 output_0 (Y): FAIL - values differ |
| artifacts/onnxruntime/test/contrib_ops/matmul_4bits_test/Float32_4b_Accuracy4_ForceFp32_run1 | artifacts/onnxruntime/test/contrib_ops/matmul_4bits_test | test_data_set_0 output_0 (Y): FAIL - values differ |
| artifacts/onnxruntime/test/contrib_ops/matmul_4bits_test/Float32_4b_Accuracy4_ForceFp32_run3 | artifacts/onnxruntime/test/contrib_ops/matmul_4bits_test | test_data_set_0 output_0 (Y): FAIL - values differ |
| artifacts/onnxruntime/test/contrib_ops/moe_test/QMoETest_CPU_Int8_BlockWise_SwiGLU_DisabledByEnv_run0 | artifacts/onnxruntime/test/contrib_ops/moe_test | test_data_set_0 output_0 (output): FAIL - values differ |
| artifacts/onnxruntime/test/contrib_ops/moe_test/QMoETest_CPU_Int8_BlockWise_SwiGLU_ForcedFp32FallsBackToDequantize_run0 | artifacts/onnxruntime/test/contrib_ops/moe_test | test_data_set_0 output_0 (output): FAIL - values differ |

## Ignored Artifact Generation Cases

Lists configured artifact cases that generation skips, together with the tracked reason.

| Case | Source | Reason |
| --- | --- | --- |
| artifacts/onnxruntime/test/contrib_ops/layer_norm_op_test/LayerNorm_BFloat16Input_run0 | artifacts/onnxruntime/test/contrib_ops/layer_norm_op_test | Ignored until the runtime artifact pipeline can replay this legacy LayerNormalization bfloat16 case without surfacing a known CPU environment limitation as an artifact failure. |
| artifacts/onnxruntime/test/contrib_ops/layer_norm_op_test/LayerNorm_Scale_Bias_Float16Input_run0 | artifacts/onnxruntime/test/contrib_ops/layer_norm_op_test | Ignored until the runtime artifact pipeline preserves a compatible ONNX opset import for legacy mixed-precision LayerNormalization exports. |
| artifacts/onnxruntime/test/contrib_ops/layer_norm_op_test/LayerNorm_Scale_Bias_Float16ScaleBiasOutput_run0 | artifacts/onnxruntime/test/contrib_ops/layer_norm_op_test | Ignored until the runtime artifact pipeline preserves a compatible ONNX opset import for legacy mixed-precision LayerNormalization exports. |
| artifacts/onnxruntime/test/contrib_ops/layer_norm_op_test/LayerNorm_Scale_Float16Input_run0 | artifacts/onnxruntime/test/contrib_ops/layer_norm_op_test | Ignored until the runtime artifact pipeline preserves a compatible ONNX opset import for legacy mixed-precision LayerNormalization exports. |
| artifacts/onnxruntime/test/contrib_ops/layer_norm_op_test/LayerNorm_Scale_Float16ScaleOutput_run0 | artifacts/onnxruntime/test/contrib_ops/layer_norm_op_test | Ignored until the runtime artifact pipeline preserves a compatible ONNX opset import for legacy mixed-precision LayerNormalization exports. |
