import torch
import torch.nn as nn


class ProgressivePredictionAggregator(nn.Module):
    def __init__(self, expected_layers=None):
        super().__init__()
        self.expected_layers = expected_layers

    def forward(self, layer_predictions, state=None):
        if len(layer_predictions) == 0:
            raise ValueError('at least one layer prediction is required')
        if self.expected_layers is not None and len(layer_predictions) != self.expected_layers:
            raise ValueError('unexpected number of decoder layer predictions')

        final_predict = layer_predictions[0]
        for prediction in layer_predictions[1:]:
            final_predict = final_predict + prediction

        batch = final_predict.shape[0]
        seg_len = final_predict.shape[-1]
        variables_times_segments = final_predict.shape[1]
        if state is not None:
            segments = state['out_seg_num']
            variables = state['enc_in']
            if variables_times_segments != variables * segments:
                raise ValueError('decoder prediction shape does not match state')
            if seg_len != state['seg_len']:
                raise ValueError('decoder segment length does not match state')
        else:
            segments = variables_times_segments
            variables = 1

        final_predict = final_predict.reshape(
            batch, variables, segments * seg_len
        ).permute(0, 2, 1).contiguous()
        return final_predict
