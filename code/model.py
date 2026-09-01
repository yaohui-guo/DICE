"""Neural network used by training and basecalling."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import orthogonal_
from torch.nn.utils.rnn import pad_packed_sequence, pack_padded_sequence


def truncated_normal(size, dtype=torch.float32, device=None, num_resample=6):
    """Sample a tensor from a standard normal distribution truncated to (-2, 2)."""
    x = torch.empty(size + (num_resample,), dtype=dtype, device=device).normal_()
    i = ((x < 2) & (x > -2)).max(-1, keepdim=True)[1]
    return torch.clamp_(x.gather(-1, i).squeeze(-1), -2, 2)

class Swish(nn.Module):
    def __init__(self, inplace=True):
        super().__init__()
        self.inplace = inplace

    def forward(self, x):
        return x.mul_(x.sigmoid()) if self.inplace else x.mul(x.sigmoid())

class SqueezeExcitationModule(nn.Module):
    """
    Args:
        in_channels(int):  output channels of conv

    Inputs: inputs
        - **inputs** (batch, time, dim): Tensor containing sequence of inputs
        time : length of raw signal in the input RNA:4096,DNA:3600
        dim : number of window in raw signale RNA:40 DNA:10

    Returns: outputs, output_lengths
        - **outputs** (batch, time, dim): Tensor produced by the convolution
        - **output_lengths** (batch): list of sequence output lengths

    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        assert dim % 16 == 0, 'Dimension should be divisible by 16.'
        self.avg = torch.nn.AdaptiveAvgPool1d(1)
        self.dim = dim
        # dim 16 compare with dim //16 16 is faster
        self.sequential = nn.Sequential(
            nn.Linear(dim, dim // 16),
            nn.GELU(),
            nn.Linear(dim // 16, dim),
            nn.Sigmoid(),
        )

    def forward(self, x):
        """
        :param inputs: B x L x stft_dim  RNA:20 DNA:10
        :return:  B x L x stft_dim  RNA:20 DNA:10
        """
        residual = x
        x = self.avg(x)
        x = x.permute(0,2,1)
        x = self.sequential(x)
        return residual * x.permute(0,2,1)

class Conv1dModule(nn.Module):
    """

    Args:
        in_channels (int): Number of channels in the input image RNA:20,DNA:10
        out_channels (int): Number of channels produced by the convolution 728

    Inputs: inputs
        - **inputs** (batch, time, dim): Tensor containing sequence of inputs

    Returns: outputs, output_lengths

        - **outputs** (batch, dim, length): Tensor produced by the convolution  B X out_channels X L//4
        - **output_lengths** (batch): list of sequence output lengths
    """
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.sequential1 = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=3, stride=1),
            nn.BatchNorm1d(num_features=32,eps=1e-05, affine=True),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, stride=2),
            nn.BatchNorm1d(num_features=64, eps=1e-05, affine=True),
            nn.Mish(),
        )


        self.sequential2 = nn.Sequential(
            nn.Conv1d(64, 128, kernel_size=3, stride=1),
            nn.BatchNorm1d(num_features=128, eps=1e-05, affine=True),
            nn.ReLU(),
            nn.Conv1d(128, 256, kernel_size=3, stride=2),
            nn.BatchNorm1d(num_features=256, eps=1e-05, affine=True),
            nn.Mish(),
        )


        self.sequential3 = nn.Sequential(
            nn.Conv1d(256, 512, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Conv1d(512, out_channels, kernel_size=3, stride=1),
            nn.Mish(),
        )

    def forward(self, inputs):
        """
        :param inputs: B x L x stft_dim  RNA:20 DNA:10
        :return: B x (L // 8) x out_dim
        """
        inputs = inputs.unsqueeze(2)
        inputs = inputs.transpose(1,2)   # B X L X 1 => B X 1 X L

        cnn1 = self.sequential1(inputs)
        cnn2 = self.sequential2(cnn1)
        outputs = self.sequential3(cnn2)
        batch_size, subsampled_dim, subsampled_lengths = outputs.size()
        outputs = outputs.contiguous().view(batch_size, subsampled_dim, subsampled_lengths)
        outputs = outputs.permute(0, 2, 1)    # B X out_channels X L//4 => B X L//8 X out_channels
        outputs = outputs.contiguous().view(batch_size, subsampled_lengths, subsampled_dim)

        return outputs


class RNNWrapper(torch.nn.Module):
    def __init__(
            self, rnn_type, *args, reverse=False, orthogonal_weight_init=True, disable_state_bias=True, bidirectional=False, **kwargs
    ):
        super().__init__()
        if reverse and bidirectional:
            raise Exception("'reverse' and 'bidirectional' should not both be set to True")
        self.reverse = reverse
        self.rnn = rnn_type(*args, bidirectional=bidirectional, **kwargs)
        self.init_orthogonal(orthogonal_weight_init)
        self.init_biases()
        if disable_state_bias: self.disable_state_bias()

    
    @staticmethod
    def flip_batch(data, lengths):
        assert data.shape[0] == len(lengths), "Dimension Mismatch!"
        for i in range(data.shape[0]):
            data[i, :lengths[i]] = data[i, :lengths[i]].flip(dims=[0])
        return data

    def forward(self, x, input_lengths=None):
        """
        batch_first=True use input_dim = (batch, seq, feature)
        """
        if input_lengths is None:
            if self.reverse: x = x.flip(dims=[1])
            y, h = self.rnn(x)
            if self.reverse: y = y.flip(dims=[1])
            return y
        else:
            input_lengths = input_lengths.cpu() # pack_padded_sequence require
            max_seq_len = x.shape[1]
            if self.reverse:
                x = self.flip_batch(x, input_lengths)
            packed_rnn_inputs = pack_padded_sequence(x, input_lengths,
                                                     batch_first=True,
                                                     enforce_sorted=False)
            y, h = self.rnn(packed_rnn_inputs)
            y, _ = pad_packed_sequence(y, batch_first=True, total_length=max_seq_len)
            if self.reverse:
                y = self.flip_batch(y, input_lengths)
            return y

    def init_biases(self, types=('bias_ih',)):
        for name, param in self.rnn.named_parameters():
            if any(k in name for k in types):
                with torch.no_grad():
                    param.set_(0.5*truncated_normal(param.shape, dtype=param.dtype, device=param.device))

    def init_orthogonal(self, types=True):
        if not types: return
        if types: types = ('weight_ih', 'weight_hh')
        for name, x in self.rnn.named_parameters():
            if any(k in name for k in types):
                for i in range(0, x.size(0), self.rnn.hidden_size):
                    orthogonal_(x[i:i+self.rnn.hidden_size])

    def disable_state_bias(self):
        for name, x in self.rnn.named_parameters():
            if 'bias_hh' in name:
                x.requires_grad = False
                x.zero_()


class LSTMLayer(RNNWrapper):
    """
    batch_first=True use input_dim = (batch, seq, feature)
    """
    def __init__(self, size, insize, bias=True, reverse=False):
        super().__init__(torch.nn.LSTM, size, insize, bias=bias, batch_first=True, reverse=reverse)

class LSTMEncoder(torch.nn.Module):
    def __init__(self,
                 encoder_embed_dim,
                 layer_num,
    ):
        super().__init__()
        self.layers = torch.nn.ModuleList([
            *(LSTMLayer(size=encoder_embed_dim, insize=encoder_embed_dim, reverse=(layer_num - i) % 2) for i in range(layer_num))
        ])

    # input is B x T x C
    def forward(self, x, input_lengths=None):
        for layer in self.layers:
            x = layer(x, input_lengths)
        return x

      
class BasecallingModel(nn.Module):
    def __init__(self,
                 input_dim = 1,
                 encoder_dim = 512,
                 encoder_layer = 3,
                 dropout = 0.3,
                 final_layer_dim = 5,
                 m_head_dim = 2,
                 downsampling_raw_length = 512,
                 ):
        super().__init__()
        self.conv = Conv1dModule(in_channels=input_dim, out_channels=encoder_dim)

        self.input_projection = nn.Sequential(
            nn.Dropout(p=dropout),
        )

        self.lstm = LSTMEncoder(encoder_embed_dim=encoder_dim, layer_num=encoder_layer)

        # ACTG head.
        self.actg_projection = nn.Sequential(
            nn.Linear(encoder_dim, encoder_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
        )
        self.final_layer = nn.Linear(encoder_dim, final_layer_dim)

        # M-site head coupled to ACTG features and probabilities.
        self.m_head_dim = m_head_dim
        self.m_coupled_dim = encoder_dim + final_layer_dim
        self.m_conv = nn.Sequential(
            nn.Conv1d(self.m_coupled_dim, self.m_coupled_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(self.m_coupled_dim, self.m_coupled_dim, kernel_size=3, padding=2, dilation=2),
            nn.GELU(),
            nn.Dropout(p=dropout),
        )
        self.m_head = nn.Sequential(
            nn.Linear(self.m_coupled_dim, encoder_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(encoder_dim, m_head_dim),
        )

    @staticmethod
    def _set_requires_grad(module, requires_grad):
        for param in module.parameters():
            param.requires_grad = requires_grad

    def set_train_stage(self, stage):
        """
        Stage 1 trains the ACTG backbone and head only.
        Stage 2 freezes ACTG and trains the M branch only.
        Stage 3 freezes the backbone and trains the ACTG and M heads.
        """
        if stage == 1:
            self._set_requires_grad(self.conv, True)
            self._set_requires_grad(self.input_projection, True)
            self._set_requires_grad(self.lstm, True)
            self._set_requires_grad(self.actg_projection, True)
            self._set_requires_grad(self.final_layer, True)
            self._set_requires_grad(self.m_conv, False)
            self._set_requires_grad(self.m_head, False)
        elif stage == 2:
            self._set_requires_grad(self.conv, False)
            self._set_requires_grad(self.input_projection, False)
            self._set_requires_grad(self.lstm, False)
            self._set_requires_grad(self.actg_projection, False)
            self._set_requires_grad(self.final_layer, False)
            self._set_requires_grad(self.m_conv, True)
            self._set_requires_grad(self.m_head, True)
        elif stage == 3:
            self._set_requires_grad(self.conv, False)
            self._set_requires_grad(self.input_projection, False)
            self._set_requires_grad(self.lstm, False)
            self._set_requires_grad(self.actg_projection, True)
            self._set_requires_grad(self.final_layer, True)
            self._set_requires_grad(self.m_conv, True)
            self._set_requires_grad(self.m_head, True)
        else:
            raise ValueError(f"Unsupported stage: {stage}")

    def forward(self, x, detach_actg_for_m=False, run_m_head=True):
        """
        Set run_m_head to False to exclude the M branch from the computation graph.
        """
        x = self.conv(x)
        x = self.input_projection(x)
        x = self.lstm(x)  # B x T x C

        actg_features = self.actg_projection(x)  # B x T x C
        actg_logits = self.final_layer(actg_features.transpose(0, 1))  # [T, B, Ca]

        if not run_m_head:
            return actg_logits, None

        if detach_actg_for_m:
            m_features = actg_features.detach()
            actg_logits_for_m = actg_logits.detach()
        else:
            m_features = actg_features
            actg_logits_for_m = actg_logits

        actg_probs_for_m = F.softmax(actg_logits_for_m.transpose(0, 1), dim=-1)  # B x T x Ca
        m_input = torch.cat([m_features, actg_probs_for_m], dim=-1)
        # The local context convolution is isolated to the M branch.
        m_conv_feat = self.m_conv(m_input.transpose(1, 2)).transpose(1, 2)
        m_frame_features = m_input + m_conv_feat

        return actg_logits, m_frame_features

    def classify_m_from_pooled(self, pooled_features):
        """
        Args:
            pooled_features: A-site features with shape [N, m_coupled_dim].

        Returns:
            Site logits with shape [N, m_head_dim].
        """
        return self.m_head(pooled_features)

    @staticmethod
    def get_logits(net_output, blank_weight : float = 0, blank_mode : str = 'add'):
        logits = net_output
        if blank_weight != 0:
            if blank_mode == "add":
                logits[..., 0] += blank_weight
            elif blank_mode == "set":
                logits[..., 0] = blank_weight
            else:
                raise Exception(f"invalid blank mode {blank_mode}")
        return logits

    @staticmethod
    def get_normalized_probs(
            net_output,
            log_probs : bool = True,
            blank_weight : float = 0,
            blank_mode : str = 'add'
    ):
        """Get normalized probabilities (or log probs) from a net's output."""
        logits = BasecallingModel.get_logits(
            net_output,
            blank_weight=blank_weight,
            blank_mode=blank_mode,
        )

        if log_probs:
            return F.log_softmax(logits.float(), dim=-1, dtype=torch.float32)
        else:
            return F.softmax(logits.float(), dim=-1, dtype=torch.float32)
