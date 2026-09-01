"""Train or fine-tune the dual-head RNA basecalling model."""

import os
import argparse
import json
import random
import logging
import numpy as np
import re
import collections
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.nn.modules.loss import _Loss
from torch.cuda.amp import GradScaler, autocast

from ctc_alignment import (
    CTC_MOVE_MODE,
    VITERBI_MOVE_MODE,
    decode_actg_and_windows,
)
from data_loader import RNADataset
from lr_scheduler import LearningRateScheduler
from model import BasecallingModel

try:
    import parasail
except ImportError:
    parasail = None


np.set_printoptions(threshold=1e6)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)


def _require_parasail():
    if parasail is None:
        raise ImportError(
            "Training and evaluation alignment requires parasail "
            "(`pip install parasail`)."
        )


def unit_interval(value):
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError("value must be between 0 and 1")
    return value


def set_global_seed(seed):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(use_gpu):
    if use_gpu:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is required by default but is not available to this process. "
                "Run on a GPU node with a visible NVIDIA GPU, or pass --cpu "
                "to explicitly use the CPU."
            )
        return torch.device("cuda")
    return torch.device("cpu")


class Criterion(_Loss):
    def __init__(self, zero_infinity=False, blank_idx=0, reduction='mean', class_weights=None):
        super().__init__()
        self.zero_infinity = zero_infinity
        self.blank_idx = blank_idx
        self.reduction = reduction

        if class_weights is not None:
            self.class_weights = torch.tensor(class_weights, dtype=torch.float32)
        else:
            self.class_weights = None

    def forward(self, network_output, targets, target_lengths):
        log_probs = BasecallingModel.get_normalized_probs(
            network_output,
            log_probs=True,
        ).contiguous()

        if self.class_weights is not None:
            weights = self.class_weights.to(log_probs.device)
            log_probs = log_probs * weights

        input_lengths = log_probs.new_full((log_probs.size(1),), log_probs.size(0), dtype=torch.long)

        with torch.backends.cudnn.flags(enabled=False):
            loss = F.ctc_loss(
                log_probs,
                targets,
                input_lengths,
                target_lengths,
                blank=self.blank_idx,
                reduction=self.reduction,
                zero_infinity=self.zero_infinity
            )
        return loss, targets.size(0)


class StageLossController(nn.Module):
    def __init__(self, lambda_m=1.0, lambda_actg_stage3=1.0):
        super(StageLossController, self).__init__()
        self.lambda_m = lambda_m
        self.lambda_actg_stage3 = lambda_actg_stage3

    def forward(self, loss_actg, loss_m, stage=2):
        if stage == 1:
            return loss_actg, 1.0, 0.0
        if stage == 2:
            return self.lambda_m * loss_m, 0.0, self.lambda_m
        if stage == 3:
            return self.lambda_actg_stage3 * loss_actg + self.lambda_m * loss_m, self.lambda_actg_stage3, self.lambda_m
        raise ValueError(f"Unsupported stage: {stage}")


def alignment_identity(query_alignment, reference_alignment):
    """Return matches divided by all aligned columns, including indels."""
    if len(query_alignment) != len(reference_alignment):
        raise ValueError("Aligned query and reference must have the same length")

    matches = 0
    aligned_columns = 0
    for query_base, reference_base in zip(query_alignment, reference_alignment):
        if query_base == "-" and reference_base == "-":
            continue
        aligned_columns += 1
        if query_base == reference_base and query_base != "-":
            matches += 1

    return matches / aligned_columns if aligned_columns else 0.0


def decoded_reference_identity(seq, target_seq):
    """Globally align a canonical decode to its target and return identity."""
    if not seq or not target_seq:
        return 0.0

    _require_parasail()
    canonical_seq = seq.replace("M", "A")
    canonical_target = target_seq.replace("M", "A")
    try:
        alignment = parasail.nw_trace_striped_32(
            canonical_seq,
            canonical_target,
            8,
            4,
            parasail.dnafull,
        )
        if not hasattr(alignment, "traceback") or alignment.traceback is None:
            return 0.0
        return alignment_identity(
            alignment.traceback.query,
            alignment.traceback.ref,
        )
    except Exception as exc:
        logging.warning(f"Read-identity alignment error: {exc}")
        return 0.0


def passes_m_read_identity(identity, min_identity):
    """Use a strict cutoff so a read at the threshold is not retained."""
    return identity > min_identity


def collect_aligned_a_spans(seq, a_windows, target_seq):
    """
    Return predicted A sites aligned one-to-one with target A or M sites.

    Restricting supervision to aligned sites prevents ACTG errors from
    assigning incorrect labels to the M branch.
    """
    spans = []
    if not seq or not target_seq:
        return spans

    _require_parasail()
    try:
        alignment = parasail.sw_trace_striped_32(seq, target_seq, 8, 4, parasail.dnafull)
        if not hasattr(alignment, "traceback") or alignment.traceback is None:
            return spans
        q_aln = alignment.traceback.query
        r_aln = alignment.traceback.ref
    except Exception:
        return spans

    pred_idx = -1
    for qb, rb in zip(q_aln, r_aln):
        if qb != "-":
            pred_idx += 1

        if qb == "-" or rb == "-":
            continue
        if pred_idx < 0 or pred_idx >= len(seq):
            continue
        if seq[pred_idx] != "A":
            continue
        if rb not in ("A", "M"):
            continue
        if (
            a_windows is None
            or pred_idx >= len(a_windows)
            or a_windows[pred_idx] is None
        ):
            continue

        start_frame, end_frame = a_windows[pred_idx]
        start_frame = int(start_frame)
        end_frame = int(end_frame)
        if start_frame >= end_frame:
            continue

        label = 1.0 if rb == "M" else 0.0
        spans.append((start_frame, end_frame, label))
    return spans


def build_m_site_batch(
    actg_logits,
    m_frame_features,
    targets,
    target_lengths,
    alphabet,
    beam_size=10,
    max_beam_size=30,
    move_mode=CTC_MOVE_MODE,
    a_window_left_extend=2,
    min_read_identity=0.80,
):
    device = m_frame_features.device
    actg_alphabet = alphabet[:5]  # "NACGT"
    actg_probs = BasecallingModel.get_normalized_probs(
        actg_logits,
        log_probs=False,
    ).detach()
    actg_probs = actg_probs.transpose(0, 1).cpu().numpy()  # B x T x C

    pooled_features = []
    labels = []
    span_count = 0
    decoded_read_count = 0
    retained_read_count = 0
    identity_sum = 0.0

    for i, prob_actg in enumerate(actg_probs):
        seq, a_windows = decode_actg_and_windows(
            prob_actg,
            alphabet=actg_alphabet,
            beam_size=beam_size,
            max_beam_size=max_beam_size,
            move_mode=move_mode,
            a_window_left_extend=a_window_left_extend,
        )
        if not seq:
            continue
        decoded_read_count += 1

        sample_targets = targets[i].detach().cpu().numpy()
        sample_target_len = int(target_lengths[i].item())
        target_seq = convert_seq_to_str(sample_targets, sample_target_len, alphabet)
        read_identity = decoded_reference_identity(seq, target_seq)
        identity_sum += read_identity
        if not passes_m_read_identity(read_identity, min_read_identity):
            continue
        retained_read_count += 1

        spans = collect_aligned_a_spans(seq, a_windows, target_seq)
        if not spans:
            continue

        for start_frame, end_frame, label in spans:
            pooled = m_frame_features[i, start_frame:end_frame].amax(dim=0)
            pooled_features.append(pooled)
            labels.append(label)
            span_count += 1

    read_stats = {
        "decoded": decoded_read_count,
        "retained": retained_read_count,
        "filtered": decoded_read_count - retained_read_count,
        "retention_rate": (
            retained_read_count / decoded_read_count
            if decoded_read_count
            else 0.0
        ),
        "mean_identity": (
            identity_sum / decoded_read_count
            if decoded_read_count
            else 0.0
        ),
    }

    if not pooled_features:
        return None, None, span_count, read_stats

    pooled_features = torch.stack(pooled_features, dim=0)
    labels = torch.tensor(labels, device=device, dtype=pooled_features.dtype)
    return pooled_features, labels, span_count, read_stats


def compute_m_site_loss(model, pooled_features, labels, pos_weight=5.0, loss_type="bce", focal_gamma=2.0):
    site_logits_2d = model.classify_m_from_pooled(pooled_features)  # [N, 2]
    logits = site_logits_2d[:, 1] - site_logits_2d[:, 0]  # [N]

    pos_weight_tensor = logits.new_tensor(float(pos_weight))
    bce = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=pos_weight_tensor, reduction="none")
    if loss_type == "focal":
        probs = torch.sigmoid(logits)
        pt = torch.where(labels > 0.5, probs, 1.0 - probs)
        loss = (((1.0 - pt) ** focal_gamma) * bce).mean()
    else:
        loss = bce.mean()
    return loss, logits


def _is_m_branch_key(key):
    return key.startswith("m_head") or key.startswith("m_conv")


def _m_branch_needs_reinit(state_dict, current_model_state):
    for k, v in current_model_state.items():
        if not _is_m_branch_key(k):
            continue
        if k not in state_dict:
            return True
        if state_dict[k].shape != v.shape:
            return True
    return False


def reset_m_branch(model):
    if hasattr(model, "m_conv"):
        for m in model.m_conv.modules():
            if isinstance(m, (nn.Conv1d, nn.Linear, nn.BatchNorm1d)):
                m.reset_parameters()
    for m in model.m_head.modules():
        if isinstance(m, (nn.Conv1d, nn.Linear, nn.BatchNorm1d)):
            m.reset_parameters()


def save_checkpoint(state, save_dir, epoch, is_best=False):
    os.makedirs(save_dir, exist_ok=True)
    base_path = os.path.join(save_dir, f'epoch_{epoch}.pth.tar')
    torch.save(state, base_path)
    if is_best:
        best_path = os.path.join(save_dir, 'best_model.pth.tar')
        torch.save(state, best_path)
    logging.info(f"Checkpoint saved: {base_path}")


def train_one_epoch(epoch, train_loader, model, criterion, stage_loss_controller, optimizer, scaler, lr_scheduler, logger, args, device):
    model.train()
    if args.stage == 1:
        model.m_conv.eval()
        model.m_head.eval()
    elif args.stage == 2:
        model.conv.eval()
        model.input_projection.eval()
        model.lstm.eval()
        model.actg_projection.eval()
        model.final_layer.eval()

    total_loss = 0.0
    m_identity_filter_status = f"identity > {args.min_m_read_identity:.2f}"

    M_index = args.alphabet.index('M')
    A_index = args.alphabet.index('A')

    for step, (signal, targets, target_lengths) in enumerate(train_loader):
        signal = signal.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        target_lengths = target_lengths.to(device, non_blocking=True)
        global_step = epoch * len(train_loader) + step

        base_targets = targets.clone()
        base_targets[base_targets == M_index] = A_index

        with autocast():
            actg_logits, m_frame_features = model(
                signal,
                detach_actg_for_m=(args.stage == 2),
                run_m_head=(args.stage != 1),
            )

            if args.stage == 1:
                loss_actg, _ = criterion(actg_logits, base_targets, target_lengths)
                loss_m = torch.zeros((), dtype=loss_actg.dtype, device=loss_actg.device)
                m_site_count = 0
                m_read_stats = {
                    "decoded": 0,
                    "retained": 0,
                    "filtered": 0,
                    "retention_rate": 0.0,
                    "mean_identity": 0.0,
                }
            elif args.stage in (2, 3):
                pooled_features, site_labels, m_site_count, m_read_stats = build_m_site_batch(
                    actg_logits=actg_logits,
                    m_frame_features=m_frame_features,
                    targets=targets,
                    target_lengths=target_lengths,
                    alphabet=args.alphabet,
                    beam_size=args.beam_size,
                    max_beam_size=args.max_beam_size,
                    move_mode=args.move_mode,
                    a_window_left_extend=args.a_window_left_extend,
                    min_read_identity=args.min_m_read_identity,
                )
                if pooled_features is None:
                    loss_m = m_frame_features.sum() * 0.0
                else:
                    loss_m, _ = compute_m_site_loss(
                        model=model,
                        pooled_features=pooled_features,
                        labels=site_labels,
                        pos_weight=args.m_pos_weight,
                        loss_type=args.anchor_loss,
                        focal_gamma=args.anchor_focal_gamma,
                    )
                if args.stage == 2:
                    loss_actg = actg_logits.new_zeros(())
                else:
                    loss_actg, _ = criterion(actg_logits, base_targets, target_lengths)
            else:
                raise ValueError(f"Unsupported stage: {args.stage}")

            loss_sum, w_actg, w_m = stage_loss_controller(loss_actg, loss_m, stage=args.stage)

            if not torch.isfinite(loss_sum):
                logging.error(f"[NaN] Step {step} ignored.")
                continue

        optimizer.zero_grad()
        scaler.scale(loss_sum).backward()

        if args.grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

        scaler.step(optimizer)
        scaler.update()

        total_loss += loss_sum.item()

        if (global_step + 1) % args.print_freq == 0:
            avg_loss = total_loss / (step + 1)
            current_lr = lr_scheduler.get_current_lr()
            logger.add_scalar('train/m_loss', loss_m.item(), global_step + 1)
            logger.add_scalar('train/m_site_count', m_site_count, global_step + 1)
            logger.add_scalar('train/m_read_decoded_count', m_read_stats['decoded'], global_step + 1)
            logger.add_scalar('train/m_read_retained_count', m_read_stats['retained'], global_step + 1)
            logger.add_scalar('train/m_read_filtered_count', m_read_stats['filtered'], global_step + 1)
            logger.add_scalar('train/m_read_retention_rate', m_read_stats['retention_rate'], global_step + 1)
            logger.add_scalar('train/m_read_mean_identity', m_read_stats['mean_identity'], global_step + 1)
            logger.add_scalar('train/actg_loss', loss_actg.item(), global_step + 1)
            logger.add_scalar('train/loss', loss_sum.item(), global_step + 1)
            logger.add_scalar('train/avg_loss', avg_loss, global_step + 1)
            logger.add_scalar('train/learning_rate', current_lr, global_step + 1)
            logger.add_scalar('train/weight_actg', w_actg, global_step + 1)
            logger.add_scalar('train/weight_m', w_m, global_step + 1)
            logging.info(
                f"Epoch {epoch}, Step {step}/{len(train_loader)}, "
                f"Loss: {loss_sum.item():.4f}, Avg Loss: {avg_loss:.4f}, m_loss: {loss_m.item():.4f}, "
                f"m_sites: {m_site_count}, "
                f"m_reads: {m_read_stats['retained']}/{m_read_stats['decoded']} "
                f"({m_identity_filter_status}), "
                f"actg_loss: {loss_actg.item():.4f}, "
                f"LR: {current_lr:.2e}, weight_actg: {w_actg:.4f}, weight_m: {w_m:.4f}"
            )


split_cigar = re.compile(r"(?P<len>\d+)(?P<op>\D+)")


def parasail_to_sam(result, seq):
    try:
        if not result or not hasattr(result, 'cigar') or result.cigar is None:
            return 0, ""

        if not hasattr(result.cigar, 'decode') or not hasattr(result.cigar, 'beg_ref') or not hasattr(result.cigar, 'beg_query'):
            return 0, ""

        if not hasattr(result, 'end_query'):
            return 0, ""

        cigstr = result.cigar.decode.decode()
        first = re.search(split_cigar, cigstr)
        if not first:
            return 0, ""
        first_count, first_op = first.groups()
        prefix = first.group()
        rstart = result.cigar.beg_ref
        cliplen = result.cigar.beg_query

        clip = '' if cliplen == 0 else f'{cliplen}S'
        if first_op == 'I':
            pre = f'{int(first_count) + cliplen}S'
        elif first_op == 'D':
            pre = clip
            rstart = int(first_count)
        else:
            pre = f'{clip}{prefix}'

        mid = cigstr[len(prefix):]
        end_clip = len(seq) - result.end_query - 1
        suf = f'{end_clip}S' if end_clip > 0 else ''
        return rstart, ''.join((pre, mid, suf))
    except Exception as e:
        logging.warning(f"CIGAR parsing error: {e}")
        return 0, ""


def align_accuracy(ref, seq, balanced=False, min_coverage=0.0):
    if not ref or not seq or len(ref) == 0 or len(seq) == 0:
        return 0.0

    _require_parasail()
    try:
        alignment = parasail.sw_trace_striped_32(seq, ref, 8, 4, parasail.dnafull)
        counts = collections.defaultdict(int)

        if not hasattr(alignment, 'traceback') or alignment.traceback is None:
            return 0.0

        q_coverage = len(alignment.traceback.query) / len(seq) if len(seq) > 0 else 0
        r_coverage = len(alignment.traceback.ref) / len(ref) if len(ref) > 0 else 0

        if r_coverage < min_coverage:
            return 0.0

        _, cigar = parasail_to_sam(alignment, seq)
        for count, op in re.findall(split_cigar, cigar):
            counts[op] += int(count)

        total = counts['='] + counts['I'] + counts['X'] + counts['D']
        if total == 0:
            return 0.0
        return (counts['='] / total) * 100 if not balanced else \
               ((counts['='] - counts['I']) / (counts['='] + counts['X'] + counts['D'])) * 100
    except Exception as e:
        logging.warning(f"Alignment error: {e}, ref length: {len(ref)}, seq length: {len(seq)}")
        return 0.0


def align_M_stats(ref, seq, min_coverage=0.0, M_char='M'):
    """
    Return TP, FP, and FN for M bases using sequence alignment.
    """
    if not ref or not seq:
        return 0, 0, 0

    _require_parasail()
    try:
        alignment = parasail.sw_trace_striped_32(seq, ref, 8, 4, parasail.dnafull)

        if not hasattr(alignment, 'traceback') or alignment.traceback is None:
            return 0, 0, 0

        q_aln = alignment.traceback.query
        r_aln = alignment.traceback.ref

        if len(r_aln) == 0:
            return 0, 0, 0

        r_coverage = len(r_aln.replace('-', '')) / len(ref)
        if r_coverage < min_coverage:
            return 0, 0, 0

        TP = FP = FN = 0

        for rb, qb in zip(r_aln, q_aln):
            if rb == '-':        # insertion in query
                if qb == M_char:
                    FP += 1
            elif qb == '-':      # deletion in query
                if rb == M_char:
                    FN += 1
            else:                # match or mismatch
                if rb == M_char and qb == M_char:
                    TP += 1
                elif rb == M_char and qb != M_char:
                    FN += 1
                elif rb != M_char and qb == M_char:
                    FP += 1

        return TP, FP, FN

    except Exception as e:
        logging.warning(f"M-stat alignment error: {e}")
        return 0, 0, 0


def convert_seq_to_str(s, s_len, alphabet):
    return ''.join([alphabet[c] for c in s[:s_len]])


def accuracy(
    actg_probs,
    m_frame_features,
    model,
    target,
    target_len,
    alphabet,
    beam_size=10,
    max_beam_size=30,
    m_threshold=0.5,
    use_m_tagger=True,
    normalize_target_m=False,
    eval_M=False,
    move_mode=CTC_MOVE_MODE,
    a_window_left_extend=2,
):
    batch_size = len(actg_probs)
    acc_list = []
    M_TP = M_FP = M_FN = 0
    actg_alphabet = alphabet[:5]  # "NACGT"

    for i in range(batch_size):
        prob_actg = actg_probs[i]
        seq, a_windows = decode_actg_and_windows(
            prob_actg,
            alphabet=actg_alphabet,
            beam_size=beam_size,
            max_beam_size=max_beam_size,
            move_mode=move_mode,
            a_window_left_extend=a_window_left_extend,
        )

        target_seq = convert_seq_to_str(target[i], target_len[i], alphabet)
        if normalize_target_m:
            target_seq = target_seq.replace('M', 'A')

        predicted_seq = ""
        if seq and len(seq) > 0:
            final_seq_chars = list(seq)

            if use_m_tagger and m_frame_features is not None:
                pooled_features = []
                pooled_positions = []
                for j in range(len(seq)):
                    if seq[j] != 'A':
                        continue
                    if (
                        a_windows is None
                        or j >= len(a_windows)
                        or a_windows[j] is None
                    ):
                        continue
                    start_frame, end_frame = a_windows[j]
                    start_frame = max(0, int(start_frame))
                    end_frame = min(
                        int(end_frame),
                        int(m_frame_features.size(1)),
                    )
                    if start_frame >= end_frame:
                        continue
                    pooled = m_frame_features[i, start_frame:end_frame].amax(dim=0)
                    pooled_features.append(pooled)
                    pooled_positions.append(j)

                if pooled_features:
                    pooled_batch = torch.stack(pooled_features, dim=0)
                    site_logits_2d = model.classify_m_from_pooled(pooled_batch)
                    m_logits = site_logits_2d[:, 1] - site_logits_2d[:, 0]
                    m_probs = torch.sigmoid(m_logits)
                    for pos, prob in zip(pooled_positions, m_probs):
                        if prob.item() > m_threshold:
                            final_seq_chars[pos] = 'M'

            predicted_seq = "".join(final_seq_chars)

        if not predicted_seq or not target_seq:
            if target_seq:
                acc_list.append(0.0)
            logging.warning(f"Empty prediction at index {i}")
        else:
            acc = align_accuracy(target_seq, predicted_seq, min_coverage=0.5)
            acc_list.append(acc)

            if eval_M:
                TP, FP, FN = align_M_stats(target_seq, predicted_seq, min_coverage=0.5, M_char='M')
                M_TP += TP
                M_FP += FP
                M_FN += FN

    if eval_M:
        return acc_list, M_TP, M_FP, M_FN
    else:
        return acc_list, None, None, None


def evaluate_single_file(file_path, model, criterion, args, device, epoch, logger, eval_M=False):
    dataset = RNADataset(
        file_path,
        read_limit=args.eval_limit,
        is_validate=True,
        use_fp32=True
    )
    loader = DataLoader(
        dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )

    model.eval()
    all_acc = []
    total_loss = 0.0
    M_TP = M_FP = M_FN = 0
    use_m_tagger = args.stage != 1
    eval_M = eval_M and use_m_tagger
    with torch.no_grad():
        for step, (signal, targets, target_lengths) in enumerate(loader):
            signal = signal.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            target_lengths = target_lengths.to(device, non_blocking=True)

            if use_m_tagger:
                actg_out, m_frame_features = model(signal, detach_actg_for_m=True, run_m_head=True)
            else:
                actg_out, m_frame_features = model(signal, detach_actg_for_m=False, run_m_head=False)

            actg_probs = BasecallingModel.get_normalized_probs(
                actg_out,
                log_probs=False,
            ).contiguous()
            actg_probs = actg_probs.transpose(0, 1).cpu().numpy()

            batch_acc, TP, FP, FN = accuracy(
                actg_probs,
                m_frame_features,
                model,
                targets.cpu().numpy(),
                target_lengths.cpu().numpy(),
                args.alphabet,
                beam_size=args.beam_size,
                max_beam_size=args.max_beam_size,
                m_threshold=args.m_threshold,
                use_m_tagger=use_m_tagger,
                normalize_target_m=False,
                eval_M=eval_M,
                move_mode=args.move_mode,
                a_window_left_extend=args.a_window_left_extend,
            )
            all_acc.extend(batch_acc)
            if eval_M:
                M_TP += TP
                M_FP += FP
                M_FN += FN

    file_name = os.path.basename(file_path)
    mean_acc = np.mean(all_acc) if all_acc else 0.0
    median_acc = np.median(all_acc) if all_acc else 0.0
    avg_loss = total_loss / len(loader) if loader else 0.0
    if eval_M:
        M_recall = M_TP / (M_TP + M_FN) if (M_TP + M_FN) > 0 else 0.0
        M_precision = M_TP / (M_TP + M_FP) if (M_TP + M_FP) > 0 else 0.0
        logger.add_scalar(f'eval/{file_name}/M_recall', M_recall, epoch)
        logger.add_scalar(f'eval/{file_name}/M_precision', M_precision, epoch)

    logger.add_scalar(f'eval/{file_name}/mean_acc', mean_acc, epoch)
    logger.add_scalar(f'eval/{file_name}/median_acc', median_acc, epoch)
    logger.add_scalar(f'eval/{file_name}/avg_loss', avg_loss, epoch)

    log_msg = f"Eval Epoch {epoch} - {file_name}: Mean Acc: {mean_acc:.3f}%, Median Acc: {median_acc:.3f}%  "
    if eval_M:
        log_msg += f", M Recall: {M_recall:.3f}, M Precision: {M_precision:.3f}, M TP: {M_TP}, M FP: {M_FP}, M FN: {M_FN}"
    logging.info(log_msg)

    result = {
        'file': file_name,
        'mean_acc': mean_acc,
        'median_acc': median_acc,
        'avg_loss': avg_loss,
        'sample_count': len(dataset),
    }
    if eval_M:
        result.update({'M_TP': M_TP, 'M_FP': M_FP, 'M_FN': M_FN, 'M_recall': M_recall, 'M_precision': M_precision})
    return result


def evaluate_all_files(eval_dir, model, criterion, args, device, epoch, logger, eval_M=False):
    if os.path.isfile(eval_dir):
        hdf5_files = [eval_dir] if eval_dir.endswith('.hdf5') else []
    elif os.path.isdir(eval_dir):
        hdf5_files = [
            os.path.join(eval_dir, f)
            for f in os.listdir(eval_dir)
            if f.endswith('.hdf5') and os.path.isfile(os.path.join(eval_dir, f))
        ]
    else:
        hdf5_files = []

    if not hdf5_files:
        logging.warning(f"No validation HDF5 files found at {eval_dir}")
        return None

    all_results = []
    total_TP = total_FP = total_FN = 0
    for file_path in hdf5_files:
        result = evaluate_single_file(file_path, model, criterion, args, device, epoch, logger, eval_M=eval_M)
        all_results.append(result)
        if eval_M:
            total_TP += result['M_TP']
            total_FP += result['M_FP']
            total_FN += result['M_FN']

    total_samples = sum(res['sample_count'] for res in all_results)
    weighted_mean_acc = sum(res['mean_acc'] * res['sample_count'] for res in all_results) / total_samples
    weighted_avg_loss = sum(res['avg_loss'] * res['sample_count'] for res in all_results) / total_samples
    overall_M_recall = overall_M_precision = None
    if eval_M:
        overall_M_recall = total_TP / (total_TP + total_FN) if (total_TP + total_FN) > 0 else 0.0
        overall_M_precision = total_TP / (total_TP + total_FP) if (total_TP + total_FP) > 0 else 0.0
        logger.add_scalar('eval/overall_M_recall', overall_M_recall, epoch)
        logger.add_scalar('eval/overall_M_precision', overall_M_precision, epoch)

    logger.add_scalar('eval/overall_mean_acc', weighted_mean_acc, epoch)
    logger.add_scalar('eval/overall_avg_loss', weighted_avg_loss, epoch)
    log_msg = f"Eval Epoch {epoch} - Overall: Weighted Mean Acc: {weighted_mean_acc:.3f}%"

    if eval_M:
        log_msg += f", Overall M Recall: {overall_M_recall:.3f}, Overall M Precision: {overall_M_precision:.3f}"
    logging.info(log_msg)

    overall_result = {
        'overall': {'mean_acc': weighted_mean_acc, 'avg_loss': weighted_avg_loss}
    }
    if eval_M:
        overall_result['overall'].update({'M_recall': overall_M_recall, 'M_precision': overall_M_precision})
    overall_result['files'] = all_results
    return overall_result


def create_train_loader(args):
    train_dataset = RNADataset(
        args.train_path,
        read_limit=args.limit,
        is_validate=False,
        use_fp32=True
    )
    return DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=True if args.num_workers > 0 else False,
        drop_last=True
    )


def main(args):
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError as exc:
        raise ImportError(
            "Training requires tensorboard (`pip install tensorboard`)."
        ) from exc

    device = resolve_device(args.use_gpu)
    logging.info(f"Using device: {device}")

    if args.seed is not None:
        set_global_seed(args.seed)
        logging.info(f"Global seed set to: {args.seed}")

    train_loader = create_train_loader(args)
    logging.info(f"Training samples: {len(train_loader.dataset)}")

    base_alphabet_size = len(args.alphabet) - 1
    model = BasecallingModel(
        final_layer_dim=base_alphabet_size,
        m_head_dim=2,
    ).to(device)
    model.set_train_stage(args.stage)
    m_identity_filter_status = (
        "Retain reads with decoded/reference identity "
        f"> {args.min_m_read_identity:.2f}."
    )

    if args.stage == 1:
        logging.info("Stage 1: train ACTG only; M branch is frozen.")
    elif args.stage == 2:
        logging.info(
            "Stage 2: freeze ACTG branch; train coupled M head only; "
            f"{m_identity_filter_status}"
        )
    elif args.stage == 3:
        logging.info(
            f"Stage 3: fine-tune ACTG and M heads together "
            f"(lambda_actg_stage3={args.lambda_actg_stage3}, lambda_m={args.lambda_m}); "
            f"{m_identity_filter_status}"
        )
    stage_loss_controller = StageLossController(
        lambda_m=args.lambda_m,
        lambda_actg_stage3=args.lambda_actg_stage3,
    )

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    lr_scheduler = LearningRateScheduler(
        optimizer,
        scheduler_type=args.lr_scheduler,
        gamma=args.lr_gamma,
        step_size=args.lr_step_size,
        T_max=args.epochs
    )

    scaler = GradScaler(enabled=args.use_amp and device.type == 'cuda')

    log_dir = os.path.join(args.output_path, 'logs')
    os.makedirs(log_dir, exist_ok=True)
    logger = SummaryWriter(log_dir)
    checkpoint_dir = os.path.join(args.output_path, 'weights')
    os.makedirs(checkpoint_dir, exist_ok=True)

    criterion = Criterion(zero_infinity=True, blank_idx=0, reduction='mean').to(device)

    best_overall_acc = 0.0
    if args.restore is not None and os.path.isfile(args.restore):
        checkpoint = torch.load(args.restore, map_location=device, weights_only=False)
        state_dict = checkpoint['state_dict']
        current_model_state = model.state_dict()

        is_switching_stage = (args.stage in (2, 3) and checkpoint.get('stage') == 1)
        need_reinit_m = is_switching_stage or _m_branch_needs_reinit(state_dict, current_model_state)

        if need_reinit_m:
            logging.info(
                "Retrain: stage1→2/3 or M-branch (m_head/m_conv) missing/shape mismatch — "
                "load backbone+ACTG only, reset M branch, start_epoch=0, skip optimizer state."
            )
            filtered = {k: v for k, v in state_dict.items() if not _is_m_branch_key(k)}
            model.load_state_dict(filtered, strict=False)
            reset_m_branch(model)
            args.start_epoch = 0
        elif args.stage == 3:
            model.load_state_dict(state_dict, strict=False)
            logging.info(f"Stage {args.stage} restore: load model weights only; skip optimizer/scheduler state.")
        else:
            model.load_state_dict(state_dict, strict=False)
            args.start_epoch = checkpoint.get('epoch', 0)
            if 'optimizer' in checkpoint:
                try:
                    optimizer.load_state_dict(checkpoint['optimizer'])
                except ValueError as e:
                    logging.warning(
                        f"Skip optimizer state restore due to param-group mismatch (likely different stage): {e}"
                    )
            if 'scheduler' in checkpoint:
                lr_scheduler.scheduler.load_state_dict(checkpoint['scheduler'])

        best_overall_acc = checkpoint.get('best_overall_acc', 0.0)
        logging.info(f"Restored checkpoint from {args.restore}")

    logging.info("Starting training...")
    for epoch in range(args.start_epoch, args.epochs):
        train_one_epoch(
            epoch,
            train_loader,
            model,
            criterion,
            stage_loss_controller,
            optimizer,
            scaler,
            lr_scheduler,
            logger,
            args,
            device
        )

        lr_scheduler.step()

        if (epoch + 1) % args.eval_freq == 0:
            eval_M_enabled = args.eval_M and args.stage != 1
            eval_results = evaluate_all_files(
                args.eval_dir,
                model,
                criterion,
                args,
                device,
                epoch,
                logger,
                eval_M=eval_M_enabled
            )

            is_best = False
            if eval_results and eval_results['overall']['mean_acc'] > best_overall_acc:
                best_overall_acc = eval_results['overall']['mean_acc']
                is_best = True
                logging.info(f"New best overall accuracy: {best_overall_acc:.3f}%")

            save_checkpoint(
                {
                    'epoch': epoch + 1,
                    'stage': args.stage,
                    'state_dict': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'scheduler': lr_scheduler.scheduler.state_dict(),
                    'best_overall_acc': best_overall_acc
                },
                checkpoint_dir,
                epoch + 1,
                is_best=is_best
            )

    lr_scheduler.plot_lr_curve(save_path=os.path.join(args.output_path, 'lr_curve.png'))
    logging.info(f"Training completed. Best overall accuracy: {best_overall_acc:.3f}%")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Basecaller Training with Multi-File Validation')
    parser.add_argument('--train_path', required=True, help='Path to training HDF5 file')
    parser.add_argument('--eval_dir', required=True, help='Validation HDF5 file or directory')
    parser.add_argument('--output_path', required=True, help='Path to save logs and checkpoints')

    parser.add_argument('--epochs', default=10, type=int, help='Total training epochs')
    parser.add_argument('--start_epoch', default=0, type=int, help='Start epoch for resuming')
    parser.add_argument('--batch_size', default=32, type=int, help='Training batch size')
    parser.add_argument('--eval_batch_size', default=32, type=int, help='Evaluation batch size')
    parser.add_argument('--eval_limit', type=int, default=None, help='Max samples per validation file')
    parser.add_argument('--lr', default=1e-5, type=float, help='Initial learning rate')
    parser.add_argument('--weight_decay', default=1e-4, type=float, help='Weight decay')
    parser.add_argument('--grad_clip', default=5.0, type=float, help='Gradient clipping value')

    parser.add_argument('--lr_scheduler', type=str, default='exponential',
                       choices=['cosine', 'exponential', 'step', 'plateau'],
                       help='LR scheduler type (default: exponential)')
    parser.add_argument('--lr_gamma', type=float, default=0.8,
                       help='Decay factor for exponential/step scheduler (default: 0.8)')
    parser.add_argument('--lr_step_size', type=int, default=100,
                       help='Step size for step scheduler (default: 100)')

    parser.add_argument('--num_workers', default=4, type=int, help='Data loading workers')
    parser.add_argument('--limit', type=int, default=None, help='Limit training samples')
    parser.add_argument('--alphabet', default='NACGTM', help='Base alphabet')
    parser.add_argument('--eval_freq', default=1, type=int, help='Evaluate every N epochs')
    parser.add_argument('--print_freq', default=100, type=int, help='Log every N steps')
    parser.add_argument('--restore', type=str, default=None, help='Checkpoint to restore')
    parser.add_argument('--seed', default=40, type=int, help='Random seed')
    device_group = parser.add_mutually_exclusive_group()
    device_group.add_argument(
        '--use_gpu',
        '--gpu',
        dest='use_gpu',
        action='store_true',
        help='Require and use a CUDA GPU (default)',
    )
    device_group.add_argument(
        '--cpu',
        dest='use_gpu',
        action='store_false',
        help='Explicitly run training on the CPU',
    )
    parser.set_defaults(use_gpu=True)
    parser.add_argument('--use_amp', action='store_true', default=True, help='Enable mixed precision')
    parser.add_argument('--beam_size', default=10, type=int, help='Default beam size for CTC decoding')
    parser.add_argument('--max_beam_size', default=30, type=int, help='Maximum beam size to try when encountering empty sequences')
    move_group = parser.add_mutually_exclusive_group()
    move_group.add_argument(
        '--fast',
        dest='move_mode',
        action='store_const',
        const=CTC_MOVE_MODE,
        help='Use CTC beam-search moves for A-site windows (default)',
    )
    move_group.add_argument(
        '--viterbi',
        dest='move_mode',
        action='store_const',
        const=VITERBI_MOVE_MODE,
        help='Use fixed-sequence CTC Viterbi A-site windows',
    )
    parser.set_defaults(move_mode=CTC_MOVE_MODE)
    parser.add_argument(
        '--a_window_left_extend',
        default=2,
        type=int,
        help='Extra left extension for --viterbi A-site windows (default: 2)',
    )
    parser.add_argument("--eval_M", action="store_true", help="Evaluate M base precision/recall during validation")

    parser.add_argument('--lambda_m', type=float, default=1.0)
    parser.add_argument('--lambda_actg_stage3', type=float, default=1.0,
                        help='ACTG loss weight used in stage3 joint fine-tuning')
    parser.add_argument('--m_pos_weight', type=float, default=5.0)
    parser.add_argument('--anchor_loss', type=str, default='bce', choices=['bce', 'focal'], help='Loss type for A-site M classifier')
    parser.add_argument('--anchor_focal_gamma', type=float, default=2.0, help='Focal gamma for A-site loss')
    parser.add_argument('--m_threshold', type=float, default=0.5, help='Decision threshold for A->M during decoding')
    parser.add_argument(
        '--min_m_read_identity',
        type=unit_interval,
        default=0.80,
        help=(
            'Minimum global decoded/reference identity for a read-derived training segment to '
            'contribute M-head supervision; retention is strict identity > cutoff '
            '(default: 0.80)'
        ),
    )

    parser.add_argument('--stage', default=2, type=int, choices=[1, 2, 3],
                        help="1: ACTG only, 2: M head only, 3: ACTG+M heads")

    args = parser.parse_args()

    os.makedirs(args.output_path, exist_ok=True)
    with open(os.path.join(args.output_path, 'config.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)

    main(args)
